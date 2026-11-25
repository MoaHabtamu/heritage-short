"""Stage 0: Gemini Flash storyboard drafting, translation, and provider smoke tests."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from pipeline.cache import canonical_hash
from pipeline.contract import DEFAULT_SCHEMA_PATH, ROOT_DIR
from pipeline.costs import estimate_list_usd
from pipeline.measure import check_image_valid, probe_media
from pipeline.providers.cloudflare import FLUX2_KLEIN_4B, generate_image
from pipeline.providers.gemini import generate_text, generate_tts_wav
from pipeline.providers.kaggle import kaggle_credentials_available
from pipeline.runlog import RunLogger


def draft_storyboard_from_notes(
    story_notes: str,
    *,
    language: str = "am-ET",
    language_name: str = "Amharic",
    audience: str,
    intent: str,
    out_path: Path,
    logger: RunLogger,
) -> Path:
    """Use Gemini Flash to draft a schema-compliant storyboard.json from user notes."""
    schema_txt = DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8")
    prompt = (
        "You are a film pre-production assistant. Create a complete, valid JSON storyboard "
        "conforming STRICTLY to the JSON Schema below.\n"
        f"Story notes: {story_notes}\n"
        f"Narration language: {language_name} ({language}), English subtitles.\n"
        f"Audience: {audience}\n"
        f"Intended feeling: {intent}\n"
        "Constraints: 8 to 10 shots, total shots + 3s end card = 70 to 78 seconds, "
        "master aspect 1:1 [1024, 1024], 4-5 hero shots mode='wan' and remaining mode='kenburns', "
        "every shot must have a specific 20+ char rationale, concise narration (130-185 words total), "
        "no text inside generated images.\n\n"
        f"JSON Schema:\n{schema_txt}\n\nReturn ONLY raw JSON."
    )
    text, meta = generate_text(prompt, response_mime_type="application/json", temperature=0.5)
    parsed = json.loads(text)
    out_path.write_text(json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.log(
        stage="script",
        shot_id=None,
        provider="google-ai-studio",
        model=meta["model"],
        executor="api",
        params={"language": language, "mode": "draft_storyboard"},
        seed=None,
        input_key=canonical_hash({"story_notes": story_notes, "language": language}),
        attempt=1,
        status="ok",
        latency_ms=meta["latency_ms"],
        units=meta["units"],
        cost_usd=0.0,
        list_usd=estimate_list_usd("google-ai-studio", meta["model"], meta["units"]),
        outputs=[{"path": str(out_path)}],
    )
    return out_path


def run_smoke_tests(
    logger: RunLogger,
    base_dir: Path = ROOT_DIR,
    sb: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one minimal verified call per configured provider and log latencies to runs.jsonl."""
    smoke_dir = base_dir / "outputs" / "tmp" / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    tts_voice = sb["defaults"]["narration"]["voice"] if sb else "Charon"
    tts_model = sb["defaults"]["narration"]["model"] if sb else os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    tts_lang = sb["meta"]["language"] if sb else "am-ET"

    # 1. Gemini Flash text
    if os.environ.get("GEMINI_API_KEY"):
        try:
            txt, meta = generate_text("Reply with the single word OK.", temperature=0.0)
            logger.log(
                stage="smoke",
                shot_id="gemini_text",
                provider="google-ai-studio",
                model=meta["model"],
                executor="api",
                params={"prompt": "smoke"},
                seed=None,
                input_key="smoke-gemini-text",
                attempt=1,
                status="ok",
                latency_ms=meta["latency_ms"],
                units=meta["units"],
                list_usd=estimate_list_usd("google-ai-studio", meta["model"], meta["units"]),
            )
            results["gemini_text"] = {"status": "ok", "latency_ms": meta["latency_ms"], "reply": txt[:40]}
        except Exception as exc:
            logger.log(
                stage="smoke",
                shot_id="gemini_text",
                provider="google-ai-studio",
                model=os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.8-flash"),
                executor="api",
                params={"prompt": "smoke"},
                seed=None,
                input_key="smoke-gemini-text",
                attempt=1,
                status="error",
                latency_ms=0,
                error=str(exc),
            )
            results["gemini_text"] = {"status": "error", "error": str(exc)}

        # 2. Gemini TTS (1 short clip — conserve RPD!)
        wav_path = smoke_dir / "tts_smoke.wav"
        try:
            tmeta = generate_tts_wav("ሰላም።", wav_path, voice=tts_voice, language=tts_lang, model=tts_model)
            info = probe_media(wav_path)
            logger.log(
                stage="smoke",
                shot_id="gemini_tts",
                provider="google-ai-studio",
                model=tmeta["model"],
                executor="api",
                params={"voice": tts_voice, "language": tts_lang},
                seed=None,
                input_key="smoke-gemini-tts",
                attempt=1,
                status="ok",
                latency_ms=tmeta["latency_ms"],
                units=tmeta["units"],
                list_usd=estimate_list_usd("google-ai-studio", tmeta["model"], tmeta["units"]),
            )
            results["gemini_tts"] = {
                "status": "ok",
                "model": tmeta["model"],
                "latency_ms": tmeta["latency_ms"],
                "duration_s": round(info["duration_s"], 2),
            }
        except Exception as exc:
            logger.log(
                stage="smoke",
                shot_id="gemini_tts",
                provider="google-ai-studio",
                model=tts_model,
                executor="api",
                params={"voice": tts_voice, "language": tts_lang},
                seed=None,
                input_key="smoke-gemini-tts",
                attempt=1,
                status="error",
                latency_ms=0,
                error=str(exc),
            )
            results["gemini_tts"] = {"status": "error", "model": tts_model, "error": str(exc)}
    else:
        results["gemini_text"] = {"status": "skipped", "reason": "GEMINI_API_KEY not set"}
        results["gemini_tts"] = {"status": "skipped", "reason": "GEMINI_API_KEY not set"}

    # 3. Cloudflare FLUX.2 klein-4B (1 small 512x512 call)
    if os.environ.get("CF_ACCOUNT_ID") and os.environ.get("CF_API_TOKEN"):
        img_path = smoke_dir / "cf_smoke.jpg"
        try:
            cmeta = generate_image(
                "Warm gouache illustration of morning mist over Ethiopian highland hills, golden hour",
                img_path,
                model=FLUX2_KLEIN_4B,
                width=512,
                height=512,
                steps=4,
                seed=42,
            )
            ok, stats = check_image_valid(img_path)
            logger.log(
                stage="smoke",
                shot_id="cloudflare_flux",
                provider="cloudflare",
                model=cmeta["model"],
                executor="api",
                params={"width": 512, "height": 512, "steps": 4},
                seed=42,
                input_key="smoke-cf-flux",
                attempt=1,
                status="ok" if ok else "invalid_image",
                latency_ms=cmeta["latency_ms"],
                units=cmeta["units"],
                list_usd=estimate_list_usd("cloudflare", cmeta["model"], cmeta["units"]),
            )
            results["cloudflare_flux"] = {
                "status": "ok" if ok else "invalid_image",
                "latency_ms": cmeta["latency_ms"],
                "image_stats": stats,
            }
        except Exception as exc:
            logger.log(
                stage="smoke",
                shot_id="cloudflare_flux",
                provider="cloudflare",
                model=FLUX2_KLEIN_4B,
                executor="api",
                params={"width": 512, "height": 512, "steps": 4},
                seed=42,
                input_key="smoke-cf-flux",
                attempt=1,
                status="error",
                latency_ms=0,
                error=str(exc),
            )
            results["cloudflare_flux"] = {"status": "error", "error": str(exc)}
    else:
        results["cloudflare_flux"] = {"status": "skipped", "reason": "CF_ACCOUNT_ID / CF_API_TOKEN not set"}

    # 4. Kaggle credentials check
    t0 = time.perf_counter()
    results["kaggle_credentials"] = {
        "status": "ok" if kaggle_credentials_available() else "missing",
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }

    return results
