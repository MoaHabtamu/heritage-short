"""Stage 1: Narration synthesis via Gemini TTS with quota-safe batching and per-shot caching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from pipeline.cache import Manifest, key_for_narration
from pipeline.contract import ROOT_DIR, resolve_narration_params
from pipeline.costs import estimate_list_usd
from pipeline.measure import detect_silences, probe_media
from pipeline.providers.gemini import generate_tts_wav
from pipeline.runlog import RunLogger, new_call_id


def _slice_wav(src: Path, dst: Path, start_s: float, end_s: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.2, end_s - start_s)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
    return dst


def _try_batched_tts(
    sb: dict[str, Any],
    dirty_shots: list[tuple[dict[str, Any], str]],
    manifest: Manifest,
    logger: RunLogger,
    out_dir: Path,
) -> bool:
    """Synthesize >=3 lines in a single TTS call separated by pauses, then split with silencedetect."""
    first_params = resolve_narration_params(sb, dirty_shots[0][0])
    # Only batch when all dirty shots share voice + style
    for shot, _ in dirty_shots[1:]:
        p = resolve_narration_params(sb, shot)
        if p["voice"] != first_params["voice"] or p["style"] != first_params["style"]:
            return False

    joined = "\n\n[pause 1.8 seconds]\n\n".join(
        resolve_narration_params(sb, shot)["text"] for shot, _ in dirty_shots
    )
    prompt_text = (
        "Read each paragraph below in order, leaving a clear, silent 2-second pause "
        "between paragraphs. Do NOT say the word 'pause' or any numbers.\n\n"
        + joined
    )
    batch_wav = out_dir / "_batch_tmp.wav"
    cid = new_call_id()
    meta = generate_tts_wav(
        prompt_text,
        batch_wav,
        voice=first_params["voice"],
        style=first_params["style"],
        language=first_params["language"],
        model=first_params["model"],
    )
    silences = detect_silences(batch_wav, noise_db=-34.0, min_duration_s=0.95)
    total_dur = probe_media(batch_wav)["duration_s"]
    # Filter out leading/trailing silences
    internal = [(s, e) for s, e in silences if s > 0.25 and e < total_dur - 0.25]

    expected_gaps = len(dirty_shots) - 1
    if len(internal) != expected_gaps:
        logger.log(
            stage="narration",
            shot_id="batch",
            provider="google-ai-studio",
            model=meta["model"],
            executor="api",
            params={"mode": "batched", "shots": [s["id"] for s, _ in dirty_shots], "voice": first_params["voice"]},
            seed=None,
            input_key="batch",
            attempt=1,
            status="split_mismatch_fallback",
            latency_ms=meta["latency_ms"],
            units=meta["units"],
            list_usd=estimate_list_usd("google-ai-studio", meta["model"], meta["units"]),
            error=f"Expected {expected_gaps} pauses, detected {len(internal)}; falling back to per-line calls",
            call_id=cid,
        )
        batch_wav.unlink(missing_ok=True)
        return False

    # Compute exact speech segments around detected silence midpoints
    boundaries = [0.0] + [(s + e) / 2.0 for s, e in internal] + [total_dur]
    out_records = []
    for idx, (shot, cache_key) in enumerate(dirty_shots):
        sid = shot["id"]
        wav_path = out_dir / f"{sid}_{cache_key}.wav"
        _slice_wav(batch_wav, wav_path, boundaries[idx], boundaries[idx + 1])
        dur = probe_media(wav_path)["duration_s"]
        manifest.record(
            "narration",
            sid,
            cache_key,
            engine=f"{meta['model']}:batched",
            file_paths=[wav_path],
            run_id=logger.run_id,
            extra={"duration_s": round(dur, 3), "call_id": cid},
        )
        out_records.append({"path": str(wav_path)})

    logger.log(
        stage="narration",
        shot_id=",".join(s["id"] for s, _ in dirty_shots),
        provider="google-ai-studio",
        model=meta["model"],
        executor="api",
        params={"mode": "batched", "count": len(dirty_shots), "voice": first_params["voice"]},
        seed=None,
        input_key="batch",
        attempt=1,
        status="ok",
        latency_ms=meta["latency_ms"],
        units=meta["units"],
        list_usd=estimate_list_usd("google-ai-studio", meta["model"], meta["units"]),
        outputs=out_records,
        call_id=cid,
    )
    batch_wav.unlink(missing_ok=True)
    return True


def run_narration(
    sb: dict[str, Any],
    manifest: Manifest,
    logger: RunLogger,
    *,
    only_shots: set[str] | None = None,
    force: bool = False,
    offline: bool = False,
    base_dir: Path = ROOT_DIR,
) -> dict[str, Path]:
    """Generate missing narration WAVs (48 kHz mono), respecting cache and quota-safe batching."""
    out_dir = base_dir / "outputs" / "narration"
    out_dir.mkdir(parents=True, exist_ok=True)

    dirty: list[tuple[dict[str, Any], str]] = []
    resolved: dict[str, Path] = {}

    for shot in sb["shots"]:
        sid = shot["id"]
        if only_shots and sid not in only_shots:
            continue
        if not shot["narration"]["text"].strip():
            continue
        ckey = key_for_narration(sb, shot)
        if not force and manifest.is_hit("narration", sid, ckey):
            entry = manifest.get("narration", sid)
            assert entry is not None
            resolved[sid] = base_dir / entry["files"][0]["path"]
            continue
        if offline:
            raise RuntimeError(f"OFFLINE=1 cache miss for narration:{sid} (key={ckey})")
        dirty.append((shot, ckey))

    if not dirty:
        return resolved

    batch_threshold = int(sb["defaults"]["narration"].get("batch_threshold", 3))
    if len(dirty) >= batch_threshold:
        if _try_batched_tts(sb, dirty, manifest, logger, out_dir):
            for shot, _ in dirty:
                sid = shot["id"]
                entry = manifest.get("narration", sid)
                assert entry is not None
                resolved[sid] = base_dir / entry["files"][0]["path"]
            return resolved

    # Per-line generation (single retakes, live demo, or batch split fallback)
    for shot, ckey in dirty:
        sid = shot["id"]
        params = resolve_narration_params(sb, shot)
        wav_path = out_dir / f"{sid}_{ckey}.wav"
        try:
            meta = generate_tts_wav(
                params["text"],
                wav_path,
                voice=params["voice"],
                style=params["style"],
                language=params["language"],
                model=params["model"],
            )
            dur = probe_media(wav_path)["duration_s"]
            manifest.record(
                "narration",
                sid,
                ckey,
                engine=meta["model"],
                file_paths=[wav_path],
                run_id=logger.run_id,
                extra={"duration_s": round(dur, 3)},
            )
            logger.log(
                stage="narration",
                shot_id=sid,
                provider="google-ai-studio",
                model=meta["model"],
                executor="api",
                params={"voice": params["voice"], "language": params["language"], "style": params["style"]},
                seed=None,
                input_key=ckey,
                attempt=1,
                status="ok",
                latency_ms=meta["latency_ms"],
                units=meta["units"],
                list_usd=estimate_list_usd("google-ai-studio", meta["model"], meta["units"]),
                outputs=[{"path": str(wav_path)}],
            )
            resolved[sid] = wav_path
        except Exception as exc:
            logger.log(
                stage="narration",
                shot_id=sid,
                provider="google-ai-studio",
                model=params["model"],
                executor="api",
                params={"voice": params["voice"], "language": params["language"]},
                seed=None,
                input_key=ckey,
                attempt=1,
                status="error",
                latency_ms=0,
                error=str(exc),
            )
            raise

    return resolved
