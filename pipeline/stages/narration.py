"""Stage 1: Narration synthesis via Gemini TTS with per-shot caching, pronounce map, and optional batching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from pipeline.cache import Manifest, key_for_narration
from pipeline.contract import ROOT_DIR, apply_pronounce, resolve_narration_params
from pipeline.costs import estimate_list_usd
from pipeline.measure import detect_silences, probe_media
from pipeline.providers.gemini import generate_tts_wav
from pipeline.runlog import RunLogger, new_call_id


def _slice_wav(src: Path, dst: Path, start_s: float, end_s: float) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.2, end_s - start_s)
    # Trim excess leading/trailing silence after midpoint split so shot timing is not inflated
    af = (
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,areverse"
    )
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
            "-af",
            af,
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


def _spoken_text(params: dict[str, Any]) -> str:
    return apply_pronounce(params["text"], params.get("pronounce"))


def _try_batched_tts(
    sb: dict[str, Any],
    dirty_shots: list[tuple[dict[str, Any], str]],
    manifest: Manifest,
    logger: RunLogger,
    out_dir: Path,
) -> bool:
    """Synthesize multiple lines in a single TTS call separated by pauses, then split with silencedetect."""
    first_params = resolve_narration_params(sb, dirty_shots[0][0])
    # Only batch when all dirty shots share voice + style
    for shot, _ in dirty_shots[1:]:
        p = resolve_narration_params(sb, shot)
        if p["voice"] != first_params["voice"] or p["style"] != first_params["style"]:
            return False

    joined = "\n\n...\n\n".join(
        _spoken_text(resolve_narration_params(sb, shot)) for shot, _ in dirty_shots
    )
    prompt_text = (
        f"Speak in {first_params['language']} with a {first_params['style']} tone. "
        "Read each paragraph below verbatim in order, leaving a clear silent 2-second pause "
        "between paragraphs. Do not speak any extra words.\n\n"
        + joined
    )
    batch_wav = out_dir / "_batch_tmp.wav"
    cid = new_call_id()
    try:
        meta = generate_tts_wav(
            prompt_text,
            batch_wav,
            voice=first_params["voice"],
            style=first_params["style"],
            language=first_params["language"],
            model=first_params["model"],
            raw_prompt=True,
        )
    except Exception as exc:
        logger.log(
            stage="narration",
            shot_id="batch",
            provider="google-ai-studio",
            model=first_params["model"],
            executor="api",
            params={"mode": "batched", "shots": [s["id"] for s, _ in dirty_shots], "voice": first_params["voice"]},
            seed=None,
            input_key="batch",
            attempt=1,
            status="batch_error_fallback",
            latency_ms=0,
            error=str(exc),
            call_id=cid,
        )
        batch_wav.unlink(missing_ok=True)
        return False

    silences = detect_silences(batch_wav, noise_db=-34.0, min_duration_s=0.95)
    total_dur = probe_media(batch_wav)["duration_s"]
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
    """Generate missing narration WAVs (48 kHz mono), respecting cache, pronounce map, and optional batching."""
    out_dir = base_dir / "outputs" / "narration"
    out_dir.mkdir(parents=True, exist_ok=True)

    dirty: list[tuple[dict[str, Any], str]] = []
    resolved: dict[str, Path] = {}

    for shot in sb["shots"]:
        sid = shot["id"]
        if only_shots and sid not in only_shots:
            continue
        if not shot["narration"]["text"].strip():
            # Ensure cleared narration does not leave stale audio behind in manifest
            manifest.remove("narration", sid)
            continue
        ckey = key_for_narration(sb, shot)
        if not force and manifest.is_hit("narration", sid, ckey, verify_hash=offline):
            entry = manifest.get("narration", sid)
            assert entry is not None
            resolved[sid] = base_dir / entry["files"][0]["path"]
            continue
        if offline:
            raise RuntimeError(f"OFFLINE=1 cache miss for narration:{sid} (key={ckey})")
        dirty.append((shot, ckey))

    if not dirty:
        return resolved

    batch_threshold = int(sb["defaults"]["narration"].get("batch_threshold", 20))
    if len(dirty) >= batch_threshold:
        if _try_batched_tts(sb, dirty, manifest, logger, out_dir):
            for shot, _ in dirty:
                sid = shot["id"]
                entry = manifest.get("narration", sid)
                assert entry is not None
                resolved[sid] = base_dir / entry["files"][0]["path"]
            return resolved

    # Per-line generation (cleanest timing, zero batch-prompt leakage, exact single-shot retakes)
    for shot, ckey in dirty:
        sid = shot["id"]
        params = resolve_narration_params(sb, shot)
        spoken = _spoken_text(params)
        wav_path = out_dir / f"{sid}_{ckey}.wav"
        attempts_seen = [1]

        def _on_retry(attempt: int, exc: Exception, sleep_s: float, _sid=sid, _ckey=ckey, _params=params) -> None:
            attempts_seen[0] = attempt + 1
            logger.log(
                stage="narration",
                shot_id=_sid,
                provider="google-ai-studio",
                model=_params["model"],
                executor="api",
                params={"voice": _params["voice"], "language": _params["language"], "retry_sleep_s": round(sleep_s, 1)},
                seed=None,
                input_key=_ckey,
                attempt=attempt,
                status="retry",
                latency_ms=0,
                error=str(exc),
            )

        try:
            used_model = params["model"]
            try:
                meta = generate_tts_wav(
                    spoken,
                    wav_path,
                    voice=params["voice"],
                    style=params["style"],
                    language=params["language"],
                    language_name=params["language_name"],
                    model=used_model,
                    on_retry=_on_retry,
                )
            except Exception as primary_exc:
                # If primary TTS hits free-tier daily quota (10 RPD), fall back cleanly to lite TTS model
                fallback_tts = "gemini-3.8-flash-lite-tts"
                if "daily quota exhausted" in str(primary_exc).lower() and used_model != fallback_tts:
                    logger.log(
                        stage="narration",
                        shot_id=sid,
                        provider="google-ai-studio",
                        model=used_model,
                        executor="api",
                        params={"voice": params["voice"], "language": params["language"], "fallback_to": fallback_tts},
                        seed=None,
                        input_key=ckey,
                        attempt=attempts_seen[0],
                        status="quota_fallback",
                        latency_ms=0,
                        error=str(primary_exc),
                    )
                    meta = generate_tts_wav(
                        spoken,
                        wav_path,
                        voice=params["voice"],
                        style=params["style"],
                        language=params["language"],
                        language_name=params["language_name"],
                        model=fallback_tts,
                        on_retry=_on_retry,
                    )
                else:
                    raise
            for c_idx, cretry in enumerate(meta.get("compat_retries") or [], start=1):
                logger.log(
                    stage="narration",
                    shot_id=sid,
                    provider="google-ai-studio",
                    model=meta["model"],
                    executor="api",
                    params={"voice": params["voice"], "language": params["language"], "compat_mode": cretry.get("mode")},
                    seed=None,
                    input_key=ckey,
                    attempt=c_idx,
                    status="compat_retry",
                    latency_ms=cretry.get("latency_ms"),
                    error=cretry.get("error"),
                )
            dur = probe_media(wav_path)["duration_s"]
            manifest.record(
                "narration",
                sid,
                ckey,
                engine=meta["model"],
                file_paths=[wav_path],
                run_id=logger.run_id,
                extra={"duration_s": round(dur, 3), "spoken_text": spoken},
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
                attempt=attempts_seen[0],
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
                attempt=attempts_seen[0],
                status="error",
                latency_ms=0,
                error=str(exc),
            )
            raise

    return resolved
