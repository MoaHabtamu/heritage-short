"""Stage 4: Original score generation via ACE-Step 1.5 (Kaggle) + deterministic ambient fallback."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.cache import Manifest, key_for_music
from pipeline.contract import ROOT_DIR
from pipeline.measure import probe_media
from pipeline.providers.ffmpeg import generate_drone_placeholder
from pipeline.providers.kaggle import (
    prepare_job_bundle,
    push_and_poll_kaggle,
    resolve_gpu_executor,
)
from pipeline.runlog import RunLogger, git_sha, merge_external_runs


def _select_seed_path(paths: list[Path], selected_seed: int) -> Path:
    for p in paths:
        if f"_seed{selected_seed}." in p.name:
            return p
    print(
        f"[music] WARNING: selected_seed={selected_seed} not found among {[p.name for p in paths]}; using {paths[0].name}",
        file=sys.stderr,
    )
    return paths[0]


def run_music(
    sb: dict[str, Any],
    manifest: Manifest,
    logger: RunLogger,
    *,
    gpu_executor: str = "auto",
    force: bool = False,
    offline: bool = False,
    base_dir: Path = ROOT_DIR,
) -> Path:
    """Return path to selected score WAV, preserving cached ACE-Step outputs separately from drone fallbacks."""
    music = sb["music"]
    ckey_ace = key_for_music(sb, effective_engine="acestep")
    ckey_fb = key_for_music(sb, effective_engine="drone_fallback")
    selected_seed = int(music["selected_seed"])
    music_dir = base_dir / "outputs" / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    # 1. Always honor an already-cached real ACE-Step score first (even offline / without Kaggle keys)
    if not force and manifest.is_hit("music", "score", ckey_ace, verify_hash=offline):
        entry = manifest.get("music", "score")
        assert entry is not None
        paths = [base_dir / f["path"] for f in entry["files"]]
        return _select_seed_path(paths, selected_seed)

    # 2. Check manual inbox for ACE-Step outputs (only when online; OFFLINE=1 strictly uses committed cache)
    if not offline:
        inbox_hits = [
            base_dir / "inbox" / f"score_{ckey_ace}_seed{seed}.wav"
            for seed in music["candidate_seeds"]
            if (base_dir / "inbox" / f"score_{ckey_ace}_seed{seed}.wav").exists()
        ]
        if inbox_hits:
            copied = []
            for src in inbox_hits:
                dst = music_dir / src.name
                shutil.copy2(src, dst)
                copied.append(dst)
            manifest.record("music", "score", ckey_ace, engine=music["model"], file_paths=copied, run_id=logger.run_id)
            inbox_log = base_dir / "inbox" / "gpu_runs.jsonl"
            if inbox_log.exists():
                merge_external_runs(inbox_log, logger.path, base_dir=base_dir)
            return _select_seed_path(copied, selected_seed)

    # 3. Dispatch ACE-Step batch to Kaggle if online and enabled
    executor = resolve_gpu_executor(gpu_executor)
    if not offline and executor in ("kaggle", "manual"):
        manifest_payload = {
            "run_id": logger.run_id,
            "git_sha": git_sha(base_dir),
            "cache_key": ckey_ace,
            "model": music["model"],
            "caption": music["caption"],
            "bpm": music["bpm"],
            "key": music["key"],
            "duration_s": music["duration_s"],
            "instrumental": music["instrumental"],
            "candidate_seeds": music["candidate_seeds"],
        }
        if executor == "manual":
            bundle_dir = prepare_job_bundle(
                job_name="acestep_batch",
                manifest_payload=manifest_payload,
                input_files=[],
                worker_script=base_dir / "gpu" / "ace_worker.py",
                base_dir=base_dir,
                strict_username=False,
            )
            raise RuntimeError(
                f"Prepared manual Kaggle ACE-Step bundle at {bundle_dir}. "
                f"Run {bundle_dir / 'ace_worker.py'} on Kaggle T4, copy score_{ckey_ace}_seed*.wav and gpu_runs.jsonl "
                f"to {base_dir / 'inbox'}, then rerun."
            )
        kaggle_out = base_dir / "build" / f"kaggle_acestep_{logger.run_id}_out"
        t_kg = time.perf_counter()
        try:
            bundle_dir = prepare_job_bundle(
                job_name="acestep_batch",
                manifest_payload=manifest_payload,
                input_files=[],
                worker_script=base_dir / "gpu" / "ace_worker.py",
                base_dir=base_dir,
                strict_username=True,
            )
            push_and_poll_kaggle(bundle_dir, kaggle_out, runs_path=logger.path, base_dir=base_dir)
            produced = [
                kaggle_out / f"score_{ckey_ace}_seed{seed}.wav"
                for seed in music["candidate_seeds"]
                if (kaggle_out / f"score_{ckey_ace}_seed{seed}.wav").exists()
                and (kaggle_out / f"score_{ckey_ace}_seed{seed}.wav").stat().st_size > 1024
            ]
            if produced:
                copied = []
                for src in produced:
                    dst = music_dir / src.name
                    shutil.copy2(src, dst)
                    copied.append(dst)
                manifest.record("music", "score", ckey_ace, engine=music["model"], file_paths=copied, run_id=logger.run_id)
                return _select_seed_path(copied, selected_seed)
            raise RuntimeError("Kaggle ACE-Step kernel finished without producing valid WAV files")
        except Exception as exc:
            wall_ms = int((time.perf_counter() - t_kg) * 1000)
            logger.log(
                stage="music",
                shot_id="score",
                provider="kaggle",
                model=music["model"],
                executor="kaggle",
                params={"seeds": music["candidate_seeds"], "duration_s": music["duration_s"]},
                seed=selected_seed,
                input_key=ckey_ace,
                attempt=1,
                status="kaggle_error_fallback",
                latency_ms=wall_ms,
                error=str(exc),
            )
            print(
                f"[music] WARNING: Kaggle ACE-Step failed ({exc}); using deterministic local drone fallback.",
                file=sys.stderr,
            )

    # 4. Deterministic local fallback stored under its OWN cache key (never overwrites ACE-Step cache key)
    if not force and manifest.is_hit("music", "score", ckey_fb, verify_hash=offline):
        entry = manifest.get("music", "score")
        assert entry is not None
        return base_dir / entry["files"][0]["path"]

    if offline:
        raise RuntimeError(
            f"OFFLINE=1 cache miss for music:score (acestep key={ckey_ace}, fallback key={ckey_fb}). "
            "Run without OFFLINE=1 or populate outputs/music/."
        )

    t0 = time.perf_counter()
    fallback_wav = music_dir / f"score_{ckey_fb}_seed{selected_seed}_fallback.wav"
    generate_drone_placeholder(fallback_wav, duration_s=float(music["duration_s"]))
    latency_ms = int((time.perf_counter() - t0) * 1000)
    info = probe_media(fallback_wav)
    manifest.record(
        "music",
        "score",
        ckey_fb,
        engine="ffmpeg:drone_fallback",
        file_paths=[fallback_wav],
        run_id=logger.run_id,
        extra={"duration_s": round(info["duration_s"], 3)},
    )
    logger.log(
        stage="music",
        shot_id="score",
        provider="local-ffmpeg",
        model="ffmpeg:drone_fallback",
        executor="local",
        params={"duration_s": music["duration_s"], "seed": selected_seed},
        seed=selected_seed,
        input_key=ckey_fb,
        attempt=1,
        status="fallback",
        latency_ms=latency_ms,
        cost_usd=0.0,
        list_usd=0.0,
        outputs=[{"path": str(fallback_wav)}],
    )
    return fallback_wav
