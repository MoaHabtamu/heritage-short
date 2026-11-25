"""Stage 4: Original score generation via ACE-Step 1.5 (Kaggle) + deterministic ambient fallback."""

from __future__ import annotations

import shutil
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
from pipeline.runlog import RunLogger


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
    """Return path to selected score WAV, dispatching ACE-Step 1.5 batch to Kaggle if missing."""
    music = sb["music"]
    ckey = key_for_music(sb)
    selected_seed = int(music["selected_seed"])
    music_dir = base_dir / "outputs" / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    if not force and manifest.is_hit("music", "score", ckey):
        entry = manifest.get("music", "score")
        assert entry is not None
        for f in entry["files"]:
            if f"_seed{selected_seed}." in f["path"]:
                return base_dir / f["path"]
        return base_dir / entry["files"][0]["path"]

    # Check manual inbox first
    inbox_hits = [
        base_dir / "inbox" / f"score_{ckey}_seed{seed}.wav"
        for seed in music["candidate_seeds"]
        if (base_dir / "inbox" / f"score_{ckey}_seed{seed}.wav").exists()
    ]
    if inbox_hits:
        copied = []
        for src in inbox_hits:
            dst = music_dir / src.name
            shutil.copy2(src, dst)
            copied.append(dst)
        manifest.record("music", "score", ckey, engine=music["model"], file_paths=copied, run_id=logger.run_id)
        for p in copied:
            if f"_seed{selected_seed}." in p.name:
                return p
        return copied[0]

    executor = resolve_gpu_executor(gpu_executor)
    if not offline and executor in ("kaggle", "manual"):
        bundle_dir = prepare_job_bundle(
            job_name="acestep_batch",
            manifest_payload={
                "run_id": logger.run_id,
                "cache_key": ckey,
                "model": music["model"],
                "caption": music["caption"],
                "bpm": music["bpm"],
                "key": music["key"],
                "duration_s": music["duration_s"],
                "instrumental": music["instrumental"],
                "candidate_seeds": music["candidate_seeds"],
            },
            input_files=[],
            worker_script=base_dir / "gpu" / "ace_worker.py",
            base_dir=base_dir,
        )
        if executor == "manual":
            raise RuntimeError(
                f"Prepared manual Kaggle ACE-Step bundle at {bundle_dir}. "
                f"Run gpu/ace_worker.py on Kaggle T4, copy score_{ckey}_seed*.wav and gpu_runs.jsonl "
                f"to {base_dir / 'inbox'}, then rerun."
            )
        kaggle_out = base_dir / "build" / "kaggle_acestep_out"
        push_and_poll_kaggle(bundle_dir, kaggle_out)
        produced = [
            kaggle_out / f"score_{ckey}_seed{seed}.wav"
            for seed in music["candidate_seeds"]
            if (kaggle_out / f"score_{ckey}_seed{seed}.wav").exists()
        ]
        if produced:
            copied = []
            for src in produced:
                dst = music_dir / src.name
                shutil.copy2(src, dst)
                copied.append(dst)
            manifest.record("music", "score", ckey, engine=music["model"], file_paths=copied, run_id=logger.run_id)
            for p in copied:
                if f"_seed{selected_seed}." in p.name:
                    return p
            return copied[0]

    # Deterministic local fallback (used for offline / kenburns / zero-key runs)
    t0 = time.perf_counter()
    fallback_wav = music_dir / f"score_{ckey}_seed{selected_seed}_fallback.wav"
    generate_drone_placeholder(fallback_wav, duration_s=float(music["duration_s"]))
    latency_ms = int((time.perf_counter() - t0) * 1000)
    info = probe_media(fallback_wav)
    manifest.record(
        "music",
        "score",
        ckey,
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
        input_key=ckey,
        attempt=1,
        status="fallback",
        latency_ms=latency_ms,
        cost_usd=0.0,
        list_usd=0.0,
        outputs=[{"path": str(fallback_wav)}],
    )
    return fallback_wav
