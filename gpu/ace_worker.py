"""Kaggle T4 batch worker for ACE-Step 1.5 instrumental score candidates."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HOME", "/kaggle/tmp/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/kaggle/tmp/hf_cache/hub")

CLOUD_T4_USD_PER_HOUR = 0.35


def _ensure_acestep() -> Path:
    repo_dir = Path("/kaggle/tmp/ACE-Step-1.5")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ACE-Step/ACE-Step-1.5.git", str(repo_dir)],
            check=True,
        )
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_dir)], check=True)
    return repo_dir


def main() -> None:
    work_dir = Path.cwd()
    spec = json.loads((work_dir / "job_manifest.json").read_text(encoding="utf-8"))
    run_id = spec.get("run_id", "kaggle-manual")
    cache_key = spec["cache_key"]
    caption = spec["caption"]
    bpm = int(spec["bpm"])
    musical_key = spec["key"]
    duration_s = float(spec["duration_s"])
    seeds = [int(s) for s in spec["candidate_seeds"]]
    log_path = work_dir / "gpu_runs.jsonl"

    _ensure_acestep()
    from acestep.handler import AceStepHandler  # type: ignore

    handler = AceStepHandler()
    handler.initialize_service(
        project_root="/kaggle/tmp/ACE-Step-1.5",
        config_path="acestep-v15-turbo",
        device="cuda",
    )

    for seed in seeds:
        out_wav = work_dir / f"score_{cache_key}_seed{seed}.wav"
        t0 = time.perf_counter()
        status = "ok"
        err = None
        try:
            result = handler.generate_music(
                captions=caption,
                lyrics="[Instrumental]" if spec.get("instrumental", True) else "",
                bpm=bpm,
                key_scale=musical_key,
                duration=duration_s,
                seed=seed,
                inference_steps=8,
                save_path=str(out_wav),
            )
            if not out_wav.exists() and isinstance(result, str) and Path(result).exists():
                Path(result).replace(out_wav)
        except Exception as exc:
            status = "error"
            err = str(exc)

        gpu_s = time.perf_counter() - t0
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "call_id": f"ace-{uuid.uuid4().hex[:8]}",
            "stage": "music",
            "shot_id": f"seed_{seed}",
            "provider": "kaggle",
            "model": spec.get("model", "ACE-Step/ACE-Step-1.5"),
            "executor": "kaggle",
            "gpu": "T4",
            "params": {"caption": caption, "bpm": bpm, "key": musical_key, "duration_s": duration_s},
            "seed": seed,
            "input_key": cache_key,
            "attempt": 1,
            "status": status,
            "error": err,
            "latency_ms": int(gpu_s * 1000),
            "gpu_s": round(gpu_s, 3),
            "units": {"gpu_count": 1, "duration_s": duration_s},
            "cost_usd": 0.0,
            "list_usd": round((gpu_s / 3600.0) * CLOUD_T4_USD_PER_HOUR, 6),
            "outputs": [{"path": out_wav.name}] if status == "ok" else [],
            "host": "kaggle-t4",
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
