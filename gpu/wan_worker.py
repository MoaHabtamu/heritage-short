"""Kaggle 2x T4 batch worker for Wan 2.2 TI2V-5B (fp16 DiT + fp32 tiled VAE + NaN guard).

Designed to run inside a Kaggle GPU notebook/script kernel where `job_manifest.json`
and `inputs/` sit alongside this script. Caches model weights in `/kaggle/tmp` so
`/kaggle/working` stays small and holds only finished MP4 clips and `gpu_runs.jsonl`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep Hugging Face cache off /kaggle/working (20 GB output cap)
os.environ.setdefault("HF_HOME", "/kaggle/tmp/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/kaggle/tmp/hf_cache/hub")

CLOUD_T4_USD_PER_HOUR = 0.35


def _ensure_deps() -> None:
    try:
        import diffusers  # noqa: F401
        import imageio  # noqa: F401
    except ImportError:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "diffusers>=0.34.0",
                "transformers>=4.49.0",
                "accelerate>=1.3.0",
                "ftfy",
                "imageio[ffmpeg]",
                "sentencepiece",
            ],
            check=True,
        )


def _frames_valid(frames: list[Any]) -> tuple[bool, float, float]:
    import numpy as np

    arr = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    if np.isnan(arr).any() or np.isinf(arr).any():
        return False, 0.0, 0.0
    mean_v = float(arr.mean())
    std_v = float(arr.std())
    return (std_v > 2.5 and 3.0 < mean_v < 252.0), mean_v, std_v


def _run_subset(jobs: list[dict[str, Any]], gpu_idx: int, work_dir: Path, run_id: str, log_path: Path) -> None:
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

    # T4 (sm_75) lacks native bf16: keep VAE in fp32 and DiT in fp16 with CPU offload
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.float16)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.enable_model_cpu_offload()

    for job in jobs:
        sid = job["shot_id"]
        kf_path = work_dir / "inputs" / job["keyframe_file"]
        out_path = work_dir / job["output_file"]
        width, height = int(job["size"][0]), int(job["size"][1])
        num_frames = int(job["frames"])
        steps = int(job["steps"])
        fps = int(job.get("fps", 24))
        base_seed = int(job.get("seed", 42))
        image = load_image(str(kf_path)).resize((width, height))

        for attempt in (1, 2):
            seed = base_seed + (attempt - 1)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            status = "ok"
            err = None
            vram_gb = None
            try:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                out = pipe(
                    image=image,
                    prompt=job["prompt"],
                    negative_prompt="flicker, morphing, distorted face, extra fingers, text, watermark",
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=5.0,
                    generator=gen,
                )
                frames = out.frames[0]
                ok, mean_v, std_v = _frames_valid(frames)
                if not ok:
                    raise RuntimeError(f"fp16 NaN/black-frame guard triggered (mean={mean_v:.2f}, std={std_v:.2f})")
                export_to_video(frames, str(out_path), fps=fps)
            except Exception as exc:
                status = "error"
                err = str(exc)

            gpu_s = time.perf_counter() - t0
            if torch.cuda.is_available():
                vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

            rec = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "call_id": f"kg-{uuid.uuid4().hex[:8]}",
                "stage": "shots",
                "shot_id": sid,
                "provider": "kaggle",
                "model": model_id,
                "executor": "kaggle",
                "gpu": f"T4:{gpu_idx}",
                "params": {"size": [width, height], "frames": num_frames, "steps": steps, "prompt": job["prompt"]},
                "seed": seed,
                "input_key": job["cache_key"],
                "attempt": attempt,
                "status": status,
                "error": err,
                "latency_ms": int(gpu_s * 1000),
                "gpu_s": round(gpu_s, 3),
                "vram_peak_gb": vram_gb,
                "units": {"gpu_count": 1, "frames": num_frames},
                "cost_usd": 0.0,
                "list_usd": round((gpu_s / 3600.0) * CLOUD_T4_USD_PER_HOUR, 6),
                "outputs": [{"path": str(out_path.name)}] if status == "ok" else [],
                "host": "kaggle-t4",
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if status == "ok":
                break


def main() -> None:
    _ensure_deps()
    work_dir = Path.cwd()
    manifest_path = work_dir / "job_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Expected {manifest_path} in Kaggle working directory")
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = spec["jobs"]
    run_id = spec.get("run_id", "kaggle-manual")
    log_path = work_dir / "gpu_runs.jsonl"

    import torch

    n_gpus = torch.cuda.device_count()
    print(f"[wan_worker] Starting {len(jobs)} jobs across {n_gpus} GPU(s)...")
    if n_gpus >= 2 and len(jobs) >= 2:
        # Split even/odd shots across 2x T4 workers sequentially or in processes
        # Keep sequential default if low host RAM (<24 GB), else parallel
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=_run_subset, args=(jobs[0::2], 0, work_dir, run_id, log_path))
        p1 = ctx.Process(target=_run_subset, args=(jobs[1::2], 1, work_dir, run_id, log_path))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        _run_subset(jobs, 0, work_dir, run_id, log_path)
    print("[wan_worker] Done.")


if __name__ == "__main__":
    main()
