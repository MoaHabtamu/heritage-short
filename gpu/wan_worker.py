"""Kaggle T4 batch worker for Wan 2.2 TI2V-5B (fp16 DiT + fp32 tiled VAE + NaN guard).

Supports three input transport modes automatically:
1. Embedded gzip+base64 payload injected by `pipeline.providers.kaggle.prepare_job_bundle`
2. Local `./job_manifest.json` + `./inputs/` (manual run in working dir)
3. Mounted Kaggle dataset `/kaggle/input/**/job_manifest.json`

Caches Hugging Face weights in `/kaggle/tmp` so `/kaggle/working` stays small and holds
only finished MP4 clips and `gpu_runs.jsonl`. Runs sequentially on 1 GPU to stay safely
under Kaggle's ~29 GB host RAM limit.
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Populated automatically by pipeline/providers/kaggle.py during `prepare_job_bundle`
EMBEDDED_BUNDLE_B64 = ""

# Set GPU device, expandable CUDA allocator, & HF cache BEFORE importing torch
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/kaggle/tmp/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/kaggle/tmp/hf_cache/hub")

CLOUD_T4_USD_PER_HOUR = 0.35
# Exact Hugging Face commit SHA for Wan-AI/Wan2.2-TI2V-5B-Diffusers (verified 2026-11-26; override via env var)
WAN_MODEL_REVISION = os.environ.get("WAN_MODEL_REVISION", "b8fff7315c768468a5333511427288870b2e9635")
WAN_NEGATIVE_PROMPT = "flicker, morphing, distorted face, extra fingers, text, watermark"
WAN_GUIDANCE_SCALE = 5.0
WAN_PINNED_DEPS = [
    "diffusers==0.36.0",
    "transformers==4.56.2",
    "accelerate==1.6.0",
    "ftfy==6.3.1",
    "imageio==2.37.0",
    "imageio-ffmpeg==0.6.0",
    "sentencepiece==0.2.0",
]


def _ensure_deps() -> None:
    """Install exact pinned Python dependencies BEFORE importing torch/diffusers."""
    import importlib.metadata as meta

    need_install = False
    for spec in WAN_PINNED_DEPS:
        pkg, want_ver = spec.split("==", 1)
        try:
            if meta.version(pkg) != want_ver:
                need_install = True
                break
        except Exception:
            need_install = True
            break

    if need_install:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", *WAN_PINNED_DEPS],
            check=False,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *WAN_PINNED_DEPS],
            check=True,
        )


def _locate_or_unpack_bundle(work_dir: Path) -> tuple[dict[str, Any], Path]:
    """Return (manifest_dict, inputs_dir) from embedded payload, cwd, or /kaggle/input."""
    if EMBEDDED_BUNDLE_B64:
        # Unpack into /kaggle/tmp when available so input JPEGs don't bloat /kaggle/working outputs
        tmp_base = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else work_dir
        bundle_root = tmp_base / "_bundle"
        inputs_dir = bundle_root / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        raw = gzip.decompress(base64.b64decode(EMBEDDED_BUNDLE_B64))
        obj = json.loads(raw.decode("utf-8"))
        for fname, b64_data in obj.get("inputs", {}).items():
            (inputs_dir / fname).write_bytes(base64.b64decode(b64_data))
        return obj["manifest"], inputs_dir

    local_manifest = work_dir / "job_manifest.json"
    if local_manifest.exists():
        return json.loads(local_manifest.read_text(encoding="utf-8")), work_dir / "inputs"

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for mpath in sorted(kaggle_input.rglob("job_manifest.json")):
            return json.loads(mpath.read_text(encoding="utf-8")), mpath.parent / "inputs"

    raise FileNotFoundError(
        f"Expected embedded bundle, {local_manifest}, or /kaggle/input/**/job_manifest.json"
    )


def _frames_valid(frames: list[Any]) -> tuple[bool, float, float]:
    """Check generated frames for NaN/Inf/black-frame collapse (handles both float [0,1] and uint8 [0,255])."""
    try:
        import numpy as np

        raw_arr = np.stack([np.asarray(f) for f in frames])
        is_float = np.issubdtype(raw_arr.dtype, np.floating)
        arr = raw_arr.astype(np.float32, copy=False)
        if np.isnan(arr).any() or np.isinf(arr).any():
            return False, 0.0, 0.0
        # diffusers defaults to float frames in [0.0, 1.0]; scale only float arrays to 8-bit range
        if is_float and float(arr.max()) <= 1.05:
            arr = arr * 255.0
        mean_v = float(arr.mean())
        std_v = float(arr.std())
    except ImportError:
        import math

        raw_vals = [x for f in frames for row in f for px in row for x in px]
        is_float = any(isinstance(v, float) for v in raw_vals)
        vals = [float(v) for v in raw_vals]
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            return False, 0.0, 0.0
        if is_float and vals and max(vals) <= 1.05:
            vals = [v * 255.0 for v in vals]
        mean_v = sum(vals) / max(len(vals), 1)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / max(len(vals), 1))
    return (std_v > 2.5 and 3.0 < mean_v < 252.0), mean_v, std_v


def _run_jobs(
    jobs: list[dict[str, Any]],
    inputs_dir: Path,
    work_dir: Path,
    run_id: str,
    log_path: Path,
) -> int:
    import gc
    import importlib.metadata as _imeta
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    runtime_versions = {
        "python": sys.version.split()[0],
        "torch": getattr(torch, "__version__", "unknown"),
        "diffusers": _imeta.version("diffusers"),
        "transformers": _imeta.version("transformers"),
        "accelerate": _imeta.version("accelerate"),
        "wan_model_revision": WAN_MODEL_REVISION,
    }

    # T4 (14.56 GiB, sm_75) lacks native bf16: keep VAE in fp32 and DiT in fp16 with
    # tiled/sliced VAE + sequential CPU offload (proven in E06: 2.52 GiB peak vs 14.39 GiB OOM).
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", revision=WAN_MODEL_REVISION, torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(model_id, vae=vae, revision=WAN_MODEL_REVISION, torch_dtype=torch.float16)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing("max")
    pipe.enable_sequential_cpu_offload()
    offload_mode = "sequential_cpu_offload"

    succeeded = 0
    for job in jobs:
        sid = job["shot_id"]
        kf_path = inputs_dir / job["keyframe_file"]
        if not kf_path.exists():
            raise FileNotFoundError(f"Missing keyframe input for {sid}: {kf_path}")
        out_path = work_dir / job["output_file"]
        width, height = int(job["size"][0]), int(job["size"][1])
        num_frames = int(job["frames"])
        steps = int(job["steps"])
        fps = int(job.get("fps", 24))
        base_seed = int(job.get("seed", 42))
        image = load_image(str(kf_path)).resize((width, height))

        for attempt in (1, 2):
            seed = base_seed + (attempt - 1)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            status = "ok"
            err = None
            vram_gb = None
            try:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                with torch.inference_mode():
                    out = pipe(
                        image=image,
                        prompt=job["prompt"],
                        negative_prompt=WAN_NEGATIVE_PROMPT,
                        height=height,
                        width=width,
                        num_frames=num_frames,
                        num_inference_steps=steps,
                        guidance_scale=WAN_GUIDANCE_SCALE,
                        generator=gen,
                    )
                frames = out.frames[0]
                ok, mean_v, std_v = _frames_valid(frames)
                if not ok:
                    raise RuntimeError(f"fp16 NaN/black-frame guard triggered (mean={mean_v:.2f}, std={std_v:.2f})")
                export_to_video(frames, str(out_path), fps=fps)
                if not out_path.exists() or out_path.stat().st_size == 0:
                    raise RuntimeError(f"export_to_video produced missing/empty file: {out_path}")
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
                "gpu": gpu_name,
                "params": {
                    "size": [width, height],
                    "frames": num_frames,
                    "steps": steps,
                    "fps": fps,
                    "guidance_scale": WAN_GUIDANCE_SCALE,
                    "offload": offload_mode,
                    "prompt": job["prompt"],
                    "negative_prompt": WAN_NEGATIVE_PROMPT,
                    "runtime_versions": runtime_versions,
                },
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
                "git_sha": job.get("git_sha"),
                "host": "kaggle-t4",
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if status == "ok":
                succeeded += 1
                break

    return succeeded


def main() -> None:
    _ensure_deps()
    work_dir = Path.cwd()
    spec, inputs_dir = _locate_or_unpack_bundle(work_dir)
    jobs: list[dict[str, Any]] = spec["jobs"]
    run_id = spec.get("run_id", "kaggle-manual")
    log_path = work_dir / "gpu_runs.jsonl"

    print(f"[wan_worker] Starting {len(jobs)} job(s) sequentially on T4:0...")
    succeeded = _run_jobs(jobs, inputs_dir, work_dir, run_id, log_path)
    print(f"[wan_worker] Done ({succeeded}/{len(jobs)} succeeded).")
    if jobs and succeeded == 0:
        raise RuntimeError("wan_worker produced 0 valid clips; inspect gpu_runs.jsonl for errors.")


if __name__ == "__main__":
    main()
