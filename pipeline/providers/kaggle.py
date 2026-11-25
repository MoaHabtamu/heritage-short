"""Kaggle GPU batch executor (auto/kaggle/manual) for Wan 2.2 TI2V-5B and ACE-Step 1.5."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from pipeline.cache import atomic_write_json, file_sha256
from pipeline.contract import ROOT_DIR
from pipeline.runlog import merge_external_runs


def kaggle_credentials_available() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def resolve_gpu_executor(requested: str) -> str:
    """Resolve 'auto' to 'kaggle' when credentials exist, else 'kenburns'."""
    if requested != "auto":
        return requested
    return "kaggle" if kaggle_credentials_available() else "kenburns"


def prepare_job_bundle(
    job_name: str,
    manifest_payload: dict[str, Any],
    input_files: list[Path],
    worker_script: Path,
    base_dir: Path = ROOT_DIR,
) -> Path:
    """Create a self-contained checksummed job directory in build/kaggle_<job_name>/."""
    bundle_dir = base_dir / "build" / f"kaggle_{job_name}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    inputs_dir = bundle_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, str]] = []
    for src in input_files:
        if src.exists():
            dst = inputs_dir / src.name
            shutil.copy2(src, dst)
            copied.append({"name": src.name, "sha256": file_sha256(dst)})

    manifest_payload = dict(manifest_payload)
    manifest_payload["bundled_inputs"] = copied
    atomic_write_json(bundle_dir / "job_manifest.json", manifest_payload)
    shutil.copy2(worker_script, bundle_dir / worker_script.name)

    username = os.environ.get("KAGGLE_USERNAME", "YOUR_KAGGLE_USERNAME")
    prefix = os.environ.get("KAGGLE_KERNEL_PREFIX", f"{username}/heritage-short")
    slug = f"{prefix}-{job_name}".replace("_", "-")
    meta = {
        "id": slug,
        "title": f"Heritage Short {job_name}",
        "code_file": worker_script.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    atomic_write_json(bundle_dir / "kernel-metadata.json", meta)
    return bundle_dir


def push_and_poll_kaggle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    poll_interval_s: int = 45,
    timeout_s: int = 21600,
    accelerator: str | None = "NvidiaTeslaT4",
) -> Path:
    """Push a Kaggle GPU kernel, poll until complete, download output, and merge gpu_runs.jsonl."""
    meta = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = meta["id"]

    push_cmd = ["kaggle", "kernels", "push", "-p", str(bundle_dir)]
    if accelerator:
        # Check if this kaggle CLI version supports --accelerator
        help_txt = subprocess.run(
            ["kaggle", "kernels", "push", "--help"], capture_output=True, text=True
        ).stdout
        if "--accelerator" in help_txt:
            push_cmd.extend(["--accelerator", accelerator])

    subprocess.run(push_cmd, check=True)
    deadline = time.time() + timeout_s

    while time.time() < deadline:
        proc = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            check=True,
        )
        status_out = (proc.stdout + proc.stderr).lower()
        if "complete" in status_out:
            break
        if "error" in status_out or "cancel" in status_out:
            raise RuntimeError(f"Kaggle kernel '{slug}' failed: {proc.stdout.strip()}")
        time.sleep(poll_interval_s)
    else:
        raise TimeoutError(f"Kaggle kernel '{slug}' timed out after {timeout_s}s")

    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(output_dir)],
        check=True,
    )
    gpu_log = output_dir / "gpu_runs.jsonl"
    if gpu_log.exists():
        merge_external_runs(gpu_log)
    return output_dir
