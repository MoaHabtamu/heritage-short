"""Kaggle GPU batch executor (auto/kaggle/manual) for Wan 2.2 TI2V-5B and ACE-Step 1.5."""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.cache import atomic_write_json, file_sha256
from pipeline.contract import ROOT_DIR
from pipeline.runlog import merge_external_runs


def _kaggle_cli_cmd() -> list[str]:
    """Return path to the kaggle CLI inside the active Python environment if available."""
    venv_kaggle = Path(sys.executable).resolve().parent / "kaggle"
    if venv_kaggle.exists():
        return [str(venv_kaggle)]
    return ["kaggle"]


def _read_kaggle_json() -> dict[str, Any]:
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not cfg.exists():
        return {}
    try:
        return json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return {}


def kaggle_credentials_available() -> bool:
    has_user = bool(os.environ.get("KAGGLE_USERNAME", "").strip() or _read_kaggle_json().get("username"))
    if not has_user:
        return False
    if os.environ.get("KAGGLE_API_TOKEN", "").strip():
        return True
    if (Path.home() / ".kaggle" / "access_token").exists():
        return True
    if os.environ.get("KAGGLE_USERNAME", "").strip() and os.environ.get("KAGGLE_KEY", "").strip():
        return True
    data = _read_kaggle_json()
    return bool(data.get("username") and data.get("key"))


def resolve_kaggle_username(strict: bool = False) -> str:
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    data = _read_kaggle_json()
    if data.get("username"):
        return str(data["username"]).strip()
    if strict:
        raise RuntimeError(
            "Cannot determine Kaggle username: set KAGGLE_USERNAME in .env or configure ~/.kaggle/kaggle.json"
        )
    return "YOUR_KAGGLE_USERNAME"


def resolve_gpu_executor(requested: str) -> str:
    """Resolve 'auto' to 'kaggle' when credentials exist, else 'kenburns'."""
    if requested != "auto":
        return requested
    return "kaggle" if kaggle_credentials_available() else "kenburns"


def _encode_embedded_bundle(manifest_payload: dict[str, Any], input_files: list[Path]) -> str:
    """Gzip+base64 encode manifest + input files so `kaggle kernels push` transports everything in code_file."""
    bundle_obj: dict[str, Any] = {
        "manifest": manifest_payload,
        "inputs": {},
    }
    for src in input_files:
        if src.exists():
            bundle_obj["inputs"][src.name] = base64.b64encode(src.read_bytes()).decode("ascii")
    raw = json.dumps(bundle_obj, ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=6)
    return base64.b64encode(compressed).decode("ascii")


def prepare_job_bundle(
    job_name: str,
    manifest_payload: dict[str, Any],
    input_files: list[Path],
    worker_script: Path,
    base_dir: Path = ROOT_DIR,
    strict_username: bool = False,
) -> Path:
    """Create a self-contained checksummed job directory in build/kaggle_<job_name>/.

    Writes `job_manifest.json` + `inputs/` for manual runs AND embeds them directly into
    the pushed worker script so `kaggle kernels push` (which only uploads `code_file`)
    reliably transports all job inputs without dataset-propagation race conditions.
    """
    bundle_dir = base_dir / "build" / f"kaggle_{job_name}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    inputs_dir = bundle_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, str]] = []
    copied_paths: list[Path] = []
    for src in input_files:
        if src.exists():
            dst = inputs_dir / src.name
            shutil.copy2(src, dst)
            copied.append({"name": src.name, "sha256": file_sha256(dst)})
            copied_paths.append(dst)

    manifest_payload = dict(manifest_payload)
    manifest_payload["bundled_inputs"] = copied
    atomic_write_json(bundle_dir / "job_manifest.json", manifest_payload)

    # Inject embedded bundle into pushed copy of worker_script
    embedded_b64 = _encode_embedded_bundle(manifest_payload, copied_paths)
    worker_src = worker_script.read_text(encoding="utf-8")
    marker = 'EMBEDDED_BUNDLE_B64 = ""'
    if marker in worker_src:
        bundled_src = worker_src.replace(marker, f'EMBEDDED_BUNDLE_B64 = "{embedded_b64}"', 1)
    else:
        bundled_src = f'EMBEDDED_BUNDLE_B64 = "{embedded_b64}"\n' + worker_src
    (bundle_dir / worker_script.name).write_text(bundled_src, encoding="utf-8")

    username = resolve_kaggle_username(strict=strict_username)
    prefix = os.environ.get("KAGGLE_KERNEL_PREFIX", "").strip() or f"{username}/heritage-short"
    slug = f"{prefix}-{job_name}".replace("_", "-").lower()
    # Title must align cleanly with slug suffix for Kaggle kernel API
    slug_tail = slug.split("/", 1)[-1]
    title = " ".join(part.capitalize() for part in slug_tail.split("-"))

    meta = {
        "id": slug,
        "title": title,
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


def _parse_kernel_status(output: str) -> str:
    """Extract normalized status ('complete', 'error', 'cancel', 'running', 'queued', 'unknown')."""
    lower = output.lower()
    m = re.search(r'has status\s+"?([a-z0-9_.\-]+)"?', lower)
    token = m.group(1) if m else lower
    if token.endswith("complete") or token == "complete":
        return "complete"
    if "error" in token:
        return "error"
    if "cancel" in token:
        return "cancel"
    if "running" in token:
        return "running"
    if "queued" in token:
        return "queued"
    return "unknown"


def push_and_poll_kaggle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    poll_interval_s: int = 45,
    timeout_s: int = 21600,
    accelerator: str | None = "NvidiaTeslaT4",
    runs_path: Path | None = None,
    base_dir: Path = ROOT_DIR,
    initial_wait_s: int = 15,
    min_complete_s: int = 45,
) -> Path:
    """Push a Kaggle GPU kernel, poll until complete, download output, and merge gpu_runs.jsonl."""
    meta = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = meta["id"]
    if "your_kaggle_username" in slug.lower() or slug.startswith("/"):
        raise RuntimeError(f"Invalid Kaggle kernel slug '{slug}'. Set KAGGLE_USERNAME or ~/.kaggle/kaggle.json.")

    kaggle_cmd = _kaggle_cli_cmd()
    push_cmd = [*kaggle_cmd, "kernels", "push", "-p", str(bundle_dir)]
    if accelerator:
        help_proc = subprocess.run([*kaggle_cmd, "kernels", "push", "--help"], capture_output=True, text=True)
        if "--accelerator" in (help_proc.stdout + help_proc.stderr):
            push_cmd.extend(["--accelerator", accelerator])

    t0 = time.perf_counter()
    push_proc = subprocess.run(push_cmd, capture_output=True, text=True, check=True)
    push_out = (push_proc.stdout + "\n" + push_proc.stderr).strip()
    if "error" in push_out.lower() and "successfully pushed" not in push_out.lower():
        raise RuntimeError(f"Kaggle kernel push failed for '{slug}': {push_out}")

    # Wait before first status check so we don't observe the previous kernel version's COMPLETE status
    if initial_wait_s > 0:
        time.sleep(initial_wait_s)

    deadline = time.time() + timeout_s
    seen_active = False

    while time.time() < deadline:
        proc = subprocess.run(
            [*kaggle_cmd, "kernels", "status", slug],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_out = (proc.stdout + "\n" + proc.stderr).strip()
        state = _parse_kernel_status(raw_out)
        if state in ("queued", "running"):
            seen_active = True
        elif state == "complete":
            # Guard against stale COMPLETE from previous run before the new version transitions to queued/running
            if seen_active or (time.perf_counter() - t0) >= min_complete_s:
                break
        elif state in ("error", "cancel"):
            log_tail = ""
            try:
                err_dir = output_dir.parent / f"{output_dir.name}_error_logs"
                err_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [*kaggle_cmd, "kernels", "output", slug, "-p", str(err_dir)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                for log_file in sorted(err_dir.glob("*.log")):
                    tail_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                    if tail_lines:
                        log_tail = f" | log_tail({log_file.name}): " + " \\n ".join(tail_lines)
                        break
            except Exception:
                pass
            raise RuntimeError(f"Kaggle kernel '{slug}' failed ({state}): {raw_out}{log_tail}")
        time.sleep(poll_interval_s)
    else:
        raise TimeoutError(f"Kaggle kernel '{slug}' timed out after {timeout_s}s")

    # Always download into a clean directory so stale outputs from older runs never leak
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [*kaggle_cmd, "kernels", "output", slug, "-p", str(output_dir)],
        check=True,
    )
    wall_s = round(time.perf_counter() - t0, 2)
    atomic_write_json(output_dir / "_kaggle_meta.json", {"slug": slug, "wall_s": wall_s})

    gpu_log = output_dir / "gpu_runs.jsonl"
    if gpu_log.exists():
        if runs_path is not None:
            merge_external_runs(gpu_log, runs_path, base_dir=base_dir)
        else:
            merge_external_runs(gpu_log, base_dir=base_dir)
    return output_dir
