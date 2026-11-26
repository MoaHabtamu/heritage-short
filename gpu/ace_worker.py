"""Kaggle T4 batch worker for ACE-Step 1.5 instrumental score candidates.

Supports embedded gzip+base64 payload (from `kaggle kernels push`), local `job_manifest.json`,
or `/kaggle/input/**/job_manifest.json`. Validates generated WAV files before marking ok and
exits non-zero if all seeds fail.
"""

from __future__ import annotations

import base64
import gzip
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Populated automatically by pipeline/providers/kaggle.py during `prepare_job_bundle`
EMBEDDED_BUNDLE_B64 = ""

os.environ.setdefault("HF_HOME", "/kaggle/tmp/hf_cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/kaggle/tmp/hf_cache/hub")

CLOUD_T4_USD_PER_HOUR = 0.35
# Exact upstream GitHub commit SHA for ACE-Step/ACE-Step-1.5 (verified 2026-11-26; override via env var)
ACESTEP_GIT_REF = os.environ.get("ACESTEP_GIT_REF", "ca1e85fe9430179831e6bc6be790c332190a3866")
ACESTEP_PINNED_DEPS = [
    "loguru==0.7.3",
    "einops==0.8.1",
    "soundfile==0.13.1",
    "scipy==1.15.2",
    "vector-quantize-pytorch==1.22.16",
    "toml==0.10.2",
    "pydantic==2.11.4",
    "transformers==4.56.2",
    "diffusers==0.36.0",
    "accelerate==1.6.0",
]


def _ensure_acestep() -> tuple[Path, str]:
    repo_dir = Path("/kaggle/tmp/ACE-Step-1.5")
    if not repo_dir.exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(repo_dir)], check=True)
        subprocess.run(
            ["git", "-C", str(repo_dir), "remote", "add", "origin", "https://github.com/ACE-Step/ACE-Step-1.5.git"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", ACESTEP_GIT_REF],
            check=True,
        )
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "--detach", "FETCH_HEAD"], check=True)
        # Kaggle runs Python 3.13 while ACE-Step's pyproject.toml pins requires-python <3.13.
        # Skip `pip install -e` (which fails the Python version check) and import directly via sys.path,
        # installing exact pinned lightweight runtime deps while keeping Kaggle's CUDA PyTorch intact.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *ACESTEP_PINNED_DEPS],
            check=True,
        )
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    ace_rev = "unknown"
    try:
        ace_rev = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    # Narrow compatibility guard for vector-quantize-pytorch ResidualFSQ asserting `.all()` on meta tensors
    try:
        import importlib
        import inspect as _insp
        import vector_quantize_pytorch.residual_fsq as _rfsq  # type: ignore

        rfsq_file = Path(_insp.getfile(_rfsq))
        src = rfsq_file.read_text(encoding="utf-8")
        bad = "assert (levels_tensor > 1).all()"
        good = "assert levels_tensor.is_meta or (levels_tensor > 1).all()  # meta-tensor guard"
        if bad in src and good not in src:
            rfsq_file.write_text(src.replace(bad, good), encoding="utf-8")
            importlib.reload(_rfsq)
            print(f"[ace_worker] Applied narrow ResidualFSQ meta-tensor guard in {rfsq_file}")
    except Exception as patch_exc:
        print(f"[ace_worker] WARNING: ResidualFSQ meta-tensor guard skipped: {patch_exc}", file=sys.stderr)

    return repo_dir, ace_rev


def _locate_manifest(work_dir: Path) -> dict[str, Any]:
    if EMBEDDED_BUNDLE_B64:
        raw = gzip.decompress(base64.b64decode(EMBEDDED_BUNDLE_B64))
        return json.loads(raw.decode("utf-8"))["manifest"]

    local_manifest = work_dir / "job_manifest.json"
    if local_manifest.exists():
        return json.loads(local_manifest.read_text(encoding="utf-8"))

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for mpath in sorted(kaggle_input.rglob("job_manifest.json")):
            return json.loads(mpath.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        f"Expected embedded bundle, {local_manifest}, or /kaggle/input/**/job_manifest.json"
    )


def _extract_audio_path(result: Any) -> Path | None:
    """Locate an audio file path returned by ACE-Step's inference wrapper or handler."""
    if isinstance(result, (str, Path)) and Path(result).exists():
        return Path(result)
    if isinstance(result, dict):
        for k in ("audio_path", "save_path", "path", "output_path"):
            val = result.get(k)
            if isinstance(val, (str, Path)) and Path(val).exists():
                return Path(val)
        audios = result.get("audios") or result.get("audio_paths") or []
        if isinstance(audios, list) and audios:
            first = audios[0]
            if isinstance(first, dict) and first.get("path") and Path(first["path"]).exists():
                return Path(first["path"])
            if isinstance(first, (str, Path)) and Path(first).exists():
                return Path(first)
    if hasattr(result, "audios") and getattr(result, "audios"):
        first = result.audios[0]
        if isinstance(first, dict) and first.get("path") and Path(first["path"]).exists():
            return Path(first["path"])
        if hasattr(first, "path") and Path(first.path).exists():
            return Path(first.path)
    return None


def _is_valid_wav(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0
    except Exception:
        return False


def _generate_one_seed(
    handler: Any,
    *,
    caption: str,
    lyrics: str,
    bpm: int,
    musical_key: str,
    duration_s: float,
    seed: int,
    tmp_dir: Path,
    out_wav: Path,
) -> None:
    """Call ACE-Step 1.5 using its official inference wrapper when available, else inspect handler."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Preferred upstream API: acestep.inference.generate_music(dit_handler, llm_handler, params, config, save_dir=...)
    try:
        from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

        params_kwargs: dict[str, Any] = {
            "caption": caption,
            "lyrics": lyrics,
            "bpm": bpm,
            "keyscale": musical_key,
            "duration": duration_s,
            "inference_steps": 8,
            "seed": seed,
            "instrumental": lyrics == "[Instrumental]",
            # Explicitly disable LLM chain-of-thought paths since llm_handler=None
            "thinking": False,
            "use_cot_metas": False,
            "use_cot_caption": False,
            "use_cot_language": False,
        }
        p_sig = inspect.signature(GenerationParams)
        filtered_p = {k: v for k, v in params_kwargs.items() if k in p_sig.parameters}
        params = GenerationParams(**filtered_p)

        cfg_kwargs: dict[str, Any] = {
            "batch_size": 1,
            "seeds": [seed],
            "use_random_seed": False,
            "audio_format": "wav",
        }
        c_sig = inspect.signature(GenerationConfig)
        filtered_c = {k: v for k, v in cfg_kwargs.items() if k in c_sig.parameters}
        config = GenerationConfig(**filtered_c)

        result = generate_music(handler, None, params, config, save_dir=str(tmp_dir))
        produced = _extract_audio_path(result)
    except ImportError:
        # Fallback: inspect AceStepHandler.generate_music signature directly
        sig = inspect.signature(handler.generate_music)
        candidate_kwargs: dict[str, Any] = {
            "captions": caption,
            "caption": caption,
            "lyrics": lyrics,
            "bpm": bpm,
            "key_scale": musical_key,
            "keyscale": musical_key,
            "audio_duration": duration_s,
            "duration": duration_s,
            "seed": seed,
            "seeds": [seed],
            "use_random_seed": False,
            "inference_steps": 8,
            "batch_size": 1,
            "save_dir": str(tmp_dir),
            "save_path": str(out_wav),
        }
        filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        result = handler.generate_music(**filtered)
        produced = _extract_audio_path(result)

    if produced is None:
        # Scan tmp_dir for any freshly written wav/flac/mp3
        found = sorted(tmp_dir.glob("*.wav")) or sorted(tmp_dir.glob("*.flac")) or sorted(tmp_dir.glob("*.mp3"))
        if found:
            produced = found[-1]

    if produced is None or not produced.exists():
        raise RuntimeError(f"ACE-Step did not produce an audio file for seed {seed}")

    # Always transcode to deterministic 48 kHz stereo 16-bit PCM WAV (handles 32-bit float WAV/FLAC/MP3)
    tmp_pcm = out_wav.with_suffix(".pcm.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(produced),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_pcm),
        ],
        check=True,
    )
    os.replace(tmp_pcm, out_wav)

    if not _is_valid_wav(out_wav):
        raise RuntimeError(f"ACE-Step output WAV failed strict PCM validation: {out_wav}")


def main() -> None:
    work_dir = Path.cwd()
    spec = _locate_manifest(work_dir)
    run_id = spec.get("run_id", "kaggle-manual")
    cache_key = spec["cache_key"]
    caption = spec["caption"]
    bpm = int(spec["bpm"])
    musical_key = spec["key"]
    duration_s = float(spec["duration_s"])
    seeds = [int(s) for s in spec["candidate_seeds"]]
    lyrics = "[Instrumental]" if spec.get("instrumental", True) else ""
    log_path = work_dir / "gpu_runs.jsonl"

    repo_dir, ace_rev = _ensure_acestep()
    import importlib.metadata as _imeta
    import torch
    from acestep.handler import AceStepHandler  # type: ignore

    runtime_versions = {
        "python": sys.version.split()[0],
        "acestep_git_ref": ACESTEP_GIT_REF,
        "acestep_git_rev": ace_rev,
        "torch": getattr(torch, "__version__", "unknown"),
        "transformers": _imeta.version("transformers") if _imeta else "unknown",
        "diffusers": _imeta.version("diffusers") if _imeta else "unknown",
        "accelerate": _imeta.version("accelerate") if _imeta else "unknown",
        "vector_quantize_pytorch": _imeta.version("vector-quantize-pytorch") if _imeta else "unknown",
    }

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    handler = AceStepHandler()
    init_res = handler.initialize_service(
        project_root=str(repo_dir),
        config_path="acestep-v15-turbo",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    if isinstance(init_res, tuple) and len(init_res) >= 2 and init_res[1] is False:
        raise RuntimeError(f"ACE-Step initialize_service failed: {init_res[0]}")

    succeeded = 0
    for seed in seeds:
        out_wav = work_dir / f"score_{cache_key}_seed{seed}.wav"
        tmp_dir = Path("/kaggle/tmp") / f"ace_seed_{seed}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        t0 = time.perf_counter()
        status = "ok"
        err = None
        try:
            _generate_one_seed(
                handler,
                caption=caption,
                lyrics=lyrics,
                bpm=bpm,
                musical_key=musical_key,
                duration_s=duration_s,
                seed=seed,
                tmp_dir=tmp_dir,
                out_wav=out_wav,
            )
            succeeded += 1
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
            "gpu": gpu_name,
            "params": {
                "caption": caption,
                "bpm": bpm,
                "key": musical_key,
                "duration_s": duration_s,
                "inference_steps": 8,
                "runtime_versions": runtime_versions,
            },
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
            "git_sha": spec.get("git_sha"),
            "host": "kaggle-t4",
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[ace_worker] Done ({succeeded}/{len(seeds)} succeeded).")
    if seeds and succeeded == 0:
        raise RuntimeError("ace_worker produced 0 valid WAV files; inspect gpu_runs.jsonl.")


if __name__ == "__main__":
    main()
