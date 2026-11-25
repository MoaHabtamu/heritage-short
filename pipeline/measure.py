"""Media inspection, EBU R128 loudness measurement, duck-depth checks, and visual consistency."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat


def probe_media(path: Path) -> dict[str, Any]:
    """Run ffprobe and return parsed format + stream metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "duration_s": float(fmt.get("duration", 0.0)),
        "size_bytes": int(fmt.get("size", 0)),
        "width": int(v_stream["width"]) if v_stream else None,
        "height": int(v_stream["height"]) if v_stream else None,
        "fps": v_stream.get("avg_frame_rate") if v_stream else None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "sample_rate": int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None,
    }


def measure_loudness(path: Path, target_i: float = -14.0, target_tp: float = -1.0, target_lra: float = 11.0) -> dict[str, float]:
    """Run FFmpeg loudnorm pass 1 and parse measured EBU R128 stats."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stderr = proc.stderr
    match = re.search(r"\{\s*\"input_i\"\s*:.*?\}", stderr, re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not parse loudnorm JSON from ffmpeg output for {path}")
    raw = json.loads(match.group(0))
    return {
        "input_i": float(raw["input_i"]),
        "input_tp": float(raw["input_tp"]),
        "input_lra": float(raw["input_lra"]),
        "input_thresh": float(raw["input_thresh"]),
        "target_offset": float(raw["target_offset"]),
    }


def detect_silences(path: Path, noise_db: float = -35.0, min_duration_s: float = 0.8) -> list[tuple[float, float]]:
    """Return list of (silence_start, silence_end) intervals using FFmpeg silencedetect."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration_s}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    starts: list[float] = []
    intervals: list[tuple[float, float]] = []
    for line in proc.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            starts.append(float(m_start.group(1)))
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and starts:
            intervals.append((starts.pop(0), float(m_end.group(1))))
    return intervals


def check_image_valid(path: Path, min_stddev: float = 2.0) -> tuple[bool, dict[str, float]]:
    """Detect corrupted, all-black, or all-grey images (e.g. fp16 NaN failures)."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        stat = ImageStat.Stat(rgb)
        mean_luma = sum(stat.mean) / 3.0
        std_luma = sum(stat.stddev) / 3.0
        ok = std_luma >= min_stddev and (2.0 < mean_luma < 253.0)
        return ok, {"mean": round(mean_luma, 2), "std": round(std_luma, 2)}


def compute_image_similarity(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compute visual similarity score in [0, 1] between two images (histogram cosine; CPU-fast)."""
    def _vec(p: Path) -> list[float]:
        with Image.open(p) as img:
            small = img.convert("RGB").resize((128, 128))
            hist = small.histogram()  # 768 bins (256*3)
            # Downsample to 48 bins (16 per channel) for color/tone stability
            binned = [float(sum(hist[i : i + 16])) for i in range(0, 768, 16)]
            norm = math.sqrt(sum(v * v for v in binned)) or 1.0
            return [v / norm for v in binned]

    va = _vec(path_a)
    vb = _vec(path_b)
    cosine = sum(a * b for a, b in zip(va, vb))
    return {"method": "rgb_hist_cosine_48", "score": round(cosine, 4)}
