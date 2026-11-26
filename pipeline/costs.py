"""Transparent list-price cost estimator and COSTS.md report generator."""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.runlog import DEFAULT_RUNS_PATH, read_runs

# Dated public list-price equivalents (USD) used only for COSTS.md comparisons.
# Actual spend on free tiers is always logged separately as cost_usd = 0.0.
RATE_CARD_DATE = "2026-11-25"
RATE_CARD: dict[str, Any] = {
    "cloudflare_flux2_klein_4b_per_512_tile": 0.000287,  # ~4 tiles per 1024x1024 image -> ~$0.00115/img
    "cloudflare_flux1_schnell_per_image": 0.00011,
    "gemini_flash_per_1k_input_tokens": 0.00015,
    "gemini_flash_per_1k_output_tokens": 0.00060,
    "gemini_tts_per_1k_chars": 0.016,  # conservative list-price equivalent
    "cloud_t4_per_gpu_hour": 0.35,  # GCP n1-standard + NVIDIA T4 on-demand reference
    "frontier_video_per_second_est": 0.35,  # reference estimate for commercial video APIs
}


def estimate_list_usd(
    provider: str,
    model: str,
    units: dict[str, Any] | None = None,
    gpu_s: float | None = None,
) -> float:
    units = units or {}
    m = model.lower()
    if provider == "cloudflare":
        if "flux-2-klein" in m:
            tiles = float(units.get("out_tiles_512", 4)) + float(units.get("in_tiles_512", 0))
            return round(tiles * RATE_CARD["cloudflare_flux2_klein_4b_per_512_tile"], 6)
        return round(RATE_CARD["cloudflare_flux1_schnell_per_image"], 6)
    if provider == "google-ai-studio":
        if "tts" in m:
            chars = float(units.get("chars", 0))
            return round((chars / 1000.0) * RATE_CARD["gemini_tts_per_1k_chars"], 6)
        in_tok = float(units.get("input_tokens", 0))
        out_tok = float(units.get("output_tokens", 0))
        return round(
            (in_tok / 1000.0) * RATE_CARD["gemini_flash_per_1k_input_tokens"]
            + (out_tok / 1000.0) * RATE_CARD["gemini_flash_per_1k_output_tokens"],
            6,
        )
    if provider in ("kaggle", "colab") and gpu_s is not None:
        gpu_count = float(units.get("gpu_count", 1))
        return round((gpu_s * gpu_count / 3600.0) * RATE_CARD["cloud_t4_per_gpu_hour"], 6)
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def generate_costs_md(runs_path: Path = DEFAULT_RUNS_PATH, out_path: Path | None = None) -> str:
    records = read_runs(runs_path)
    model_records = [r for r in records if r.get("provider") != "local-ffmpeg"]
    local_records = [r for r in records if r.get("provider") == "local-ffmpeg"]
    kaggle_orch_s = sum(
        float(r.get("latency_ms") or 0) / 1000.0
        for r in model_records
        if r.get("provider") == "kaggle" and r.get("gpu_s") is None
    )

    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in model_records:
        by_stage[r.get("stage", "unknown")].append(r)

    total_actual = sum(float(r.get("cost_usd") or 0.0) for r in records)
    total_list = sum(float(r.get("list_usd") or 0.0) for r in records)
    total_gpu_min = sum(float(r.get("gpu_s") or 0.0) / 60.0 for r in records)
    orch_min = kaggle_orch_s / 60.0

    lines = [
        "# Measured Costs, Latency, and GPU Usage",
        "",
        f"> Auto-generated from `runs.jsonl` on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.",
        f"> Rate card date: `{RATE_CARD_DATE}`.",
        "",
        "## Summary",
        "",
        f"- **Total logged non-local AI/GPU attempts:** {len(model_records)} (includes API retries, orchestration failures, and combined ceiling TTS+ASR rows; plus {len(local_records)} deterministic local FFmpeg rows)",
        f"- **Total GPU inference minutes (Kaggle T4):** {total_gpu_min:.2f} min (plus {orch_min:.2f} min failed Kaggle batch setup/orchestration overhead)",
        f"- **Actual out-of-pocket spend:** `${total_actual:.4f}` (100% free tier)",
        f"- **List-price equivalent (open/free stack):** `${total_list:.4f}`",
        "",
        "## Per-Stage AI Model Breakdown (Excludes Local FFmpeg)",
        "",
        "| Stage | Attempts (OK / Fail) | p50 Latency (s) | p95 Latency (s) | GPU Inference (min) | Actual USD | List-Price Equiv USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for stage in sorted(by_stage.keys()):
        items = by_stage[stage]
        ok_n = sum(1 for i in items if i.get("status") == "ok")
        fail_n = len(items) - ok_n
        lat_s = [float(i.get("latency_ms", 0)) / 1000.0 for i in items if float(i.get("latency_ms") or 0) > 0]
        p50 = statistics.median(lat_s) if lat_s else 0.0
        p95 = _percentile(lat_s, 95)
        gpu_m = sum(float(i.get("gpu_s") or 0.0) / 60.0 for i in items)
        act = sum(float(i.get("cost_usd") or 0.0) for i in items)
        lst = sum(float(i.get("list_usd") or 0.0) for i in items)
        lines.append(
            f"| `{stage}` | {len(items)} ({ok_n} / {fail_n}) | {p50:.2f} | {p95:.2f} | {gpu_m:.2f} | ${act:.4f} | ${lst:.4f} |"
        )

    lines.extend(
        [
            "",
            f"*Deterministic local FFmpeg renders logged separately:* `{len(local_records)}` rows (`$0.0000`, `0.00` GPU min).",
            "",
            "## Rate Card & Assumptions",
            "",
            f"- **Cloudflare Workers AI (`flux-2-klein-4b`):** `${RATE_CARD['cloudflare_flux2_klein_4b_per_512_tile']}` per 512x512 output tile (10,000 free Neurons/day).",
            f"- **Google AI Studio (`Gemini Flash` / `Gemini TTS`):** Free tier (`$0.00`); list equivalent `${RATE_CARD['gemini_tts_per_1k_chars']}/1k chars` (TTS) and `${RATE_CARD['gemini_flash_per_1k_input_tokens']}/${RATE_CARD['gemini_flash_per_1k_output_tokens']}` per 1k in/out tokens.",
            f"- **Kaggle GPU (NVIDIA T4):** Free weekly quota (`$0.00`); list equivalent benchmarked against GCP on-demand T4 (`${RATE_CARD['cloud_t4_per_gpu_hour']}/GPU-hour`).",
            f"- **Frontier Comparison (Unmeasured Estimate Only):** No paid commercial frontier video API key was available; published commercial video API pricing (~`${RATE_CARD['frontier_video_per_second_est']}/s`) implies ~`${30 * RATE_CARD['frontier_video_per_second_est']:.2f}` for 30s of commercial video (or ~`${13.5 * RATE_CARD['frontier_video_per_second_est']:.2f}` for the 13.5s of Wan 2.2 clips we generated) vs. `${total_list:.4f}` list equivalent (`$0.00` actual) for this entire project.",
            "",
        ]
    )

    md = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(md, encoding="utf-8")
    return md
