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

    def _stage_bucket(rec: dict[str, Any]) -> str:
        st = str(rec.get("stage", "unknown"))
        if st == "ceiling_tts":
            params = rec.get("params") or {}
            units = rec.get("units") or {}
            err = str(rec.get("error") or "")
            if "asr_model" in params:
                return "ceiling_tts (TTS+ASR)" if "input_tokens" in units else "ceiling_tts (ASR-only)"
            if rec.get("status") != "ok" and "generateContent" in err:
                return "ceiling_tts (ASR-only)"
        return st

    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in model_records:
        by_stage[_stage_bucket(r)].append(r)

    local_by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in local_records:
        local_by_stage[r.get("stage", "unknown")].append(r)

    total_actual = sum(float(r.get("cost_usd") or 0.0) for r in records)
    total_list = sum(float(r.get("list_usd") or 0.0) for r in records)
    shots_list = sum(float(r.get("list_usd") or 0.0) for r in by_stage.get("shots", []))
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
        f"- **Total logged non-local AI/GPU attempts:** {len(model_records)} (includes API retries, orchestration failures, and historical combined ceiling TTS+ASR rows; plus {len(local_records)} deterministic local FFmpeg rows)",
        f"- **Total GPU inference minutes (Kaggle T4):** {total_gpu_min:.2f} min (plus {orch_min:.2f} min failed Kaggle batch setup/orchestration overhead)",
        f"- **Actual out-of-pocket spend:** `${total_actual:.4f}` (100% free tier)",
        f"- **List-price equivalent (open/free stack):** `${total_list:.4f}`",
        "",
        "## Per-Stage AI Model Breakdown (Excludes Local FFmpeg)",
        "",
        "> `p50` / `p95` latency is computed strictly over **`status == \"ok\"` timed rows** (sample count `n` shown explicitly) so fast OOMs or failed Kaggle kernel crashes never skew inference timing. Failed/orchestration wall-clock time is reported separately.",
        "",
        "| Stage | Attempts (OK / Fail) | OK Timed (`n`) | OK p50 Latency (s) | OK p95 Latency (s) | GPU Inference (min) | Failed / Orch Wall (min) | Actual USD | List-Price Equiv USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for stage in sorted(by_stage.keys()):
        items = by_stage[stage]
        ok_items = [i for i in items if i.get("status") == "ok"]
        fail_items = [i for i in items if i.get("status") != "ok"]
        ok_lat_s = [float(i.get("latency_ms") or 0) / 1000.0 for i in ok_items if (i.get("latency_ms") or 0) > 0]
        p50 = statistics.median(ok_lat_s) if ok_lat_s else 0.0
        p95 = _percentile(ok_lat_s, 95)
        gpu_m = sum(float(i.get("gpu_s") or 0.0) / 60.0 for i in items)
        # Count failed/orchestration wall time only on rows without gpu_s so failed GPU OOMs are never double-counted
        fail_wall_m = sum(
            float(i.get("latency_ms") or 0.0) / 60000.0
            for i in fail_items
            if i.get("gpu_s") is None and (i.get("latency_ms") or 0) > 0
        )
        act = sum(float(i.get("cost_usd") or 0.0) for i in items)
        lst = sum(float(i.get("list_usd") or 0.0) for i in items)
        lines.append(
            f"| `{stage}` | {len(items)} ({len(ok_items)} / {len(fail_items)}) | {len(ok_lat_s)} | {p50:.2f} | {p95:.2f} | {gpu_m:.2f} | {fail_wall_m:.2f} | ${act:.4f} | ${lst:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Deterministic Local FFmpeg & Assembly Breakdown",
            "",
            "| Stage | Logged Runs | Timed (`n`) | p50 Latency (s) | p95 Latency (s) | Total Wall (min) | Actual USD |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage in sorted(local_by_stage.keys()):
        items = local_by_stage[stage]
        lat_s = [float(i.get("latency_ms") or 0) / 1000.0 for i in items if (i.get("latency_ms") or 0) > 0]
        p50 = statistics.median(lat_s) if lat_s else 0.0
        p95 = _percentile(lat_s, 95)
        tot_m = sum(lat_s) / 60.0
        lines.append(f"| `{stage}` | {len(items)} | {len(lat_s)} | {p50:.2f} | {p95:.2f} | {tot_m:.2f} | $0.0000 |")

    lines.extend(
        [
            "",
            "## Observed Free-Tier Limits & Constraints (Measured During Build)",
            "",
            "- **Google AI Studio (`Gemini 3.8 Flash TTS` / `Flash-Lite TTS`):** Free tier enforces **3 RPM** and **10 RPD** on `gemini-3.8-flash-tts` (`F02`); `gemini-3.8-flash-lite` and `gemini-2.5-flash` returned `404 NOT_FOUND` on `v1beta` (`F09`), while `gemini-3.5-flash-lite` handled ASR cleanly.",
            "- **Cloudflare Workers AI (`@cf/black-forest-labs/flux-2-klein-4b`):** **10,000 free Neurons/day** (~50–170 images/day depending on size/ref tiles); portrait prompts encounter stochastic `code: 3030` false positives mitigated via prime-offset seed retries (`E02`).",
            "- **Kaggle GPU (`NVIDIA Tesla T4`):** ~30 free GPU hours/week, **14.56 GiB VRAM** ceiling (requiring `enable_sequential_cpu_offload()` for Wan 2.2 at `2.52 GiB` peak, `E06`), Python `3.13.16` runtime (`F05`), and ~1–2 min session/download setup overhead per kernel push.",
            "",
            "## Rate Card, Sources & Accounting Notes",
            "",
            f"- **Cloudflare Workers AI (`flux-2-klein-4b`):** `${RATE_CARD['cloudflare_flux2_klein_4b_per_512_tile']}` per 512x512 output tile (~`$0.00115`/1024px image; 10,000 free Neurons/day). Source: [Cloudflare Workers AI Pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) (checked `{RATE_CARD_DATE}`).",
            f"- **Google AI Studio (`Gemini Flash` / `Gemini TTS`):** Free tier (`$0.00`); conservative list equivalent `${RATE_CARD['gemini_tts_per_1k_chars']}/1k chars` (TTS) and `${RATE_CARD['gemini_flash_per_1k_input_tokens']}/${RATE_CARD['gemini_flash_per_1k_output_tokens']}` per 1k in/out tokens. Source: [Google Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing) & [Cloud TTS Pricing](https://cloud.google.com/text-to-speech/pricing) (checked `{RATE_CARD_DATE}`).",
            f"- **Kaggle GPU (NVIDIA T4):** Free weekly quota (`$0.00`); list equivalent benchmarked against GCP on-demand T4 (`${RATE_CARD['cloud_t4_per_gpu_hour']}/GPU-hour`). Source: [Google Cloud Compute Engine GPU Pricing](https://cloud.google.com/compute/gpus-pricing) (checked `{RATE_CARD_DATE}`).",
            f"- **Matched-Scope Frontier Video Comparison (Published Rate-Card Counterfactual — Unmeasured):** No paid commercial frontier video API key was available, so this figure is a rate-card counterfactual rather than a measured run. At published commercial video API rates (~`${RATE_CARD['frontier_video_per_second_est']}/s`, e.g., [Google Vertex AI Veo / Gemini Video Pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing), checked `{RATE_CARD_DATE}`), generating the same **13.5s** of raw video clips (`4 × 3.375s` Wan shots, including cut `s08`) would cost ~`${13.5 * RATE_CARD['frontier_video_per_second_est']:.2f}` vs. **`${shots_list:.4f}`** T4 list-price equivalent (`$0.00` actual) for our `shots` stage (or ~`${30 * RATE_CARD['frontier_video_per_second_est']:.2f}` for 30s of commercial video vs. `${total_list:.4f}` list equivalent for this entire project).",
            "- **Historical `runs.jsonl` Accounting & Provenance Caveat:** `runs.jsonl` is strictly append-only and never rewritten. In historical `E10` (`r20261126T071409Z-0a1994`), 3 of 4 `ceiling_tts` rows reused WAVs synthesized 10 min earlier during failed-ASR runs (`F09`) while logging ASR-only latency (`3.80–4.40s`, split into `ceiling_tts (ASR-only)` above) and 1 row (`so-SO`) logged combined TTS+ASR latency (`7.20s`, split into `ceiling_tts (TTS+ASR)` above); `pipeline/cli.py` now logs `ceiling_tts` and `ceiling_asr` as separate physical calls with ASR `usage_metadata`. Similarly, early historical rows retain original local absolute paths, hostnames, null `experiment_id`, and null `git_sha` on early Kaggle merges; all subsequent runs log repo-relative paths, `HERITAGE_EXPERIMENT_ID`, and stamped `git_sha`.",
            "- **Automated Hard QC Gate (`outputs/film/qc_report.json`):** `assemble.py` enforces hard pass/fail thresholds on every export (`60.0–90.0s` runtime, `<= -1.0 dBTP` post-AAC true peak, `-16.5` to `-12.0 LUFS`, `0.0s` narrative freezes, `0` silence events, `yuv420p`) and fails the build if any metric or FFmpeg/FFprobe detector exits out of spec.",
            "",
        ]
    )

    md = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(md, encoding="utf-8")
    return md
