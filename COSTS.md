# Measured Costs, Latency, and GPU Usage

> Auto-generated from `runs.jsonl` on 2026-11-26 08:17 UTC.
> Rate card date: `2026-11-25`.

## Summary

- **Total AI model / GPU attempts:** 123 (plus 27 deterministic local FFmpeg rows)
- **Total GPU inference minutes (Kaggle T4):** 74.85 min (plus 13.25 min failed Kaggle batch setup/orchestration overhead)
- **Actual out-of-pocket spend:** `$0.0000` (100% free tier)
- **List-price equivalent (open/free stack):** `$0.5432`

## Per-Stage AI Model Breakdown (Excludes Local FFmpeg)

| Stage | Attempts (OK / Fail) | p50 Latency (s) | p95 Latency (s) | GPU Inference (min) | Actual USD | List-Price Equiv USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ceiling_tts` | 6 (4 / 2) | 4.13 | 7.20 | 0.00 | $0.0000 | $0.0049 |
| `keyframes` | 54 (54 / 0) | 11.81 | 16.24 | 0.00 | $0.0000 | $0.0700 |
| `music` | 6 (3 / 3) | 42.39 | 164.44 | 0.57 | $0.0000 | $0.0033 |
| `narration` | 13 (10 / 3) | 5.05 | 23.16 | 0.00 | $0.0000 | $0.0094 |
| `ref_sheet` | 31 (19 / 12) | 8.87 | 13.21 | 0.00 | $0.0000 | $0.0218 |
| `shots` | 8 (4 / 4) | 729.79 | 1124.55 | 74.28 | $0.0000 | $0.4333 |
| `smoke` | 5 (4 / 1) | 44.59 | 111.60 | 0.00 | $0.0000 | $0.0004 |

*Deterministic local FFmpeg renders logged separately:* `27` rows (`$0.0000`, `0.00` GPU min).

## Rate Card & Assumptions

- **Cloudflare Workers AI (`flux-2-klein-4b`):** `$0.000287` per 512x512 output tile (10,000 free Neurons/day).
- **Google AI Studio (`Gemini Flash` / `Gemini TTS`):** Free tier (`$0.00`); list equivalent `$0.016/1k chars` (TTS) and `$0.00015/$0.0006` per 1k in/out tokens.
- **Kaggle GPU (NVIDIA T4):** Free weekly quota (`$0.00`); list equivalent benchmarked against GCP on-demand T4 (`$0.35/GPU-hour`).
- **Frontier Comparison (Unmeasured Estimate Only):** No paid commercial frontier video API key was available; published commercial video API pricing (~`$0.35/s`) implies ~`$10.50` for 30s of generated video vs. `$0.5432` list equivalent (`$0.00` actual) for this entire film.
