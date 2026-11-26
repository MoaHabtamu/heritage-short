# Measured Costs, Latency, and GPU Usage

> Auto-generated from `runs.jsonl` on 2026-11-26 14:51 UTC.
> Rate card date: `2026-11-25`.

## Summary

- **Total logged non-local AI/GPU attempts:** 135 (includes API retries, orchestration failures, and historical combined ceiling TTS+ASR rows; plus 32 deterministic local FFmpeg rows)
- **Total GPU inference minutes (Kaggle T4):** 74.85 min (plus 13.25 min failed Kaggle batch setup/orchestration overhead)
- **Actual out-of-pocket spend:** `$0.0000` (100% free tier)
- **List-price equivalent (open/free stack):** `$0.5572`

## Per-Stage AI Model Breakdown (Excludes Local FFmpeg)

> `p50` / `p95` latency is computed strictly over **`status == "ok"` timed rows** (sample count `n` shown explicitly) so fast OOMs or failed Kaggle kernel crashes never skew inference timing. Failed/orchestration wall-clock time is reported separately.

| Stage | Attempts (OK / Fail) | OK Timed (`n`) | OK p50 Latency (s) | OK p95 Latency (s) | GPU Inference (min) | Failed / Orch Wall (min) | Actual USD | List-Price Equiv USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ceiling_tts` | 6 (4 / 2) | 4 | 4.13 | 7.20 | 0.00 | 0.00 | $0.0000 | $0.0049 |
| `keyframes` | 62 (62 / 0) | 62 | 11.81 | 16.24 | 0.00 | 0.00 | $0.0000 | $0.0804 |
| `music` | 6 (3 / 3) | 3 | 9.45 | 15.19 | 0.57 | 6.61 | $0.0000 | $0.0033 |
| `narration` | 17 (14 / 3) | 14 | 4.59 | 5.65 | 0.00 | 0.00 | $0.0000 | $0.0131 |
| `ref_sheet` | 31 (19 / 12) | 19 | 8.87 | 13.21 | 0.00 | 0.00 | $0.0000 | $0.0218 |
| `shots` | 8 (4 / 4) | 4 | 1112.15 | 1124.55 | 74.28 | 7.42 | $0.0000 | $0.4333 |
| `smoke` | 5 (4 / 1) | 4 | 44.59 | 111.60 | 0.00 | 0.00 | $0.0000 | $0.0004 |

## Deterministic Local FFmpeg & Assembly Breakdown

| Stage | Logged Runs | Timed (`n`) | p50 Latency (s) | p95 Latency (s) | Total Wall (min) | Actual USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `assemble` | 1 | 1 | 160.31 | 160.31 | 2.67 | $0.0000 |
| `music` | 4 | 4 | 2.15 | 2.20 | 0.14 | $0.0000 |
| `shots` | 27 | 27 | 3.23 | 5.10 | 1.66 | $0.0000 |

## Observed Free-Tier Limits & Constraints (Measured During Build)

- **Google AI Studio (`Gemini 3.8 Flash TTS` / `Flash-Lite TTS`):** Free tier enforces **3 RPM** and **10 RPD** on `gemini-3.8-flash-tts` (`F02`); `gemini-3.8-flash-lite` and `gemini-2.5-flash` returned `404 NOT_FOUND` on `v1beta` (`F09`), while `gemini-3.5-flash-lite` handled ASR cleanly.
- **Cloudflare Workers AI (`@cf/black-forest-labs/flux-2-klein-4b`):** **10,000 free Neurons/day** (~50–170 images/day depending on size/ref tiles); portrait prompts encounter stochastic `code: 3030` false positives mitigated via prime-offset seed retries (`E02`).
- **Kaggle GPU (`NVIDIA Tesla T4`):** ~30 free GPU hours/week, **14.56 GiB VRAM** ceiling (requiring `enable_sequential_cpu_offload()` for Wan 2.2 at `2.52 GiB` peak, `E06`), Python `3.13.16` runtime (`F05`), and ~1–2 min session/download setup overhead per kernel push.

## Rate Card, Sources & Accounting Notes

- **Cloudflare Workers AI (`flux-2-klein-4b`):** `$0.000287` per 512x512 output tile (~`$0.00115`/1024px image; 10,000 free Neurons/day). Source: [Cloudflare Workers AI Pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) (checked `2026-11-25`).
- **Google AI Studio (`Gemini Flash` / `Gemini TTS`):** Free tier (`$0.00`); conservative list equivalent `$0.016/1k chars` (TTS) and `$0.00015/$0.0006` per 1k in/out tokens. Source: [Google Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing) & [Cloud TTS Pricing](https://cloud.google.com/text-to-speech/pricing) (checked `2026-11-25`).
- **Kaggle GPU (NVIDIA T4):** Free weekly quota (`$0.00`); list equivalent benchmarked against GCP on-demand T4 (`$0.35/GPU-hour`). Source: [Google Cloud Compute Engine GPU Pricing](https://cloud.google.com/compute/gpus-pricing) (checked `2026-11-25`).
- **Matched-Scope Frontier Video Comparison (Unmeasured Estimate Only):** No paid commercial frontier video API key was available. At published commercial video API rates (~`$0.35/s`, e.g., [Google Vertex AI Veo / Gemini Video Pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing), checked `2026-11-25`), generating the same **13.5s** of raw video clips (`4 × 3.375s` Wan shots, including cut `s08`) would cost ~`$4.72` vs. **`$0.4333`** T4 list-price equivalent (`$0.00` actual) for our `shots` stage (or ~`$10.50` for 30s of commercial video vs. `$0.5572` list equivalent for this entire project).
- **Historical `runs.jsonl` Accounting Caveat:** In historical `E10` (`r20261126T071409Z-0a1994`), 3 of 4 `ceiling_tts` rows reused WAVs synthesized 10 min earlier during failed-ASR runs (`F09`) while logging combined TTS/ASR metadata and `$0.00` ASR token list price; `pipeline/cli.py` now logs `ceiling_tts` and `ceiling_asr` as separate physical calls with ASR `usage_metadata` for all future runs (existing `runs.jsonl` history is strictly append-only and never rewritten).
