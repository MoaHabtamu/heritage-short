# The Heritage Short — Reproducible Multi-Model Film Pipeline

A code-driven mini-studio that turns a single validated contract (`storyboard.json`) into keyframes, moving shots, original score, narration, burned-in subtitles, an AI disclosure end card, and finished vertical (`9:16`) and horizontal (`16:9`) MP4 films — built at **$0.00 out-of-pocket cost**.

## Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` (tested on FFmpeg 7.1 with `libass`, `sidechaincompress`, and `loudnorm`)
- `make`

## One-Command Quickstart

```bash
# 1. Install dependencies
make setup

# 2. Validate storyboard.json against schema/storyboard.schema.json + semantic rules
make validate

# 3. Preview what will hit cache vs regenerate (zero API calls)
make plan

# 4. Build both 9:16 and 16:9 films end-to-end
make film
```

### Three Honest Execution Tiers

| Mode | Command | Credentials Needed | What Happens |
| --- | --- | --- | --- |
| **Clean-Clone Verification** | `make film OFFLINE=1` | None | Validates `storyboard.json`, hits committed `outputs/` + `manifest.json` cache (`28/28 HIT`), deterministically re-assembles `outputs/film/heritage_9x16.mp4` and `heritage_16x9.mp4` via FFmpeg (~6–12 min cold CPU encode depending on hardware; ~2 min with warm `outputs/segments/`). |
| **Live API + Local Motion** | `make film GPU_EXECUTOR=kenburns` | `.env` (`GEMINI_API_KEY`, `CF_*`) | Regenerates any edited narration or keyframe shots via live APIs and animates shots deterministically with FFmpeg Ken Burns (zero GPU queue wait). |
| **Full Live + Kaggle GPU** | `make film GPU_EXECUTOR=kaggle` | `.env` + `~/.kaggle/kaggle.json` | Batches *only* dirty Wan 2.2 shots and ACE-Step 1.5 score candidates into Kaggle T4 kernels, merges `gpu_runs.jsonl`, and assembles final MP4s. (`GPU_EXECUTOR=manual` writes a checksummed bundle for manual notebook execution and `inbox/` ingest.) |

## Useful Commands

```bash
make smoke                              # 1 minimal call per configured provider -> runs.jsonl
make radio-cut                          # Narration + placeholder pad on black + subtitles (User Test #1)
make stage STAGE=keyframes ONLY=s03     # Regenerate a single shot's keyframes
make costs                              # Regenerate COSTS.md from runs.jsonl
make test                               # Run schema, semantic, and cache-invalidation unit tests
make check-secrets                      # Scan tracked files for accidental keys/tokens
uv run python -m pipeline.cli ceiling-tts --lang am-ET --lang-name Amharic --text "..."  # Multilingual TTS->ASR benchmark
```

## Repository Map

- `storyboard.json` — Single contract: shots, rationales, durations, prompts, seeds, framing, narration, subtitles, music cues.
- `schema/storyboard.schema.json` — JSON Schema Draft 2020-12 validated before every stage.
- `pipeline/` — Modular stages (`script`, `narration`, `keyframes`, `shots`, `music`, `assemble`) + `contract`, `cache`, `retry`, `runlog`, `measure`, `costs`.
- `gpu/` — Kaggle T4 batch workers for Wan 2.2 TI2V-5B and ACE-Step 1.5.
- `runs.jsonl` — Append-only telemetry (one JSON line per actual model attempt, failures preserved).
- `DESIGN.md` — Audience, intent, User Test #1 (radio cut), User Test #2 (near-final), and storyboard diffs.
- `ARCHITECTURE.md` — Stage DAG, content-addressed caching, retry/fallback ladders, and Kaggle boundary.
- `EXPERIMENTS.md` — Hypothesis-driven experiments linked to `runs.jsonl`.
- `FAILURES.md` — Real blockers encountered and how they were resolved or worked around.
- `COSTS.md` — Measured latency, GPU minutes, and list-price cost equivalents.
- `ETHICS.md` — Consent attestations, licences, and AI disclosure/provenance plan.
