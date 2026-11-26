# The Heritage Short — Reproducible Multi-Model Film Pipeline

A code-driven mini-studio that turns a single validated contract (`storyboard.json`) into keyframes, moving shots, original score, narration, burned-in subtitles, an AI disclosure end card, and finished vertical (`9:16`) and horizontal (`16:9`) MP4 films — built at **$0.00 out-of-pocket cost**.

## Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` (tested on FFmpeg 7.1 with `libass`, `sidechaincompress`, and `loudnorm`)
- `make`

## What It Costs & Measured Runtime (Summary)

Full per-stage tables, free-tier caps, and dated rate-card sources live in [`COSTS.md`](COSTS.md) (auto-generated from `runs.jsonl`):

| Metric | Measured Value |
| --- | --- |
| **Actual out-of-pocket spend** | **`$0.0000`** (100% free tier across Google AI Studio, Cloudflare Workers AI, Kaggle T4) |
| **List-price equivalent (open/free stack)** | **`$0.5572`** across `135` logged non-local AI/GPU attempts (`$0.4333` for `shots`, `$0.0804` `keyframes`, `$0.0218` `ref_sheet`, `$0.0131` `narration`, `$0.0049` `ceiling_tts`, `$0.0033` `music`, `$0.0004` `smoke`) |
| **Kaggle T4 GPU inference** | **`74.85 min`** (`17.7–18.7 min/shot` Wan 2.2 TI2V-5B; `9.4–15.2s/track` ACE-Step 1.5) + `13.25 min` failed batch overhead |
| **Clean-clone offline rebuild (`make film OFFLINE=1`)** | **`~6m 15s`** cold CPU encode (verified byte-identical MP4 SHA-256 on fresh clone) / **`~2 min`** warm (`0` AI calls, `28/28 HIT`) |

## One-Command Quickstart

### 1. Clean-Clone Verification (Zero API Keys Required)
```bash
make setup                # Install exact pinned dependencies from uv.lock
make validate             # Validate storyboard.json against Draft 2020-12 schema + semantic rules
make plan                 # Confirm 28 HIT, 0 MISS, 0 FALLBACK (0 API calls)
make film OFFLINE=1       # Deterministically rebuild both 9:16 and 16:9 MP4s + qc_report.json
```

### 2. Live Credentials Setup (Only Needed to Regenerate or Edit Shots)
```bash
cp .env.example .env
# Populate in .env (never commit .env):
#   GEMINI_API_KEY=...        # Google AI Studio free key (Gemini Flash + Gemini TTS)
#   CF_ACCOUNT_ID=...         # Cloudflare Workers AI account ID (FLUX.2 klein-4B)
#   CF_API_TOKEN=...          # Cloudflare API token with Workers AI Read/Run
#   # Kaggle GPU auth (either env vars OR ~/.kaggle/kaggle.json):
#   KAGGLE_USERNAME=...       # + KAGGLE_KEY=... (or KAGGLE_API_TOKEN=KGAT_...)
make smoke                    # Run 1 minimal smoke call per configured provider -> runs.jsonl
```

### 3. Single-Shot Regeneration Recipe
Edit one keyframe prompt or narration line in `storyboard.json`, then run:
```bash
make plan                 # Verify ONLY the edited shot (+ downstream shot clip if keyframe changed) is MISS
make film                 # Regenerates ONLY the dirty shot and rebuilds both MP4s + qc_report.json
```

### Three Honest Execution Tiers

| Mode | Command | Credentials Needed | What Happens |
| --- | --- | --- | --- |
| **Clean-Clone Verification** | `make film OFFLINE=1` | None | Validates `storyboard.json`, hits committed `outputs/` + `manifest.json` cache (`28/28 HIT`), re-assembles `outputs/film/heritage_9x16.mp4`, `heritage_16x9.mp4`, and `qc_report.json` (`~6m 15s` cold CPU / `~2 min` warm, `0` AI calls). |
| **Live API + Local Motion** | `make film GPU_EXECUTOR=kenburns` | `.env` (`GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`) | Regenerates any edited narration or keyframe shots via live APIs and animates dirty shots deterministically with FFmpeg Ken Burns (zero GPU queue wait). |
| **Full Live + Kaggle GPU** | `make film GPU_EXECUTOR=kaggle` | `.env` + Kaggle auth (`KAGGLE_USERNAME`+`KAGGLE_KEY`, `KAGGLE_API_TOKEN`, or `~/.kaggle/kaggle.json`) | Batches *only* dirty Wan 2.2 shots and ACE-Step 1.5 score candidates into Kaggle T4 kernels, merges `gpu_runs.jsonl`, and assembles final MP4s. |

### Manual Kaggle Handoff (`GPU_EXECUTOR=manual`)
If you prefer running GPU notebooks manually in Kaggle/Colab instead of `kaggle kernels push`:
1. Run `make film GPU_EXECUTOR=manual`. For dirty Wan shots, it writes a self-contained bundle under `build/kaggle_wan22_batch/` (`worker.py` with embedded keyframes + `job_manifest.json` + `inputs/`).
2. Upload/run `build/kaggle_wan22_batch/worker.py` in a Kaggle T4 notebook (`accelerator: GPU T4`), then download its output `<shot_id>_<key>.mp4` files and `gpu_runs.jsonl` into `./inbox/`.
3. Rerun `make film GPU_EXECUTOR=manual`: `shots.py` ingests matching clips from `inbox/`. If the music stage is also dirty, `music.py` writes `build/kaggle_acestep_batch/worker.py`; run it on a Kaggle T4, copy `score_<key>_seed*.wav` + `gpu_runs.jsonl` into `./inbox/`, and rerun `make film GPU_EXECUTOR=manual` to assemble both MP4s.

## Useful Commands

```bash
make smoke                              # 1 minimal call per configured provider -> runs.jsonl
make radio-cut                          # Narration + placeholder pad on black + subtitles (User Test #1)
uv run python -m pipeline.cli script --notes notes.txt --audience "..." --intent "..." --out storyboard.draft.json
uv run python -m pipeline.cli character-sheet --storyboard storyboard.json --candidates 4
make stage STAGE=keyframes ONLY=s07     # Run a single stage for one shot (also saves outputs/runs/<id>/plan.json)
make costs                              # Regenerate COSTS.md from runs.jsonl
make test                               # Run schema, semantic, retry, cost, and cache-invalidation unit tests
make check-secrets                      # Scan tracked files for accidental keys/tokens (strict git exit codes)
uv run python -m pipeline.cli ceiling-tts --lang am-ET --lang-name Amharic --text "..."  # Multilingual TTS->ASR benchmark
```

## Repository Map

- `storyboard.json` — Single contract: shots, rationales, durations, prompts, seeds, framing, narration, subtitles, music cues.
- `schema/storyboard.schema.json` — JSON Schema Draft 2020-12 validated before every stage.
- `pipeline/` — Modular stages (`script`, `narration`, `keyframes`, `shots`, `music`, `assemble`) + `contract`, `cache`, `retry`, `runlog`, `measure`, `costs`.
- `gpu/` — Kaggle T4 batch workers for Wan 2.2 TI2V-5B and ACE-Step 1.5.
- `runs.jsonl` — Append-only telemetry (one JSON line per actual model/local-stage attempt, failures preserved).
- `outputs/film/qc_report.json` — Persisted post-render QC measurements (LUFS, true peak, LRA, `freezedetect`, `silencedetect`, color space, SHA-256).
- `DESIGN.md` — Audience, intent, User Test #1 (radio cut), User Test #2 (near-final), and storyboard diffs.
- `ARCHITECTURE.md` — Stage DAG, content-addressed caching, retry/fallback ladders, and Kaggle boundary.
- `EXPERIMENTS.md` — Hypothesis-driven experiments (`E01`–`E12`) linked to `runs.jsonl`.
- `FAILURES.md` — Real blockers encountered (`F01`–`F10`) and how they were resolved or worked around.
- `COSTS.md` — Measured OK-only latency, GPU minutes, free-tier caps, and dated list-price cost equivalents.
- `ETHICS.md` — Consent attestations, licences, output rights, and AI disclosure/provenance plan.
- `LICENSE` — MIT licence for the pipeline codebase (see `ETHICS.md` for model & output licences and `assets/fonts/LICENSES.txt` for bundled font notices).
