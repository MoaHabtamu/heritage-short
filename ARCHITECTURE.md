# Pipeline Architecture

## 1. Stage DAG & Contract Boundaries

Every stage reads `storyboard.json` (validated first against `schema/storyboard.schema.json` — including required `consent_ref` pointers, while actual human consent approval is recorded in `ETHICS.md` — plus semantic invariants in `pipeline/contract.py`) and writes content-addressed artifacts tracked in `outputs/manifest.json`.

```mermaid
flowchart LR
    Notes[Optional notes -> script.py\nGemini Flash / Agent Draft] --> SB[storyboard.json + schema]
    SB --> S1[narration.py\nGemini TTS]
    SB --> S2[keyframes.py\nFLUX.2 klein-4B]
    S2 --> S3[shots.py\nWan 2.2 Kaggle / Ken Burns]
    SB --> S4[music.py\nACE-Step 1.5 / Fallback]
    S1 --> S5[assemble.py\nFFmpeg 7.1 + Pillow]
    S3 --> S5
    S4 --> S5
    S5 --> V916[heritage_9x16.mp4 + qc_report.json]
    S5 --> H169[heritage_16x9.mp4]
    CLI[ceiling-tts CLI\nGemini TTS -> ASR] --> Bench[outputs/ceiling/benchmark_results.json]
```

## 2. Stage Contracts & Cache Keys

Cache keys are 16-character SHA-256 prefixes over canonical UTF-8 JSON (`pipeline/cache.py`):

| Stage | Reads | Writes | Hashed into `cache_key` | Excluded Intentionally |
| --- | --- | --- | --- | --- |
| `script` *(optional)* | Plain-text notes / CLI flags | `storyboard.draft.json` | N/A (interactive pre-production draft; production `storyboard.json` was authored and revised directly with schema validation) | — |
| `narration` | `shots[i].narration`, `defaults.narration` | `outputs/narration/<sid>_<key>.wav` | `STAGE_VERSION`, model, language, voice, style, text, pronounce | `subtitle_en`, `lead_in_s` |
| `keyframes` | `style`, `characters`, `locations`, `shots[i].keyframe`, `refs/` | `outputs/keyframes/<sid>/<key>_c{0..n}.jpg` | `STAGE_VERSION`, model, resolved prompt, seed, size, steps, negative, SHA-256 of ref files | `keyframe.selected` (changing candidate pick does not re-call API) |
| `shots` | Selected keyframe bytes, `shots[i].motion`, `defaults.motion` | `outputs/shots/<sid>_<key>.mp4` | `STAGE_VERSION`, **effective engine**, SHA-256 of selected keyframe, motion prompt, seed, frames, steps, size (plus `duration_s` for Ken Burns only; Wan generates fixed `frames` @ `fps` so slot duration tweaks never invalidate GPU clips) | Framing crops (handled per aspect in `assemble`) |
| `music` | `music` block | `outputs/music/score_<key>_seed<n>.wav` | `STAGE_VERSION`, model, caption, bpm, key, duration, instrumental, candidate seeds | `selected_seed`, `selection_reason` (auditioning seeds hits cache) |
| `assemble` | Verified current shot clips, narration WAVs, selected score, `subtitles`, `mix`, `end_card` | `outputs/film/heritage_{9x16,16x9}.mp4`, `outputs/film/qc_report.json` | Per-shot segment keys hash clip SHA + framing + trim; verifies every shot & narration slot against current storyboard keys before assembling (~6m 15s cold CPU encode, ~2 min warm, 0 AI calls) | — |
| `ceiling-tts` *(audit)* | CLI `--lang`, `--text` | `outputs/ceiling/tts_<lang>.wav`, `benchmark_results.json` | Separate physical `ceiling_tts` & `ceiling_asr` rows logged to `runs.jsonl` | — |

### Design Trade-Off: Manual `STAGE_VERSION` vs Hashing `.py` Source
We bump `STAGE_VERSIONS` in `pipeline/cache.py` manually rather than hashing Python source files. Hashing source files would invalidate the entire film on every logging tweak or formatting refactor; manual versioning keeps refactors cache-safe while still allowing deliberate invalidation.

### Engine-Separated Fallback Keys
Fallback engines (e.g., `kenburns_fallback` vs `wan`) are included in the cache key and stored in `outputs/manifest.json`. A temporary Ken Burns fallback can never silently masquerade as a Wan 2.2 render.

## 3. Dual-Aspect Framing (1:1 Square Master)
Generating keyframes at `1024×1024` and Wan clips at `640×640` preserves **56.25%** of pixels for *both* `9:16` (`1080×1920`) and `16:9` (`1920×1080`) exports in a single GPU pass, avoiding the ~32% width degradation of cropping 480p 16:9 to vertical. Per-shot `framing.{v916,h169}.{focus_x,focus_y}` anchors steer crops around faces and key objects.

## 4. Audio Mastering, Video Continuation & Subtitles
1. Each narration WAV is normalized to `-16 LUFS` (48 kHz mono) and placed on the timeline via `adelay`.
2. Score trailing silence is trimmed (`areverse,silenceremove,areverse`) so the end card is never silent, normalized to `-24 LUFS` with a `-3 dB` EQ dip at `2 kHz` for vocal clarity, and shaped by `music.cues[].gain_db` before a `2.0s` final fade-out.
3. `sidechaincompress` ducks music under narration (`threshold=0.02, ratio=6, attack=300ms, release=1500ms`).
4. **Two-pass `loudnorm`** masters the combined mix to `-14 LUFS`, **`-1.5 dBTP`** (leaving inter-sample headroom so post-AAC true peak stays `<= -1.0 dBTP`, measured `-1.27 dBTP` on `rev 4`, `-1.03 dBTP` on `rev 3`, `-1.28 dBTP` on `rev 2`), `LRA=11`, verified again after AAC encoding.
5. **Wan 2.2 tail continuation & broadcast color:** Short 81-frame (`3.375s`) Wan clips are gently slowed up to `1.65×` (`framerate=fps=24`), then extended to the exact narration slot via a pixel-matched `1.00 → 1.07` Ken Burns push-in from the final Wan frame instead of a static `tpad` freeze. All segments and exports encode in broadcast `yuv420p` (`tv` / `bt709`).
6. Separate `v916.ass` and `h169.ass` files burn lossless, balanced 1–2 line English subtitles (`<= 38` chars/line, zero single-word orphans) using bundled OFL fonts (`assets/fonts/`) inside platform-safe margins.

## 5. Retries, Fallback Ladders & Telemetry
- `pipeline/retry.py`: Up to 3 attempts with exponential backoff + jitter + `Retry-After` on HTTP 429/5xx/timeouts; immediate fail-fast on 400/401/403/404/safety/daily-quota errors (covered by `tests/test_retry.py`).
- **Character-sheet vs. Keyframe retry ladders:** `generate_character_sheets()` retries Cloudflare `code: 3030` false positives across 5 prime-offset seeds (`+0, +17, +53, +101, +211`) on `FLUX.2 klein-4B`. Story keyframes (`_generate_with_fallback_ladder()`) step through `FLUX.2 klein-4B (ref-conditioned, 2 seeds)` → `FLUX.2 klein-4B (text-only, 2 seeds)` → `FLUX.1 schnell (text-only)`.
- **Narration delivery & quota guard:** `narration.py` defaults to per-line synthesis (`batch_threshold: 20`) with `Part.speech_metadata.style` over `v1beta` so delivery directions are never spoken aloud and single-line retakes hit exact cache keys, logging any `400 INVALID_ARGUMENT` compatibility retry distinctly and automatically falling back from `gemini-3.8-flash-tts` → `gemini-3.8-flash-lite-tts` when daily quota is exhausted.
- **Hard QC Gate & Freshness Enforcement (`assemble.py` & `shots.py`):** Both standalone `shots` and `assemble` verify upstream keyframe cache keys against the current `storyboard.json` before resolving files (preventing stale clips from entering assembly). After rendering, `assemble.py` runs FFmpeg `freezedetect`, `silencedetect`, and `ffprobe` stream checks (raising on any non-zero detector exit code), persists `outputs/film/qc_report.json`, and **fails the build** if any export violates hard thresholds (`60.0–90.0s` duration, `<= -1.0 dBTP` post-AAC true peak, `-16.5` to `-12.0 LUFS`, `0.0s` narrative freezes, `0` silence events, `yuv420p`).
- **Kaggle GPU boundary & pinned stack:** `shots.py` collects only dirty Wan shots, embeds resized keyframes + `job_manifest.json` directly into the pushed worker script (`build/kaggle_wan22_batch/wan_worker.py`), and dispatches one sequential single-T4 Kaggle batch (`enable_sequential_cpu_offload()`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `fp16` DiT + `fp32` tiled VAE + float-aware NaN/black-frame guard, peaking at `2.52 GiB` VRAM). Both `gpu/wan_worker.py` and `gpu/ace_worker.py` now default to exact 40-char upstream commit SHAs (`WAN_MODEL_REVISION=b8fff7315c768468a5333511427288870b2e9635`, `ACESTEP_GIT_REF=ca1e85fe9430179831e6bc6be790c332190a3866`), exact `==` pip dependency pins, and full `runtime_versions` logging *(note: historical 2026-11-25/26 GPU runs executed against upstream `main` prior to pinning and cannot be retroactively pinned in append-only `runs.jsonl`)*. On kernel failure, `kaggle.py` performs a best-effort `.log` download before raising. On `OFFLINE=1`, all stages (`shots.py` for both Wan & Ken Burns, `music.py` skipping `inbox/`) fail fast on cache miss; without Kaggle credentials or on live Kaggle failure, `kenburns_fallback` / `drone_fallback` render deterministic local fallbacks under isolated cache keys; `GPU_EXECUTOR=manual` exports self-contained bundles (`build/kaggle_wan22_batch/wan_worker.py` and `build/kaggle_acestep_batch/ace_worker.py`) for manual notebook execution and `./inbox/` ingest (documented step-by-step in `README.md`).
- **`runs.jsonl` & `plan.json`:** Both `make film` and `make stage` save `outputs/runs/<run_id>/plan.json` snapshots capturing every cache `HIT`/`MISS`/`FALLBACK`. `runs.jsonl` is strictly append-only (secret-redacted, repo-relative paths, `HERITAGE_EXPERIMENT_ID`, `git_sha` stamped on local and merged Kaggle rows even when workers emit `null`, plus deterministic local `assemble` QC rows; historical rows from initial builds retain their original absolute paths, hostnames, null `experiment_id`, and null `git_sha` on early Kaggle merges and are intentionally never rewritten).
