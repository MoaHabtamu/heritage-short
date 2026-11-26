# Failure & Troubleshooting Journal

Record every real blocker as it happens: **Symptom → Root Cause → Attempts Tried → Fix / Workaround → Time Lost**. Keep failed calls in `runs.jsonl` as verifiable evidence.

---

### `F01` — `google-genai 3.6.1` defaults to `v1` where `speechConfig` is absent (400 `INVALID_ARGUMENT`)
- **Timestamp (EAT):** 2026-11-26 00:45 EAT
- **Run / Call ID:** `r20261125T214408Z-16eef4` / `c-570f7035` (`git_sha: c78c01d`)
- **Stage / Provider:** `smoke` / `google-ai-studio` (`gemini-3.8-flash-tts`)
- **Symptom / Error:** `400 INVALID_ARGUMENT: Invalid JSON payload received. Unknown name "speechConfig" at 'generation_config': Cannot find field.`
- **Root Cause:** `google-genai>=3.6` defaults to API version `v1`, which does not expose `speechConfig` or `gemini-3.8-flash-tts` in `models.list()`.
- **What I Tried:**
  1. Listed models via default `genai.Client(api_key=...)` — confirmed `gemini-3.8-flash` was present, while `gemini-3.8-flash-tts` was missing on `v1`.
  2. Probed `api_version="v1beta"` and `api_version="v1alpha"` — both listed `models/gemini-3.8-flash-tts` and returned valid `audio/wav` on the first call.
- **Resolution / Workaround:** Pinned `http_options={"api_version": "v1beta"}` inside `pipeline/providers/gemini.py:_client()`.
- **Time Lost & Lesson:** ~2 minutes. Always run a single-call `make smoke` before batch synthesis; SDK major-version defaults can silently switch API surfaces.

---

### `F02` — `gemini-3.8-flash-tts` Free-Tier Quota Exhausted (3 RPM + 10 RPD) Across Radio Cut & `s09` Revision
- **Timestamp (EAT):** 2026-11-26 00:50 EAT (initial 3 RPM / 10 RPD hit) and 2026-11-26 01:52 EAT (`s09` revision fallback)
- **Run / Call IDs:** `r20261125T214838Z-c4d0de` / `c-34d35de1` (3 RPM retry on `s06`, succeeded attempt 2 `c-8e1e9b64`), `c-75e3849d` (10 RPD exhausted on `s08`); `r20261125T225250Z-e4d0a4` / `c-6108b555` (`quota_fallback` on `flash-tts`) → `c-7aebe779` (`ok` on `gemini-3.8-flash-lite-tts` for `s09` rev 2)
- **Stage / Provider:** `narration` / `google-ai-studio` (`gemini-3.8-flash-tts` → `gemini-3.8-flash-lite-tts`)
- **Symptom / Error:** `429 RESOURCE_EXHAUSTED` — Free Tier enforces **3 requests/minute (RPM)** and **10 requests/day (RPD)** per model (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
- **Root Cause:** Early unlogged API version probes + `make smoke` + shots `s01`–`s07` hit Google's free-tier quota guard (`c-75e3849d`), stopping cleanly at `s08` while keeping `s01`–`s07` safely cached in `outputs/manifest.json`. Notably, on immediate rerun 70 seconds later (`r20261125T215119Z-fff0cc`), `s08` (`c-f64243b1`) and `s09` (`c-3fa13e7a`) unexpectedly succeeded on `gemini-3.8-flash-tts` despite the prior `retryDelay: 36583s` message—indicating transient/sharded enforcement of Google's free-tier daily quota. Later, when the author removed the repeated `"አባዬ፣"` from `s09`, regenerating `s09` hit the daily quota again (`c-6108b555`) and triggered the automatic fallback to `gemini-3.8-flash-lite-tts` (`c-7aebe779`).
- **What I Tried:**
  1. Verified `retryDelay` parsing handled the 3 RPM limit automatically on `s06` (slept 60.3s, succeeded on attempt 2).
  2. Verified `models.list()` on `v1beta` exposes `gemini-3.8-flash-lite-tts` with an independent per-model daily quota and identical `Charon` voice.
- **Resolution / Workaround:** Added automatic `quota_fallback` from `gemini-3.8-flash-tts` → `gemini-3.8-flash-lite-tts` in `pipeline/stages/narration.py`. On rerun (`r20261125T215119Z-fff0cc`), `s08` and `s09` rev 1 succeeded on `flash-tts`; after the author's `s09` script edit (`r20261125T225250Z-e4d0a4`), `s09` rev 2 cleanly fell back to `gemini-3.8-flash-lite-tts` (`Charon` voice, `5.53s`), so the final film uses `gemini-3.8-flash-tts` on `s01`–`s08` and `gemini-3.8-flash-lite-tts` on `s09` (both credited in the MP4 metadata comment).
- **Time Lost & Lesson:** ~5 minutes (including the 60s RPM backoff + fallback code). Per-shot content-addressed caching prevented losing the 7 already-synthesized shots when quota hit, and documenting fallback provenance accurately in `manifest.json` + MP4 metadata keeps the audit trail honest.

---

### `F03` — Cloudflare FLUX.2 klein-4B False-Positive Content Flag (`code: 3030`) on Multi-View Portrait Sheet Syntax
- **Timestamp (EAT):** 2026-11-26 01:12 EAT
- **Run / Call ID:** Smoke succeeded (`r20261125T221208Z-a381c3` / `c-e68db927`, `11829 ms`), followed by `character-sheet` HTTP 400 `code: 3030` on `dad` seed `4201` (prior to adding `ref_sheet` error logging), and 12 logged `code: 3030` errors across `ref_sheet` (`19 ok / 12 error` total in `runs.jsonl`).
- **Stage / Provider:** `ref_sheet` / `cloudflare` (`@cf/black-forest-labs/flux-2-klein-4b`)
- **Symptom / Error:** `Cloudflare client error 400: AiError: Your output has been flagged. Please choose another prompt / input image combination (code: 3030)`.
- **Root Cause:** Pipe-delimited `"character portrait sheet ... front and three-quarter view | Style: ..."` prompts triggered Cloudflare's output moderation false positive on FLUX.2 klein-4B.
- **What I Tried:**
  1. Verified credentials and endpoint with a clean landscape smoke test (`11.8s`, valid JPEG).
  2. Tested a natural prose storybook portrait prompt for `dad` (same seed `4201`, `1024×1024`) — succeeded cleanly in `6.8s`.
- **Resolution / Workaround:** Replaced `" | "` prompt concatenation with clean sentence prose (`. `) in `contract.py` and `keyframes.py`, rewrote `ref_sheet_prompt` entries in `storyboard.json` as single shoulders-up storybook portraits, and added error logging + automatic 5-seed prime retry (`+17, +53, +101, +211`) inside `generate_character_sheets()`.
- **Time Lost & Lesson:** ~2 minutes. Natural prose outperforms pipe-separated prompt tags on FLUX.2 klein-4B and avoids spurious moderation flags.

---

### `F04` — FLUX.2 klein-4B Reference-Copy Collapse on 6-Person Group Shot (`s06`, `image_stats.mean 172.0–175.7`)
- **Timestamp (EAT):** 2026-11-26 01:37 EAT
- **Run ID:** `r20261125T223022Z-ae303f` (`keyframes:s06`, all 4 candidates)
- **Stage / Provider:** `keyframes` / `cloudflare` (`@cf/black-forest-labs/flux-2-klein-4b`)
- **Symptom / Error:** All 4 `s06` candidates reproduced the bright neutral-parchment portrait of `boy_golden.jpg` verbatim (`image_stats.mean 172.0–175.7` in `runs.jsonl`) instead of generating the warm dim 6-person family scene in the living room (`mean 66.7–99.1` after fix).
- **Root Cause:** Passing two neutral-parchment portrait reference sheets (`refs: ["dad", "boy"]`) into a complex 6-person monitor-POV prompt caused the 4B image-conditioning branch to over-attend to the portrait reference background and ignore the scene prompt (similarly, 2 of 4 `s05` candidates leaked parchment backgrounds, while `s05 #3` kept the full living room).
- **Resolution / Workaround:** Switched `s06` to `refs: []` with explicit continuity props and clothing anchors (matching `s03`, which produced 4/4 cohesive living-room group shots), and regenerated **only** `s06` via `make stage STAGE=keyframes ONLY=s06` (8/9 other shots remained cache hits).
- **Time Lost & Lesson:** ~1 minute. On 4B reference-conditioned diffusion models, reserve portrait refs for 1–2 person close/medium portraits (`s05`, `s08`, `s09`) and use scene-anchored text prompts for 6-person group shots (`s01`, `s03`, `s06`) and hands-only inserts (`s02`, `s04`, `s07`).

---

### `F05` — ACE-Step 1.5 Rejected by `pip install -e` on Kaggle's Python 3.13 Image
- **Timestamp (EAT):** 2026-11-26 02:11 EAT
- **Run / Call IDs:** `r20261125T231126Z-c021f7` / `c-230b9c8f` (`moahabtamu/heritage-short-acestep-batch`, Kaggle `KernelWorkerStatus.ERROR`)
- **Stage / Provider:** `music` / `kaggle` (`ACE-Step/ACE-Step-1.5`)
- **Symptom / Error:** `ERROR: Package 'ace-step' requires a different Python: 3.13.16 not in '<3.13,>=3.11'` during `pip install --no-deps -e /kaggle/tmp/ACE-Step-1.5`.
- **Root Cause:** Kaggle's current GPU runtime ships Python 3.13.16, while upstream `ACE-Step-1.5/pyproject.toml` caps `requires-python = "<3.13,>=3.11"`.
- **Resolution / Workaround:** Removed `pip install -e` in `gpu/ace_worker.py`, importing directly via `sys.path.insert(0, "/kaggle/tmp/ACE-Step-1.5")` and installing only lightweight missing runtime deps so Kaggle's CUDA PyTorch stays intact.
- **Time Lost & Lesson:** ~2 minutes (pipeline fell back cleanly to local drone without crashing). Always inspect downloaded Kaggle `.log` files immediately after a kernel error.

---

### `F06` — Wan 2.2 TI2V-5B OOM on Kaggle Tesla T4 Under `enable_model_cpu_offload()` (`14.28–14.39 / 14.56 GiB`)
- **Timestamp (EAT):** 2026-11-26 02:18–02:25 EAT
- **Run / Call IDs:** `r20261125T231239Z-f8a3cb` / `kg-a7729ced` (`121f`, `14.28 GiB`) & `kg-b9a77e18` (`121f` retry, `14.28 GiB`), `r20261125T232502Z-f61016` / `kg-db1b6851` (**`81f` still OOM'd at `14.39 GiB`**) → resolved by **`kg-fd73706a`** (`81f`, `sequential_cpu_offload`, **`2.52 GiB`**, `1061.17s`)
- **Stage / Provider:** `shots` (`s02`) / `kaggle` (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`)
- **Symptom / Error:** `CUDA out of memory. Tried to allocate 108.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 98.81 MiB is free` (one failed allocation during denoising under `enable_model_cpu_offload()`).
- **Root Cause:** Whole-module `enable_model_cpu_offload()` keeps the entire 5B DiT on GPU during forward passes, exhausting T4's `14.56 GiB` VRAM even after reducing frames from `121` → `81` (`kg-db1b6851`).
- **Resolution / Workaround:** Switched `gpu/wan_worker.py` to layer-wise `enable_sequential_cpu_offload()` (plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `torch.inference_mode()`, `enable_attention_slicing("max")`), keeping peak VRAM at **`2.52 GiB`** (`kg-fd73706a`) across all four 81-frame T4 runs (`17.7–18.7 min/shot`).
- **Time Lost & Lesson:** ~20 minutes across OOM retries. Cutting frames alone did NOT fix the T4 OOM—only moving from whole-module to layer-wise sequential CPU offload solved it (`E06`).

---

### `F07` — ACE-Step 1.5 `ResidualFSQ` Meta-Tensor Crash & Follow-Up API Retry Under Kaggle's `transformers 5.x`
- **Timestamp (EAT):** 2026-11-26 02:22–02:54 EAT
- **Run / Call IDs:** `r20261125T232217Z-9b02e9` / `c-39efb751` (`ResidualFSQ` meta-tensor crash) and `r20261125T235126Z-3a7969` / `c-b5a42dc6` (3rd Kaggle kernel retry while aligning `acestep.inference.generate_music` kwargs) → resolved cleanly on 4th push (`r20261126T005624Z-1ba9ca`, seeds `101, 202, 303`, `9.4–15.2s/track`)
- **Stage / Provider:** `music` / `kaggle` (`ACE-Step/ACE-Step-1.5`)
- **Symptom / Error:** `RuntimeError: Failed to load model with attention implementations ['eager', 'sdpa']: Tensor.item() cannot be called on meta tensors` at `vector_quantize_pytorch/residual_fsq.py:84` (`assert (levels_tensor > 1).all()`), followed by an inference wrapper invocation error on `c-b5a42dc6` before `inspect.signature`-guarded `GenerationParams`/`GenerationConfig` kwargs (`thinking=False`, `use_cot_*=False`) were added.
- **Root Cause:** Kaggle's preinstalled `transformers` initializes model weights on `torch.device("meta")`, and `vector-quantize-pytorch`'s `ResidualFSQ.__init__` evaluates a Python boolean assertion on a meta tensor; additionally, upstream ACE-Step's `generate_music` wrapper attempted LLM chain-of-thought when `llm_handler=None` unless explicitly disabled.
- **Resolution / Workaround:** During the live Kaggle run (`r20261126T005624Z-1ba9ca`), `gpu/ace_worker.py` bypassed `assert (levels_tensor > 1).all()` with `pass` right after installing `vector-quantize-pytorch` and pinned `transformers>=4.51.0,<4.57.0` plus `thinking=False` / `use_cot_*=False`. After review, `gpu/ace_worker.py` was tightened from `pass` to a narrow meta-tensor guard (`assert levels_tensor.is_meta or (levels_tensor > 1).all()`) with an explicit stderr warning if patching is skipped.
- **Time Lost & Lesson:** ~30 minutes wall-clock across Kaggle queue + 3 failed kernel retries (`6.61 min` failed ACE-Step batch time across `c-230b9c8f`, `c-39efb751`, `c-b5a42dc6` out of `13.25 min` total failed Kaggle batch overhead in `COSTS.md`). Historical `F05`/`F07` rows in `runs.jsonl` captured generic `KernelWorkerStatus.ERROR` because `kaggle.py` previously raised before downloading logs (exact tracebacks above were inspected via manual `kaggle kernels output`); `pipeline/providers/kaggle.py` now performs a best-effort `.log` tail download on kernel errors so future runs preserve tracebacks automatically, and both GPU workers now pin exact upstream commit SHAs and package versions (historical 2026-11-25/26 runs ran against `main`).

---

### `F08` — Wan 2.2 Climax Lens-Flare Washout (`s08`), Frozen `tpad` Tails (`26%` of Film), Silent End Card & Post-AAC Peak Overshoot
- **Timestamp (EAT):** 2026-11-26 08:30 EAT (caught during post-render frame/audio inspection & 3-model Round 3 audit)
- **Run / Call IDs:** `r20261125T235413Z-03a94b` / `kg-aebfd5e5` (`s08` Wan clip), `r20261126T005624Z-1ba9ca` (`heritage_9x16.mp4` rev 1)
- **Stage / Provider:** `shots` + `assemble` (`Wan2.2-TI2V-5B`, `ACE-Step-1.5`, `local-ffmpeg`)
- **Symptom / Error:**
  1. `ffmpeg freezedetect` flagged **21.9s–26.2s** of frozen frames across `s02`, `s03`, `s04`, `s05`, `s06`, `s08` (`26–31%` of the narrative).
  2. In `s08` (the graduation climax), Wan 2.2 drifted brightness (`YAVG 98 → 159`), washed out Dad's face under lens flare, pushed him out of frame, and froze on the blown-out frame for 4.5s.
  3. `silencedetect` showed the entire 3.0s end card (`83.37–86.21s`) was silent because ACE-Step WAVs end with `4.5–4.7s` of trailing silence.
  4. Post-AAC true peak measured `-0.92 dBTP` (`0.08 dB` above the `-1.0 dBTP` broadcast ceiling), and exports carried `yuvj420p` full-range flags instead of broadcast `yuv420p` (`tv`/`bt709`).
- **Root Cause:**
  1. `render_video_segment()` slowed `3.375s` Wan clips up to `1.65×` (`~5.1s`) and filled the remaining `4–6s` via static `tpad=stop_mode=clone`; meanwhile Ken Burns shots rendered at planned `duration_s` (`7.0–8.5s`) even when Amharic narration stretched slots to `8.05–11.17s`.
  2. Wan 2.2 TI2V-5B on bright backlit golden-hour scenes over-amplifies bloom/flare over 81 frames.
  3. `mix_and_master_audio()` passed ACE-Step WAVs straight into `atrim` without stripping trailing silence, and mastering PCM at `-1.0 dBTP` leaves no inter-sample headroom for AAC encoding.
- **Resolution / Workaround:**
  1. Replaced static Wan `tpad=clone` tails with a seamless pixel-matched `1.00 → 1.07` Ken Burns push-in from the exact final frame (`pipeline/providers/ffmpeg.py`), and synced all 9 `storyboard.json` shot durations (`rev 2`, `85.0s` total) to measured speech slots.
  2. Switched `s08` from Wan 2.2 to smooth Ken Burns on `s08 #3` (keeping Dad's face sharp and proud; logged as `E07`).
  3. Added `areverse,silenceremove=...,areverse` on `music_wav`, wired `music.cues[].gain_db`, tightened `mix.true_peak_db` to `-1.5 dBTP`, and forced broadcast `tv`/`bt709` `yuv420p` across all FFmpeg encodes (`E09`).
- **Time Lost & Lesson:** ~40 minutes (including the unused `s08` Wan T4 run + full assembly fix). Always run automated `freezedetect`, `silencedetect`, `ffprobe` color-range checks, and frame-strip visual inspections on the rendered MP4—unit tests alone will not catch frozen tails or Wan flare drift.

---

### `F09` — Gemini ASR Model Churn During Ceiling Benchmark (`404` on `3.8-flash-lite` & `2.5-flash`, `504` on `3.8-flash`)
- **Timestamp (EAT):** 2026-11-26 10:04–10:14 EAT
- **Run / Call IDs:** `r20261126T070422Z-abb8e3` / `c-090a7876` (`am-ET` `404`), `r20261126T070427Z-c5fe9b` / `c-0c37e393` (`om-ET` `404`), resolved in `r20261126T071409Z-0a1994`
- **Stage / Provider:** `ceiling_tts` / `google-ai-studio`
- **Symptom / Error:** `gemini-3.8-flash-lite` returned `404 NOT_FOUND` on `v1beta` (`c-090a7876`, `c-0c37e393`); subsequent diagnostic shell probes showed `gemini-2.5-flash` returned `404` ("no longer available to new users") and `gemini-3.8-flash` timed out (`504 DEADLINE_EXCEEDED`) on inline audio transcription (diagnostic probes not logged to `runs.jsonl`).
- **Root Cause:** Free-tier Gemini model availability shifted across generations, and `gemini-3.8-flash`'s default reasoning budget stalled on inline audio bytes.
- **Resolution / Workaround:** Probed `client.models.list()` and tested fast inline MP3 (`16 kHz mono`, ~34 KB) with `temperature=0.0`; `gemini-3.5-flash-lite` transcribed all 4 Horn of Africa languages cleanly in `3.3–4.4s` each (`r20261126T071409Z-0a1994`). Updated `pipeline/providers/gemini.py:transcribe_audio()` and `pipeline/cli.py:ceiling-tts` to use `16 kHz mono MP3`, `temperature=0.0`, and `gemini-3.5-flash-lite` (now logging `ceiling_tts` and `ceiling_asr` as separate physical calls).
- **Time Lost & Lesson:** ~10 minutes. Always discover available models dynamically via `models.list()` and downsample audio before multimodal ASR evaluation.

---

### `F10` — Amharic Gemination Mispronunciation on `s01` (`እንሻማ`) & Quoted Subtitle-Boundary Bug on `s06`
- **Timestamp (EAT):** 2026-11-26 15:50–16:37 EAT
- **Run / Call IDs:** Caught in User Test #1 (`DESIGN.md`) and resolved in `r20261126T133730Z-47535f` / `c-d7c9f424` (`rev 4`, commit `421d8a3`); `s06` subtitle wrap resolved in commit `a8e458c`
- **Stage / Provider:** `narration` (`gemini-3.8-flash-tts`) + `assemble` (`pipeline/contract.py`)
- **Symptom / Error:**
  1. **Language / TTS prosody:** During in-person User Test #1, Older Sister (`P1`) flagged that Gemini TTS mis-stressed the geminated Amharic verb `እንሻማ` ("scramble/fight for a turn") in `s01` so it sounded odd (`"አንሻማ"`).
  2. **Subtitle wrapping:** In `s06`, `wrap_subtitle_lines()` (`re.split(r"(?<=[.!?—;])\s+")`) missed sentence-ending punctuation followed by a closing quotation mark (`!" `), stranding the word `"None"` at the end of Card 1 (`"Open Facebook for me!" None`).
- **Root Cause:** Amharic orthography does not mark consonant gemination explicitly, so less-frequent geminated verbs can be mis-stressed by neural TTS; in `contract.py`, the regex lookbehind did not account for closing quotation marks after `!`, `?`, or `.`.
- **Resolution / Workaround:**
  1. Replaced `"ላይ ተራ እንሻማ ነበር"` with natural, unambiguous everyday Addis Amharic `"ተራ እንከራከር ነበር"` in `s01.narration.text`, verified `make plan` isolated `27 HIT, 1 MISS`, regenerated solely `narration:s01` (`c-d7c9f424`, `4.22s`, `6.99s` WAV), and rebuilt both MP4s offline (`E12`).
  2. Updated `wrap_subtitle_lines()` in `pipeline/contract.py` to split cleanly after closing quotes (`(?<=[.!?—;]["”'\u2019])\s+`) and added a regression test in `tests/test_cache.py`.
- **Time Lost & Lesson:** ~15 minutes. Native family listening catches Amharic gemination nuances that even the author's repeated listens overlook, and quoted dialogue needs explicit unit tests in subtitle splitters.
