# Experiment Log

Target: **≥10 real, single-variable experiments** (`Hypothesis → Change → Measured Result → Decision`), each referencing concrete `run_id` / `call_id` records from `runs.jsonl`. Every entry below was recorded after observing real outputs.

## Summary Index

| ID | Stage | Hypothesis | Single Variable Changed | Key Metric & Result | Decision | `run_id` |
| --- | --- | --- | --- | --- | --- | --- |
| `E01` | `narration` | Moving Gemini TTS to `v1beta` with `Part.speech_metadata.style` and per-line synthesis produces clean Amharic speech under 90s | API version (`v1` → `v1beta`) + `SpeechMetadata(style=...)` | 9/9 shots `ok` (`86.21s` Radio Cut, `-14.06 LUFS`, `-1.0 dBTP`); user rated audio "wonderful" | **Keep** `v1beta` + `SpeechMetadata` + `Charon` | `r20261125T214838Z-c4d0de`, `r20261125T215119Z-fff0cc` |
| `E02` | `ref_sheet` | Natural prose + multi-seed retry overcomes Cloudflare `code: 3030` portrait false positives | Prompt structure (`|` multi-view sheet → prose portrait) + 5-seed retry | Failure rate dropped from 100% block on `dad` seed 4201 to 11/12 valid 1024² portraits (avg ~9.8s/img) | **Keep** prose prompts (`. `) + multi-seed `3030` retry | `r20261125T221348Z-956cb8`, `r20261125T221732Z-44fe5d` |
| `E03` | `ref_sheet` | Explicit East African hair & skin descriptors eliminate FLUX.2 klein-4B Western/South-Asian phenotype drift on Ethiopian fathers | Character prompt phrasing (generic `"Ethiopian father"` → `"East African Ethiopian father ... rich warm brown skin, very short closely cropped tightly coiled black hair"`) | 8/8 authentic Ethiopian portraits matching `boy_golden.jpg` as father & older father; human-selected `dad #2` + `dad_now #2` | **Keep** v2 descriptors; lock `refs/{dad,dad_now,boy}_golden.jpg` | `r20261125T222316Z-8d44f7` |
| `E04` | `keyframes` | Removing neutral-parchment portrait refs on 6-person group shot `s06` eliminates reference-copy collapse (`cosine 0.975`) | `s06.keyframe.refs`: `["dad", "boy"]` → `[]` (scene-anchored prompt) | 0/4 usable scenes with 2 portrait refs (all copied `boy_golden.jpg`, sim `0.92–0.98`) → 4/4 cohesive laughing family living-room scenes; 8/9 other shots hit cache | **Keep** portrait refs for 1–2 person portraits (`s01, s05, s08, s09`), text-only for group/hand shots (`s02, s03, s04, s06, s07`) | `r20261125T223022Z-ae303f`, `r20261125T223749Z-25ed03` |
| `E05` | `keyframes` | Generating 4 candidates per shot and inspecting against a 9:16 crop overlay improves likeness, hand anatomy, and vertical framing vs candidate `#0` | Candidate selection across 36 images (`c0..c3`) with yellow `9:16` crop guides | Changed pick from default `#0` on **8 of 9 shots** (`s01:#2, s02:#0, s03:#2, s04:#1, s05:#3, s06:#3, s07:#1, s08:#3, s09:#3`), eliminating parchment leaks (`s05 #1/#2`), edge crops (`s08`), and 4-person/bearded-Dad drift (`s03 #3 → #2`) | **Keep** 4-candidate generation + 9:16 crop-overlay review | `r20261125T223022Z-ae303f` |
| `E06` | `shots` | Switching Wan 2.2 TI2V-5B on Tesla T4 from `enable_model_cpu_offload()` to `enable_sequential_cpu_offload()` eliminates 14.39 GiB OOM | Offload strategy (`model_cpu_offload` → `sequential_cpu_offload`) at `640×640, 81f, 20 steps` | Peak VRAM dropped **82.5%** (`14.39 GiB` OOM → **`2.52 GiB` OK**); `s02`, `s04`, `s05`, `s08` generated cleanly on Kaggle T4 at `$0.00` actual (`$0.37` list equiv total) | **Keep** `sequential_cpu_offload` as default in `gpu/wan_worker.py` | `r20261125T232502Z-f61016`, `r20261125T235413Z-03a94b` |
| `E07` | `shots` | Replacing Wan 2.2 on backlit graduation climax `s08` with smooth Ken Burns preserves Dad's face and eliminates golden-hour flare washout | `s08.motion.mode`: `"wan"` → `"kenburns"` (`1.00 → 1.09` push-in on `s08 #3`) | Wan `s08` drifted brightness (`YAVG 98 → 159`), washed out Dad's face, and pushed him out of frame; Ken Burns kept Dad's proud expression razor-sharp across the full `10.1s` climax at 0 API/GPU calls | **Keep** Ken Burns on `s08` climax; keep Wan 2.2 on dark/tactile shots (`s02`, `s04`, `s05`) | `r20261125T235413Z-03a94b`, `r20261126T054853Z-e5f83b` |
| `E08` | `keyframes` | Adding explicit East African Ethiopian hair and skin descriptors to group shots `s03` and `s06` (plus tuning `s06`/`s09` framing anchors) fixes cultural phenotype drift and crop edges | `s03`/`s06` prompts (braided/coiled hair, warm brown skin, clean-shaven Dad) + `s06.v916.focus_x: 0.78`, `s09.h169.focus_y: 0.58` | 8/8 valid `flux-2-klein-4b` images (`$0.00`); `s03 #0` renders all 6 Ethiopian family members behind Dad's chair; `s06 #3` frames braided sister, Dad, brother, and boy with zero bisected faces in `9:16`; `s09` keeps both Dad's face and glowing phone visible in `16:9` | **Keep** `s03 #0`, `s06 #3`, and updated `s06`/`s09` framing anchors | `r20261126T054722Z-7c4a20`, `r20261126T070411Z-dc6c8a`, `r20261126T070551Z-b437f7` |
| `E09` | `music` + `assemble` | Selecting ACE-Step seed 101 by loudness-range stability, syncing shot slots to measured speech (`85.0s`), replacing static Wan `tpad` tails with push-in continuations, trimming trailing score silence, and mastering to `-1.5 dBTP` resolves all rev 1 craft defects | Assembly/mix pipeline (`silenceremove`, `cues[].gain_db`, `-1.5 dBTP`, `tv`/`bt709`, Wan tail push-in, lossless balanced subtitles) + `storyboard.json` rev 2 | Narrative freezes dropped **`21.9s → 0.0s`** (gentle 7% push-in tails replace static clones); end-card silence dropped **`2.84s → 0.0s`**; post-AAC loudness **`-14.24 LUFS` / `-1.28 dBTP`** (down from `-0.92 dBTP`); broadcast **`yuv420p` (`tv`/`bt709`)**; seed 101 won on lowest `LRA=4.6 LU` (`85.34s` active, zero loop seam) vs seed 202 (`8.5 LU`) & seed 303 (`6.8 LU`) | **Keep** rev 2 pipeline + ACE-Step seed 101 | `r20261126T005624Z-1ba9ca`, `r20261126T054853Z-e5f83b`, `r20261126T055711Z-2dce8b`, `r20261126T070551Z-b437f7` |
| `E10` | `ceiling_tts` | Benchmarking the film's closing sentence across 4 Horn of Africa languages (`am-ET`, `om-ET`, `ti-ET`, `so-SO`) reveals whether Gemini TTS can scale this heritage pipeline beyond Amharic without native review | Target language (`am-ET` vs `om-ET`, `ti-ET`, `so-SO`), holding voice (`Charon`), `gemini-3.8-flash-lite-tts`, and `gemini-3.5-flash-lite` ASR constant | **Somali (`so-SO`) scored best at `5.6%` CER** (`7.80s`), beating **Amharic (`15.0%`, `5.64s`)**, **Afaan Oromo (`25.0%`, `6.52s`)**, and **Tigrinya (`26.1%`, `6.90s`)**. Oromo lost vowel gemination and hallucinated `"built" → "loved"`; Tigrinya distorted the middle conditional clause | **Do not auto-localize** to `om-ET`/`ti-ET` without native speaker QC; `so-SO` and `am-ET` are viable with human review | `r20261126T071409Z-0a1994` |

---

## Detailed Entries

### `E01` — Gemini 3.8 Flash TTS on `v1beta` with `Part.speech_metadata.style`
- **Hypothesis:** Sending pure Amharic text in `Part.text` and delivery direction in `Part.speech_metadata.style` over `v1beta` avoids spoken English instruction leakage and yields natural Addis Amharic narration fitting within the 60–90s film budget.
- **Controls (held constant):** `storyboard.json` rev 1 (9 trimmed Amharic lines), voice `Charon`, language `am-ET`, 48 kHz mono WAV resample, two-pass `-14 LUFS` EBU R128 mastering.
- **Change:** Pinned `http_options={"api_version": "v1beta"}` after `v1` rejected `speechConfig` (`F01`, `r20261125T214408Z-16eef4`), passed `SpeechMetadata(style=...)`, and ran per-line synthesis (`batch_threshold: 20`).
- **Measured Result (`run_id`: `r20261125T214642Z-38282f`, `r20261125T214838Z-c4d0de`, `r20261125T215119Z-fff0cc`):** Smoke succeeded (`2398 ms`). Shots `s01`–`s07` succeeded on first run (with automatic 60.3s `retryDelay` recovery on `s06` after 3 RPM limit), and `s08`–`s09` completed on rerun. Total Radio Cut runtime `86.21s` (within `60–90s`), master loudness `-14.06 LUFS` / `-1.0 dBTP` / `LRA 5.0 LU`. Native speaker / author judged `radio_cut_9x16.mp4` "wonderful".
- **Decision:** Keep `v1beta` + `Part.speech_metadata.style` + `Charon`. Plan `rev 2` timing updates based on measured WAV durations (`s02`: `10.28s`, `s03`: `10.37s`, `s08`: `9.22s`).

### `E02` — Clearing Cloudflare FLUX.2 klein-4B `code: 3030` Moderation False Positives
- **Hypothesis:** Replacing pipe-separated multi-view sheet prompts (`"portrait sheet ... | Style: ..."`) with natural storybook prose and retrying across prime-offset seeds clears stochastic `code: 3030` moderation rejections without falling back to lower-fidelity models.
- **Controls (held constant):** `@cf/black-forest-labs/flux-2-klein-4b`, `1024×1024`, `steps=4`, same character concepts.
- **Change:** Replaced `" | "` with `". "` in `contract.py`/`keyframes.py`, rewrote `ref_sheet_prompt` as single shoulders-up storybook portraits, and added 5-seed retry (`+17, +53, +101, +211`) on `3030` in `keyframes.py`.
- **Measured Result (`run_id`: `r20261125T221348Z-956cb8`, `r20261125T221524Z-f999e4`, `r20261125T221732Z-44fe5d`):** `dad` went from 0% (`code: 3030` on first call) to 4/4 valid portraits (`8.3–11.7s` each). Multi-seed retry recovered stochastic `3030` flags on `dad_now` and `boy` (11/12 candidates generated cleanly at `$0.00` actual spend).
- **Decision:** Keep prose formatting and multi-seed re-seeding inside both `generate_character_sheets()` and `_generate_with_fallback_ladder()`.

### `E03` — Eliminating Phenotype Drift on Ethiopian Character Portraits
- **Hypothesis:** Adding explicit East African visual descriptors (`rich warm brown skin`, `very short closely cropped tightly coiled black hair`) prevents FLUX.2 klein-4B from defaulting `"Ethiopian father"` to straight-haired South-Asian/Mediterranean features.
- **Controls (held constant):** `@cf/black-forest-labs/flux-2-klein-4b`, `1024×1024`, same gouache parchment style block, `refs/boy_golden.jpg` (`boy_cand_1_s4212.jpg`) as visual family anchor.
- **Change:** Updated `dad` and `dad_now` `description` and `ref_sheet_prompt` in `storyboard.json` with explicit East African skin tone and tightly coiled hair cues; regenerated 4 candidates each (`seeds 4301..4304`, `4311..4314`).
- **Measured Result (`run_id`: `r20261125T222316Z-8d44f7`):** 8/8 valid portraits (`dad` + `dad_now`). Visual inspection showed immediate cultural authenticity and strong father/older-father/son resemblance across `dad_cand_2_s4303.jpg`, `dad_now_cand_2_s4313.jpg`, and `boy_cand_1_s4212.jpg`.
- **Decision:** Locked `refs/dad_golden.jpg`, `refs/dad_now_golden.jpg`, and `refs/boy_golden.jpg` for reference-conditioned keyframe generation; archived v1 portraits in `outputs/tmp/e01_before_dad/` for comparison.

### `E04` — Fixing FLUX.2 klein-4B Reference-Copy Collapse on Group Shot `s06`
- **Hypothesis:** Passing two neutral-parchment portrait sheets (`refs: ["dad", "boy"]`) into a 6-person living-room prompt overwhelms the 4B image-conditioning cross-attention; removing `refs` while anchoring clothing and props in text restores full-scene composition.
- **Controls (held constant):** `@cf/black-forest-labs/flux-2-klein-4b`, `1024×1024`, `steps=4`, `seed=1106..1109`, same location/style block.
- **Change:** Changed `s06.keyframe.refs` from `["dad", "boy"]` → `[]` and regenerated only `s06` via `make stage STAGE=keyframes ONLY=s06`.
- **Measured Result (`run_id`: `r20261125T223022Z-ae303f` vs `r20261125T223749Z-25ed03`):** With 2 refs, 4/4 candidates copied `boy_golden.jpg`'s parchment portrait (RGB histogram cosine `0.92–0.98`); with `refs: []`, 4/4 candidates rendered the full wood-paneled living room and glowing CRT while 8/9 other shots remained cache hits.
- **Decision:** Keep portrait conditioning strictly for 1–2 person portraits (`s01, s05, s08, s09`) and use scene-anchored text prompts for crowded group shots (`s03, s06`) and hands-only inserts (`s02, s04, s07`).

### `E05` — 4-Candidate Generation + `9:16` Safe-Zone Contact-Sheet Selection
- **Hypothesis:** Generating 4 seeds per shot and auditing contact sheets with an overlaid `9:16` vertical crop rectangle prevents silent framing/anatomy failures that default seed `#0` introduces.
- **Controls (held constant):** Same prompts, style block, and model (`flux-2-klein-4b`) across all 9 shots (`36` images total).
- **Change:** Rendered contact sheets with yellow `9:16` crop guides and human-selected each shot's best candidate (including rev 2's zero-cost swap of `s03 #3 → #2`).
- **Measured Result (`run_id`: `r20261125T223022Z-ae303f`):** Overrode candidate `#0` on **8 of 9 shots** (`s01:#2, s02:#0, s03:#2, s04:#1, s05:#3, s06:#3, s07:#1, s08:#3, s09:#3`). Swapping `s03` from `#3` to `#2` in rev 2 restored all 6 family members behind Dad and eliminated a bearded-Dad mismatch at **0 API calls** because all 4 candidates stayed cached.
- **Decision:** Keep `candidates: 4` and crop-overlay inspection as standard workflow.

### `E06` — Wan 2.2 TI2V-5B VRAM Optimization on Kaggle Tesla T4 (`14.39 GiB → 2.52 GiB`)
- **Hypothesis:** Replacing whole-module `enable_model_cpu_offload()` with layer-wise `enable_sequential_cpu_offload()` plus `frames: 81` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` keeps Wan 2.2 TI2V-5B well inside T4's `14.56 GiB` limit.
- **Controls (held constant):** Kaggle `Tesla T4`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `640×640`, `steps=20`, fp16 NaN/black-frame guard.
- **Change:** Switched offload strategy and lowered frames `121 → 81` in `gpu/wan_worker.py` and `storyboard.json`.
- **Measured Result (`run_id`: `r20261125T232502Z-f61016`, `r20261125T235413Z-03a94b`):** Peak VRAM dropped **82.5%** (`14.28–14.39 GiB` OOM in `F06` → **`2.52 GiB` peak**); `s02`, `s04`, `s05`, and `s08` all completed valid 81-frame (`3.375s @ 24fps`) clips on T4 at `$0.00` actual spend (`~16–18 min/shot`).
- **Decision:** Keep `enable_sequential_cpu_offload()` as default in `gpu/wan_worker.py`.

### `E07` — Wan 2.2 I2V vs. Smooth Ken Burns on the Backlit Graduation Climax (`s08`)
- **Hypothesis:** On a bright, golden-hour backlit two-person portrait (`s08`), smooth FFmpeg Ken Burns over the locked keyframe (`s08 #3`) outperforms Wan 2.2 TI2V-5B by preserving Dad's likeness and preventing lens-flare washout.
- **Controls (held constant):** Same keyframe `s08 #3` (`346320eebdd3945d_c3.jpg`), same `10.1s` climax slot and Amharic narration.
- **Change:** Switched `s08.motion.mode` from `"wan"` (`kg-aebfd5e5`) to `"kenburns"` (`1.00 → 1.09` gentle push-in).
- **Measured Result (`run_id`: `r20261125T235413Z-03a94b` vs `r20261126T054853Z-e5f83b`):** Frame-by-frame inspection of Wan `s08` showed luma (`YAVG`) climbing `98 → 159`, bloom washing out Dad's face, and Dad drifting off-frame—followed by a `4.5s` freeze on the blown-out frame. Ken Burns on `s08 #3` preserved Dad's warm facial likeness and graduation gown crispness across all `10.1s` with `0` freezes and `0` extra GPU minutes.
- **Decision:** Keep Ken Burns on `s08`; retain Wan 2.2 strictly on our 3 dark, tactile hero shots (`s02` glowing modem LED, `s04` keyboard typing, `s05` shimmering CRT light on Dad & boy) where motion stays controlled.

### `E08` — Fixing Cultural Phenotype Continuity in Group Shots (`s03`, `s06`) & Dual-Aspect Crops (`s06`, `s09`)
- **Hypothesis:** Explicitly specifying East African Ethiopian hair (`natural tightly coiled or braided black hair`), `rich warm brown skin`, and `clean-shaven Ethiopian father` in `s03` and `s06` eliminates fair-skinned/straight-hair phenotype drift, while adjusting `s06.v916.focus_x` (`0.78`) and `s09.h169.focus_y` (`0.58`) removes edge face-bisection in `9:16` and restores Dad's glowing smartphone in `16:9`.
- **Controls (held constant):** `flux-2-klein-4b`, `refs: []` (from `E04`), `1024×1024`, `steps=4`, same living-room anchors.
- **Change:** Updated `s06.keyframe.prompt` (`r20261126T054722Z-7c4a20`), then `s03.keyframe.prompt` (`r20261126T070411Z-dc6c8a`) with explicit East African descriptors, and updated `s06.framing.v916.focus_x: 0.78` + `s09.framing.h169.focus_y: 0.58` (`r20261126T070551Z-b437f7`).
- **Measured Result:** 8/8 valid images (`10.4–16.1s` each, `$0.00`). Visual verification strips (`outputs/tmp/v3_check/strip_{v916,h169}.png`) confirmed: `s03 #0` depicts all 6 authentic Ethiopian family members behind Dad's chair; `s06 #3` frames braided sister, clean-shaven Dad, older brother, and boy with zero bisected faces in `9:16`; and `s09 #3` keeps both Dad's eyes/smile and the glowing phone fully visible in `16:9`.
- **Decision:** Keep `s03 #0`, `s06 #3`, `s06.v916.focus_x: 0.78`, and `s09.h169.focus_y: 0.58`.

### `E09` — ACE-Step Seed Selection, Zero-Freeze Wan Continuation, End-Card Audio & Mastering (`-1.5 dBTP`)
- **Hypothesis:** Selecting the ACE-Step seed with the lowest loudness range (`LRA`), syncing shot durations to measured Amharic speech (`85.0s`), replacing static Wan `tpad=clone` tails with pixel-matched `1.00 → 1.07` Ken Burns continuations, trimming trailing score silence, and lowering `true_peak_db` to `-1.5 dBTP` eliminates all rev 1 craft defects simultaneously.
- **Controls (held constant):** Same 9 cached Amharic narration WAVs, same 3 Kaggle Wan clips (`s02, s04, s05`), same 3 Kaggle ACE-Step 1.5 `tizita` candidates (`101, 202, 303`).
- **Change:** Measured all 3 ACE-Step WAVs (`101`: `I=-16.98 LUFS, LRA=4.6 LU, 85.34s active`; `202`: `I=-17.47, LRA=8.5 LU, 85.50s active`; `303`: `I=-16.84, LRA=6.8 LU, 87.19s active`); selected `101` for minimal ducker pumping and zero loop seam across `85.0s`; updated `ffmpeg.py` (`silenceremove`, `cues[].gain_db`, `tv`/`bt709` `yuv420p`, Wan tail push-in) and `contract.py` (lossless balanced subtitle chunking).
- **Measured Result (`run_id`: `r20261126T054853Z-e5f83b` shots, `r20261126T055711Z-2dce8b` & `r20261126T070551Z-b437f7` rev 2 assemblies):** Across both `heritage_9x16.mp4` (`1080×1920`) and `heritage_16x9.mp4` (`1920×1080`):
  - **Runtime:** `84.96s` (`60–90s` compliant, `5.0s` headroom).
  - **Narrative freeze frames (`freezedetect`):** dropped from **`21.9s` (`26%`) → `0.0s`** (only the intentional static 3.0s text end card `82.12–84.58s` registers; note honestly that the ~16s of Wan push-in tails remain lower-motion than pure Ken Burns shots—mean frame diff `~0.55–0.78` vs `1.5–2.5`—because they zoom gently off the final Wan pose).
  - **End-card silence (`silencedetect`):** dropped from **`2.84s` silent → `0.0s`** (warm music plays through end card).
  - **Post-AAC Loudness:** **`-14.24 LUFS` / `-1.28 dBTP` / `LRA 5.1 LU`** (fixing rev 1's `-0.92 dBTP` overshoot).
  - **Color & pixel format:** broadcast **`yuv420p` (`tv` / `bt709`)** (fixing rev 1's `yuvj420p`).
- **Decision:** Lock rev 2 assembly parameters and ACE-Step seed 101 for final delivery and Audience Test #2.

### `E10` — Ceiling Benchmark: Horn of Africa Multilingual TTS → ASR Round-Trip Audit (`am-ET`, `om-ET`, `ti-ET`, `so-SO`)
- **Hypothesis:** Because Gemini TTS advertises 130+ languages and Amharic (`am-ET`) sounded natural in our film, Amharic and sister Ge'ez-script Tigrinya (`ti-ET`) will achieve the lowest round-trip Character Error Rate (CER), whereas Cushitic languages (`om-ET`, `so-SO`) will degrade more sharply.
- **Controls (held constant):** Exact same emotional closing sentence from `s09` (*"Dad, even though I never found you that beautiful building plan, here I built you this film"*), voice `Charon`, TTS model `gemini-3.8-flash-lite-tts`, ASR evaluator `gemini-3.5-flash-lite` (`temperature=0.0`, 16 kHz mono MP3), identical `_cer()` Levenshtein implementation (`pipeline/cli.py`).
- **Change:** Varied only the target language and native-script translation across 4 Horn of Africa languages (`am-ET`, `om-ET`, `ti-ET`, `so-SO`), logging every run to `runs.jsonl` and saving outputs to `outputs/ceiling/tts_<lang>.wav` + `outputs/ceiling/benchmark_results.json`.
- **Measured Result (`run_id`: `r20261126T071409Z-0a1994`, `$0.00` actual):**

| Language | BCP-47 | Script / Family | Audio Dur | ASR Latency | Round-Trip CER | Observed Failure Modes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Somali** | `so-SO` | Latin / Cushitic | `7.80s` | `3.31s` | **`0.0556` (5.6%)** | **Lowest CER (surprisingly beat Amharic!).** Only minor geminate/digraph simplifications (`Aabbe→Abbe`, `dhismaha→dismaha`, `haddana→hadana`). Meaning 100% preserved. |
| **Amharic** | `am-ET` | Ge'ez / Semitic | `5.64s` | `3.80s` | **`0.1500` (15.0%)** | Strong intelligibility; minor homophone/orthographic drift (`አባዬ` "Dad" → `አባይ` "Blue Nile", `ሕ→ህ` equivalent fidel, `ፊልም→ፊትልም`). |
| **Afaan Oromo** | `om-ET` | Latin (Qubee) / Cushitic | `6.52s` | `4.40s` | **`0.2500` (25.0%)** | **Semantic collapse:** long-vowel gemination (`aa`/`ii`) eroded and key words hallucinated—`gamoo bareedaa` ("beautiful building") → `gama obboleeda` ("brother side") and `ijaareera` ("I built") → `jaallara` ("loved"). |
| **Tigrinya** | `ti-ET` | Ge'ez / Semitic | `6.90s` | `3.85s` | **`0.2609` (26.1%)** | **Highest CER despite sharing Ge'ez script with Amharic:** opening/closing survived verbatim, but the middle conditional verb clause (`ህንጻ እኳ እንተዘይረኸብኩልካ`) warped into `ንሕና ምስ ጸራኸብኩልካ`. |

- **Decision & Insight (Hypothesis Refuted!):** Sharing Ge'ez script did **not** transfer Amharic TTS/ASR fidelity to Tigrinya (`26.1%` CER), and **Somali (`5.6%` CER)** outperformed all three Ethiopian languages. Practically, scaling a heritage film pipeline to Afaan Oromo or Tigrinya cannot rely on automated translation + blind TTS; it requires native-speaker audio QA and language-aware CER normalization (folding Amharic orthographic homophones like `ሕ`/`ህ` separately from meaning-breaking errors).

---

## Running Notes on Suggested Practices (for the Report)

Track honest observations as you build so the Report cites real evidence for:
1. **Suggested practices that beat instinct:**
   - Building the **Radio Cut first** (`E01`) caught that our trimmed Amharic lines still ran `86.21s` (`s02`/`s03` at `10.3s` vs `8.0s` planned) before spending a single GPU minute.
   - Locking **character reference sheets before keyframes** (`E03`) caught Ethiopian phenotype drift in 60 seconds instead of after 36 keyframe calls.
   - Running **automated post-render checks (`freezedetect`, `silencedetect`, `ffprobe`, frame strips)** caught `21.9s` of frozen tails, a silent end card, `yuvj420p`, and a word-dropping subtitle bug that unit tests alone did not catch (`E09`, `F08`).
2. **Suggested practices that did NOT beat instinct:**
   - **Using I2V diffusion (Wan 2.2) on the bright golden-hour portrait climax (`s08`, `E07`):** Standard AI-film advice pushes I2V motion onto the emotional climax, but on a backlit two-person portrait at 81 frames on a T4, Wan amplified lens flare until Dad's face washed out (`YAVG 98 → 159`). Simple, controlled **Ken Burns** over our locked `FLUX.2` portrait delivered far stronger emotional impact at 0 GPU cost.
   - **Conditioning crowded 6-person group shots (`s06`) on multiple neutral-parchment portrait reference sheets (`E04`, `F04`):** Rather than improving character consistency, 2 portrait refs caused 4/4 reference-copy collapse (`cosine 0.92–0.98`); explicit text-only scene prompting (`E08`) beat reference conditioning hands-down.
