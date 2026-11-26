# The Heritage Short — Engineering & Reflection Report

**Film Title:** *Beautiful Building Plan* (`84.96s`, Amharic `am-ET` with English subtitles, `9:16` + `16:9`)  
**Author:** Moa Habtamu  
**Date:** 26 November 2026  
**Repository:** `<PUBLIC_GITHUB_REPO_URL>` *(update after pushing)*  
**Total Out-of-Pocket Cost:** **`$0.00`** *(100% free tier; list-price equivalent `$0.53` across `111` AI/GPU attempts + `74.85` Kaggle T4 inference min — see `COSTS.md`)*

---

## 1. What I Set Out to Make — and For Whom

*Beautiful Building Plan* is an 85-second Amharic tribute to my father, mother, two older sisters, and older brother—designed first for vertical `9:16` phone viewing (and exported in `16:9` widescreen) so my family can laugh at how we first discovered the internet and feel proud of what it sparked.

The memory is real: when I was nine in late-2000s Addis Ababa, four siblings fought every evening over a single beige CRT desktop computer. One night, my father—who works in construction—came home grinning like a kid with a tiny black CDMA USB modem. For the first time, nobody argued; all six of us crowded behind his chair. Hoping for construction design ideas, Dad typed `"beautiful building plan"` with one finger. No blueprint appeared—instead, breathtaking buildings from around the world loaded slowly onto the screen, right before my eldest sister demanded `"Facebook!"` and we laughed past midnight trying to figure out what it was. Today, I build just like Dad—with code—and my 4.0 in Computer Science was to honor his quiet effort. Because I never found him that building plan, I built him this film.

Before generating a single image or audio clip, I recorded informed consent from my father (`consent-01`), myself (`consent-02`), and my mother and siblings (`consent-03`) in `ETHICS.md` (committed in baseline `c78c01d` at `2026-11-26 00:17 EAT`), chose synthetic stock voice `Charon` (no voice cloning), uploaded zero real family photos to free-tier endpoints, and locked every shot's narrative rationale inside a Draft 2020-12 validated `storyboard.json` contract (`schema/storyboard.schema.json`).

---

## 2. Pipeline Architecture & Reproducibility

Every stage (`narration`, `keyframes`, `shots`, `music`, `assemble`) reads one single contract (`storyboard.json`) and writes content-addressed outputs indexed by 16-character SHA-256 cache keys in `outputs/manifest.json` (`ARCHITECTURE.md`):

- **Narration (`pipeline/stages/narration.py`):** Per-line Amharic synthesis on `Gemini 3.8 Flash TTS` (`v1beta` with `Part.speech_metadata.style`), with automatic `quota_fallback` to `gemini-3.8-flash-lite-tts` when Google's 10 RPD free-tier cap triggers (`F02`).
- **Keyframes (`pipeline/stages/keyframes.py`):** Four `1024×1024` candidates per shot via Cloudflare Workers AI (`@cf/black-forest-labs/flux-2-klein-4b`, Apache 2.0), using locked synthetic character reference sheets (`refs/{dad,dad_now,boy}_golden.jpg`) on 1–2 person portraits and scene-anchored text prompts on crowded group/hands shots (`E04`), with prime-seed retry on `code: 3030` false positives (`E02`).
- **Moving Shots (`pipeline/stages/shots.py` + `gpu/wan_worker.py`):** Batches dirty hero shots (`s02`, `s04`, `s05`) onto a free Kaggle Tesla T4 running `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache 2.0, `640×640`, `81f`, `20 steps`) using `enable_sequential_cpu_offload()` (`2.52 GiB` peak VRAM, `E06`), while other shots animate deterministically with FFmpeg Ken Burns. Wan cache keys intentionally exclude slot `duration_s` so pacing edits never invalidate 55 minutes of Kaggle GPU work.
- **Score (`pipeline/stages/music.py` + `gpu/ace_worker.py`):** Generates 3 × 90s Ethiopian *tizita* acoustic candidates (`seeds 101, 202, 303`) on Kaggle T4 via `ACE-Step/ACE-Step-1.5` (MIT, `9.4–15.2s/track`).
- **Assembly (`pipeline/stages/assemble.py` + `pipeline/providers/ffmpeg.py`):** Trims trailing score silence (`silenceremove`), applies cue gains (`music.cues[].gain_db`), ducks music under narration (`sidechaincompress`), runs 2-pass EBU R128 mastering (`-14 LUFS`, `-1.5 dBTP` target → `-1.28 dBTP` post-AAC), extends Wan clips with pixel-matched `1.00→1.07` Ken Burns push-ins instead of static freezes (`E09`), burns lossless balanced English ASS subtitles, appends a 3s `"Made with AI"` end card crediting actual engines used, and exports broadcast `yuv420p` (`tv`/`bt709`) `9:16` and `16:9` MP4s.

Independent clean-clone testing of `make film OFFLINE=1` hit `28/28` cache entries (`0` API calls) and reproduced both MP4s **byte-for-byte** (`24/24` unit tests passing, `make check-secrets` clean).

---

## 3. What I Learned From My Audience

> **[TODO BEFORE EXPORTING PDF — INSERT REAL QUOTES FROM `DESIGN.md`]:**  
> After sharing `radio_cut_9x16.mp4` (User Test #1) and `heritage_9x16.mp4` (User Test #2) with ≥3 family members/peers, replace this callout with their exact verbatim quotes, the specific `rev 2 → rev 3` storyboard change driven by their feedback, and its git commit SHA. Never fabricate quotes.

*Already verified author/audience listening change (`rev 1 → rev 2`):* Listening back to `outputs/film/radio_cut_9x16.mp4` (`86.21s`, `-14.06 LUFS`) confirmed the warm `Charon` Addis Amharic delivery landed emotionally, but revealed that starting both `s08` and `s09` with `"አባዬ፣"` ("Dad,") felt repetitive right at the climax. Removing `"አባዬ፣"` from `s09` regenerated **only** `narration:s09` (`27 HIT, 1 MISS`, `r20261125T225250Z-e4d0a4`, triggering the `flash-lite-tts` fallback cleanly without touching `s01`–`s08`).

---

## 4. The Hardest Problem — and How I Solved It

The hardest problem was actually a **two-stage engineering-to-craft bottleneck** around running open-weight video generation (`Wan 2.2 TI2V-5B`) on a free 15 GiB Kaggle Tesla T4 and making the resulting 3.375-second clips feel seamless inside an 85-second narrated film:

1. **T4 Memory Wall (`F06`, `E06`):** Our initial `640×640 × 121f` smoke run under `enable_model_cpu_offload()` crashed on denoising step 1 at `14.39 / 14.56 GiB` VRAM—missing by just `108 MiB` (`r20261125T231239Z-f8a3cb`, `kg-a7729ced`). Lowering frames `121 → 81`, setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and switching to layer-wise `enable_sequential_cpu_offload()` slashed peak VRAM by **82.5%** to **`2.52 GiB`**, letting `s02`, `s04`, `s05`, and `s08` complete on T4 at `$0.00` (`r20261125T232502Z-f61016`, `r20261125T235413Z-03a94b`).
2. **Post-Render Craft Failures (`F08`, `E07`, `E09`):** Even after every model succeeded and every unit test passed, inspecting the rendered MP4s with `ffmpeg freezedetect`, `silencedetect`, and extracted frame strips exposed four severe flaws:
   - **21.9s (26%) of frozen frames** caused by static `tpad=clone` tails after 1.65× slowdown on Wan shots plus narration-stretched Ken Burns slots.
   - **Climax washout on `s08` (`kg-aebfd5e5`):** Wan 2.2 over-amplified golden-hour backlight (`YAVG 98 → 159`), washing out Dad's face and pushing him out of frame.
   - **Silent 3.0s end card:** ACE-Step WAVs ended with `4.5–4.7s` of trailing silence.
   - **Audio & color compliance:** Post-AAC true peak hit `-0.92 dBTP` (above `-1.0`), and exports carried `yuvj420p` full-range flags.

**Resolution:** I synced all 9 `storyboard.json` shot durations to exact measured narration slots (`85.0s` total, fitting inside ACE-Step seed `101`'s `85.34s` active audio with zero loop seam), replaced static Wan `tpad` tails with pixel-matched `1.00→1.07` Ken Burns continuations, switched `s08` to smooth Ken Burns on locked keyframe `s08 #3`, trimmed trailing score silence with `areverse,silenceremove,areverse`, lowered `true_peak_db` to `-1.5 dBTP`, and forced broadcast `tv`/`bt709` `yuv420p`. Re-verification measured **`0.0s` narrative freezes**, **`0.0s` silence**, and **`-14.24 LUFS / -1.28 dBTP`** across both exports (`r20261126T070551Z-b437f7`).

---

## 5. Suggested Practices Tested Honestly

### What Beat My Instinct: Radio Cut First (`E01`) & Character Reference Sheets Before Keyframes (`E03`)
My instinct was to generate keyframes and video clips first because visuals feel like "real progress." Following the suggested **Radio Cut first** (`E01`) proved immediately decisive: even after tightening the Amharic script by ~20%, measured Gemini TTS narration ran `86.21s` with `s02` (`10.28s`) and `s03` (`10.37s`) overshooting their `8.0s` estimates. Discovering that before touching Kaggle GPUs prevented blowing the 90-second ceiling. Similarly, locking **character reference sheets first** (`E03`, `r20261125T222316Z-8d44f7`) caught FLUX.2 klein-4B's straight-haired/non-Ethiopian phenotype drift on `"Ethiopian father"` in 60 seconds instead of after 36 keyframe calls.

### What Did *Not* Beat My Instinct: I2V Diffusion on a Backlit Portrait Climax (`E07`) & Multi-Ref Conditioning on Group Shots (`E04`)
1. **Wan 2.2 on the emotional climax (`s08`, `E07`):** Conventional AI-filmmaking advice puts the heaviest I2V video model on the film's climax. On a bright, backlit two-person golden-hour portrait at 81 frames on a T4, Wan 2.2 degraded Dad's likeness under lens flare (`YAVG 98 → 159`, `kg-aebfd5e5`). Replacing it with controlled **FFmpeg Ken Burns** over our locked `FLUX.2` portrait (`s08 #3`) produced the strongest, sharpest emotional shot in the film at 0 GPU cost.
2. **Portrait reference conditioning on a 6-person group shot (`s06`, `E04`, `F04`):** Passing `refs: ["dad", "boy"]` (two neutral-parchment portrait sheets) into a 6-person living-room prompt caused 4/4 candidates to collapse into near-verbatim copies of `boy_golden.jpg` (RGB cosine similarity `0.92–0.98`). Dropping portrait refs (`refs: []`) and writing explicit East African visual descriptors (`E08`, `r20261126T054722Z-7c4a20`, `r20261126T070411Z-dc6c8a`) beat reference conditioning decisively.

---

## 6. Curiosity Beyond the Floor (Ceiling Work: `E10`)

The brief noted that multilingual support for **Afaan Oromo, Tigrinya, and Somali** was unconfirmed and challenged us to measure where models actually break. I built a reproducible `ceiling-tts` round-trip benchmark (`pipeline/cli.py`) that synthesizes our film's emotional closing sentence (*"Dad, even though I never found you that beautiful building plan, here I built you this film"*) across **four Horn of Africa languages** (`am-ET`, `om-ET`, `ti-ET`, `so-SO`) using `gemini-3.8-flash-lite-tts` (`Charon`), transcribes each WAV back with `gemini-3.5-flash-lite` (`temperature=0.0`), and computes Levenshtein Character Error Rate (CER) (`run_id: r20261126T071409Z-0a1994`, artifacts in `outputs/ceiling/`):

| Language | BCP-47 | Script / Family | Audio Dur | ASR Latency | Round-Trip CER | Observed Failure Modes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Somali** | `so-SO` | Latin / Cushitic | `7.80s` | `3.31s` | **`5.6%` (`0.0556`)** | Minor gemination/digraph drops (`Aabbe→Abbe`, `dhismaha→dismaha`); meaning 100% preserved. |
| **Amharic** | `am-ET` | Ge'ez / Semitic | `5.64s` | `3.80s` | **`15.0%` (`0.1500`)** | Intelligible; minor homophone/orthographic drift (`አባዬ` "Dad" → `አባይ` "Blue Nile", `ሕ→ህ`). |
| **Afaan Oromo** | `om-ET` | Latin (Qubee) / Cushitic | `6.52s` | `4.40s` | **`25.0%` (`0.2500`)** | **Meaning-breaking drift:** long-vowel gemination eroded; `gamoo bareedaa` ("beautiful building") → `gama obboleeda` ("brother side"), `ijaareera` ("built") → `jaallara` ("loved"). |
| **Tigrinya** | `ti-ET` | Ge'ez / Semitic | `6.90s` | `3.85s` | **`26.1%` (`0.2609`)** | Opening/closing survived verbatim, but the middle conditional clause (`ህንጻ እኳ እንተዘይረኸብኩልካ`) broke into `ንሕና ምስ ጸራኸብኩልካ`. |

**What this taught me:** My hypothesis—that sharing the Ge'ez script with Amharic would make Tigrinya outperform Cushitic languages—was **refuted**. Somali (`5.6%` CER) decisively outperformed Amharic (`15.0%`), Afaan Oromo (`25.0%`), and Tigrinya (`26.1%`). Practically, an automated multi-language heritage film pipeline cannot treat East African languages interchangeably: Afaan Oromo's phonemic vowel length (`aa`/`ii`) and Tigrinya's complex verb morphology require mandatory native-speaker listening gates before release.

---

## 7. What I Would Build Next

1. **Identity-Locked Character LoRA + Style Unifier:** Fine-tuning a lightweight 20-step FLUX LoRA on our synthetic character sheets would eliminate subtle painterly-vs-photoreal drift across shots (`s05`/`s09` vs `s01`/`s08`) while keeping zero real family photos in the cloud.
2. **Last-Frame + Multi-Clip Wan Bridging:** Using Wan 2.2's first/last-frame control (or generating 2 chained 81-frame clips per hero shot on a higher-VRAM GPU) would replace the gentle Ken Burns continuation tails (`~16s`) with full temporal motion across the entire 10-second narration slots.
3. **Family-Friendly Story Web App:** Wrapping `pipeline/` behind a simple Gradio or Next.js wizard where a non-technical relative records a 60-second voice note in Amharic or Somali, reviews a generated storyboard and consent checklist, and receives a phone-ready `9:16` heritage film automatically.
