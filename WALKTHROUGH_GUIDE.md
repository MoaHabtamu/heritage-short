# Walkthrough Video Recording Guide (Target: 4:15 — Strictly ≤ 5:00)

Record screen + microphone (OBS / GNOME Screencast / Loom). Keep terminal font large (16–18 pt) and open two panes side-by-side: editor (`storyboard.json`) on the left, terminal on the right.

> **Important Tip (from SamCounscil R4):** For the live single-shot regeneration demo, edit a **keyframe prompt on a Ken Burns shot** (e.g. `s07`, which is a fast 4-call Cloudflare FLUX.2 klein-4B shot, ~40s, `$0.00`), **NOT a narration line** — Gemini TTS free tier has a strict 10 RPD daily cap that could interrupt your recording.

---

## Timestamped Script

### `[0:00 – 0:30]` Intro & The Story
- Show the finished `heritage_9x16.mp4` preview briefly (5–10s clip or frame).
- Say: *"Hi, I'm Moa. I built **Beautiful Building Plan**, an 85-second Amharic short film for my father and family about the night he brought home a CDMA modem and typed 'beautiful building plan'—sparking my path to a 4.0 in Computer Science. Everything was generated at $0.00 out-of-pocket cost using four AI models orchestrated by one reproducible code pipeline."*

### `[0:30 – 1:45]` Architecture & Contract (`storyboard.json` → `pipeline/` → `runs.jsonl`)
- Show `storyboard.json` briefly (point out `meta`, `characters` with `consent_ref`, `shots[i].rationale`, `framing.{v916,h169}`, `music.cues`).
- Show `ARCHITECTURE.md` DAG and run:
  ```bash
  make validate
  make plan
  ```
- Point out **`Summary: 28 HIT, 0 MISS, 0 FALLBACK`** and explain:
  1. Draft 2020-12 JSON Schema + semantic checks (`60–90s`, measured narration duration, consent refs) run before every stage.
  2. Each stage (`narration`, `keyframes`, `shots`, `music`, `assemble`) hashes its exact inputs into 16-char SHA-256 keys in `outputs/manifest.json`.
  3. Notice `narration:s09` honestly reports `gemini-3.8-flash-lite-tts` (automatic quota fallback) and `shots:s02/s04/s05` preserve cached Kaggle Wan 2.2 clips even offline (`make film OFFLINE=1` reproduces both MP4s byte-for-byte).
  4. Show `tail -n 3 runs.jsonl` and `COSTS.md` (`$0.00` actual / `$0.53` list equiv, `74.85` Kaggle T4 GPU minutes).

### `[1:45 – 2:45]` Hardest Engineering & Craft Decision (`E06` + `E07`)
- Show `EXPERIMENTS.md` (`E06`, `E07`) and `FAILURES.md` (`F06`, `F08`):
  1. **Kaggle T4 OOM (`F06` → `E06`):** Wan 2.2 TI2V-5B crashed at `14.39 / 14.56 GiB` VRAM under `enable_model_cpu_offload()`. Switching to `enable_sequential_cpu_offload()` + `81` frames dropped peak VRAM by **82.5% to `2.52 GiB`**.
  2. **Cutting Wan from the Climax (`E07`):** On our backlit golden-hour graduation climax (`s08`), Wan amplified lens flare until Dad's face washed out (`YAVG 98→159`) and static `tpad` tails froze 26% of the film. Switching `s08` to smooth Ken Burns on our locked FLUX portrait (`s08 #3`) and replacing static Wan tails with pixel-matched Ken Burns push-ins dropped narrative freezes from **`21.9s → 0.0s`** and gave us the strongest shot in the film.

### `[2:45 – 4:15]` Live Single-Shot Regeneration Demo (Required 30-pt Check!)
1. **Before recording**, ensure git is clean (`git status`) and baseline `make plan` shows `28 HIT, 0 MISS`.
2. **On camera**, edit ONE word/phrase in `storyboard.json` on **`s07.keyframe.prompt`** (e.g., append `", warm brass desk lamp reflection on the dark aluminum edge"`).
3. Run:
   ```bash
   make plan GPU_EXECUTOR=kenburns
   ```
   - **Point at the table:** **26 HIT, 2 MISS** (`keyframes:s07` + downstream `shots:s07` Ken Burns — `narration`, `music`, all 8 other keyframes, and all 3 Kaggle Wan clips stay **HIT**!).
4. Run:
   ```bash
   make stage STAGE=keyframes ONLY=s07
   ```
   *(You may pause the screen recording for ~40s while Cloudflare generates the 4 `s07` candidates, then resume!)*
5. Show the new log lines appended to `runs.jsonl`:
   ```bash
   tail -n 4 runs.jsonl | jq '{run_id, call_id, stage, shot_id, model, latency_ms, status}'
   ```
   - Point out that **only `s07`** called the model (`4` candidates, `$0.00` actual) while all 8 other shots were untouched!
6. *(Optional 10s)* Run `make stage STAGE=shots ONLY=s07 GPU_EXECUTOR=kenburns` (takes ~3s) to show `s07` re-animating locally.
7. **After recording**, revert your demo edit (`git checkout -- storyboard.json outputs/manifest.json runs.jsonl` and delete the extra `outputs/keyframes/s07/*` + `outputs/shots/s07_*` demo files) so your repo stays at clean `28/28 HIT`!

### `[4:15 – 4:35]` Wrap-up & Ceiling Highlight (`E10`)
- Mention `E10` (`outputs/ceiling/benchmark_results.json`): *"Beyond the floor, I benchmarked our closing sentence across Amharic, Afaan Oromo, Tigrinya, and Somali—discovering Somali beat Amharic at 5.6% CER while Oromo and Tigrinya hit 25–26% with meaning-breaking drift. Thanks for watching!"*
