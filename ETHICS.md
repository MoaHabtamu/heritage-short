# Ethics, Consent, Licences & AI Disclosure

> **Hard Release Gate:** No asset depicting or voicing a real person may be generated until their explicit, informed consent is recorded below and committed to git.

## 1. Informed Consent Record

| Consent ID | Person (Role / First Name Only) | Status (Living / Deceased -> Next of Kin) | Date & Time (EAT) | Medium (Stored Privately) | Scope Approved |
| --- | --- | --- | --- | --- | --- |
| <a id="consent-01"></a>`consent-01` | Father (Dad) | Living | 2026-11-26 00:17 EAT | Direct family conversation (confirmed verbally; private record) | 1) Public storytelling, 2) Stylized painterly AI depiction (no real photo uploaded), 3) Approved narration words, 4) Synthetic stock voice (**no voice cloning**), 5) Public social platform + school review, 6) Right to withdraw |
| <a id="consent-02"></a>`consent-02` | Narrator (Author / Self) | Living (Self) | 2026-11-26 00:17 EAT | Written self-consent by author | 1) Public storytelling, 2) Stylized painterly AI depiction as child/adult (no real photo uploaded), 3) Own narration script, 4) Synthetic stock voice (**no voice cloning**), 5) Public social platform + school review |
| <a id="consent-03"></a>`consent-03` | Mother, Two Older Sisters, Older Brother (Family/group scenes `s01`, `s03`, `s06`, `s09`) | Living | 2026-11-26 00:17 EAT | Direct family conversation (confirmed verbally; all eager to see final film; private record) | 1) Public storytelling of shared family memory, 2) Stylized group depictions (no real photos or names included), 3) Public social platform + school review, 4) Right to withdraw |

*Final-cut scope & addendum (`2026-11-26 16:34 EAT`):* Initial consent above was recorded and committed (`c78c01d`) prior to any model generation. During in-person User Test #2 (`2026-11-26 16:30–16:34 EAT`, `DESIGN.md`), Mother, Older Sister (`P1`), and Older Brother (`P2`) watched the near-final vertical cut (`a8e458c`) and explicitly confirmed approval of the final stylized depictions (`s01, s03, s06, s09`) and revised narration/subtitle wording (including the `4.0 GPA` climax line and eldest sister's `"Open Facebook for me!"` quote). Father (`consent-01`) and the second Older Sister remain covered under their pre-generation `00:17 EAT` scope and right to withdraw; Father will view the finished gift cut prior to public posting so he can confirm or exercise withdrawal at any time.

*Privacy note:* Raw consent recordings/messages and contact details are kept out of this public repository (`.gitignore` excludes `consent_raw/` and `private/`) and can be shown to graders on request. No private family photographs, addresses, or PII are uploaded to free-tier AI endpoints.

## 2. Model, Software & Asset Licences

| Component | Model / Tool | Licence & Terms | Commercial / Distribution Notes |
| --- | --- | --- | --- |
| Script & Translation | Gemini 3.8 Flash / Flash-Lite (Google AI Studio) | [Google Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms) | Free tier may be used by Google to improve products; no private PII sent. |
| Narration | Gemini 3.8 Flash TTS (`s01`–`s08`) & Gemini 3.8 Flash-Lite TTS (`s09` quota fallback + `E10`) | [Google Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms) | Synthetic stock voice `Charon` only (no voice cloning). |
| Ceiling Benchmark ASR | `gemini-3.5-flash-lite` (Google AI Studio, `E10`) | [Google Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms) | Used strictly for automated `E10` round-trip transcription (`outputs/ceiling/benchmark_results.json`). |
| Keyframes (Primary) | `@cf/black-forest-labs/flux-2-klein-4b` (Cloudflare Workers AI) | **[Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)** + [Cloudflare Workers AI Terms](https://www.cloudflare.com/terms/) | Explicitly chose 4B (Apache 2.0) over 9B (non-commercial). |
| Keyframes (Fallback) | `@cf/black-forest-labs/flux-1-schnell` | **[Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.1-schnell)** | Permissive open weights. |
| Moving Shots | `Wan-AI/Wan2.2-TI2V-5B` | **[Apache 2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)** | Permissive open weights. |
| Original Score | `ACE-Step/ACE-Step-1.5` | **[MIT](https://github.com/ACE-Step/ACE-Step-1.5/blob/main/LICENSE)** | Trained on licensed/royalty-free/synthetic data; outputs usable commercially. |
| Assembly & Processing | FFmpeg 7.1, Pillow | [LGPL/GPL](https://ffmpeg.org/legal.html), [MIT-CMU](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | Deterministic local tooling. |
| Bundled Fonts | Noto Sans, Noto Sans Ethiopic, Noto Serif Ethiopic, DejaVu Sans | SIL OFL 1.1 / Bitstream Vera | Complete upstream copyright & licence notices bundled in [`assets/fonts/LICENSES.txt`](assets/fonts/LICENSES.txt). |

### Output & Distribution Rights
| Repository Artifact | Declared Licence / Reuse Terms |
| --- | --- |
| Pipeline source code (`pipeline/`, `gpu/`, `schema/`, `tests/`, `Makefile`) | **[MIT License](LICENSE)** (Copyright © 2026 Moa Habtamu) |
| Finished films (`outputs/film/heritage_{9x16,16x9}.mp4`) & story script (`storyboard.json`) | Personal family story — public viewing and course evaluation permitted with AI disclosure intact; **all rights reserved** against third-party commercial reuse or redistribution without author + family permission. |
| Cached synthetic keyframes, Wan clips, and ACE-Step score (`outputs/`) | Generated under Apache 2.0 (`FLUX.2 klein-4B`, `Wan 2.2`), MIT (`ACE-Step 1.5`), and Google Gemini API Additional Terms; kept in repo solely for pipeline reproducibility and grading audit. |

## 3. AI Labelling & Provenance Plan
1. **Visible End Card (Committed & Verified):** Both `9:16` and `16:9` MP4s end with a 2.5-second high-contrast end card (`end_card.duration_s: 2.5`) stating `"Made with AI"` and crediting every model family used.
2. **Publication Status & Platform Disclosure Toggle (Pre-Upload Gate):** As of `2026-11-26`, this film is **not yet publicly uploaded** to YouTube, TikTok, Instagram, or WhatsApp Status — the tracked MP4s in this repository are for course grading and private family review first, so no public post URL or platform badge screenshot exists yet. Before any public upload, Father (`consent-01`) will view the finished gift cut, and the platform's native altered/synthetic AI content label will be switched **ON** at upload time.
3. **Visual Style Honesty Note:** No real family photographs were uploaded to any AI model; all depictions are synthetic characters generated from text descriptions and synthetic golden character sheets (note that FLUX.2 klein-4B renders several scenes with cinematic storybook realism alongside more painterly shots, which makes the explicit `"Made with AI"` end card and platform AI toggle especially important).
4. **File Metadata & Watermarks (Committed & Verified):** Exported MP4s carry `-metadata comment=` listing every actual model that produced the final assets (`Gemini 3.8 Flash TTS`, `Gemini 3.8 Flash-Lite TTS`, `FLUX.2 klein-4B`, `Wan 2.2`, `ACE-Step 1.5`), verified automatically in GitHub CI. Gemini TTS outputs may carry SynthID; open-weight models (`FLUX.2 klein-4B`, `Wan 2.2`, `ACE-Step 1.5`) do not embed C2PA/SynthID by default, and local FFmpeg re-encoding does not strip metadata intentionally but may attenuate audio watermarks — documented honestly here.
