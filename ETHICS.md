# Ethics, Consent, Licences & AI Disclosure

> **Hard Release Gate:** No asset depicting or voicing a real person may be generated until their explicit, informed consent is recorded below and committed to git.

## 1. Informed Consent Record

| Consent ID | Person (Role / First Name Only) | Status (Living / Deceased -> Next of Kin) | Date & Time (EAT) | Medium (Stored Privately) | Scope Approved |
| --- | --- | --- | --- | --- | --- |
| `consent-01` | Father (Dad) | Living | 2026-11-26 00:17 EAT | Direct family conversation (confirmed verbally; private record) | 1) Public storytelling, 2) Stylized painterly AI depiction (no real photo uploaded), 3) Approved narration words, 4) Synthetic stock voice (**no voice cloning**), 5) Public social platform + school review, 6) Right to withdraw |
| `consent-02` | Narrator (Author / Self) | Living (Self) | 2026-11-26 00:17 EAT | Written self-consent by author | 1) Public storytelling, 2) Stylized painterly AI depiction as child/adult (no real photo uploaded), 3) Own narration script, 4) Synthetic stock voice (**no voice cloning**), 5) Public social platform + school review |
| `consent-03` | Mother, Two Older Sisters, Older Brother (Family/group scenes `s01`, `s03`, `s06`, `s09`) | Living | 2026-11-26 00:17 EAT | Direct family conversation (confirmed verbally; all eager to see final film; private record) | 1) Public storytelling of shared family memory, 2) Stylized group depictions (no real photos or names included), 3) Public social platform + school review, 4) Right to withdraw |

*Final-cut scope & addendum (`2026-11-26 16:34 EAT`):* Initial consent above was recorded and committed (`c78c01d`) prior to any model generation. During in-person User Test #2 (`2026-11-26 16:30–16:34 EAT`, `DESIGN.md`), Mother, Older Sister, and Older Brother watched the near-final vertical cut (`a8e458c`) and explicitly confirmed approval of the final stylized depictions (`s01, s03, s06, s09`) and revised narration/subtitle wording (including the `4.0 GPA` climax line and eldest sister's `"Open Facebook for me!"` quote).

*Privacy note:* Raw consent recordings/messages and contact details are kept out of this public repository (`.gitignore` excludes `consent_raw/` and `private/`) and can be shown to graders on request. No private family photographs, addresses, or PII are uploaded to free-tier AI endpoints.

## 2. Model, Software & Asset Licences

| Component | Model / Tool | Licence | Commercial / Distribution Notes |
| --- | --- | --- | --- |
| Script & Translation | Gemini 3.8 Flash / Flash-Lite (Google AI Studio) | Google Gemini API Additional Terms | Free tier may be used by Google to improve products; no private PII sent. |
| Narration | Gemini 3.8 Flash TTS (`s01`–`s08`) & Gemini 3.8 Flash-Lite TTS (`s09` quota fallback) | Google Gemini API Additional Terms | Synthetic stock voice `Charon` only (no voice cloning). |
| Keyframes (Primary) | `@cf/black-forest-labs/flux-2-klein-4b` (Cloudflare Workers AI) | **Apache 2.0** | Explicitly chose 4B (Apache 2.0) over 9B (non-commercial). |
| Keyframes (Fallback) | `@cf/black-forest-labs/flux-1-schnell` | **Apache 2.0** | Permissive open weights. |
| Moving Shots | `Wan-AI/Wan2.2-TI2V-5B` | **Apache 2.0** | Permissive open weights. |
| Original Score | `ACE-Step/ACE-Step-1.5` | **MIT** | Trained on licensed/royalty-free/synthetic data; outputs usable commercially. |
| Assembly & Processing | FFmpeg 7.1, Pillow | LGPL/GPL, MIT-CMU | Deterministic local tooling. |
| Bundled Fonts | Noto Sans, Noto Sans Ethiopic, DejaVu Sans | SIL OFL 1.1 / Bitstream Vera | Licence notice bundled in `assets/fonts/LICENSES.txt`. |

## 3. AI Labelling & Provenance Plan
1. **Visible End Card:** Both `9:16` and `16:9` MP4s end with a 2.5-second high-contrast end card (`end_card.duration_s: 2.5`) stating `"Made with AI"` and crediting every model family used.
2. **Platform Disclosure Toggle (Release Checklist):** When publishing the public post, switch the platform's native altered/synthetic AI content label **ON** and attach a screenshot of the published post + disclosure badge as submission evidence.
3. **Visual Style Honesty Note:** No real family photographs were uploaded to any AI model; all depictions are synthetic characters generated from text descriptions and synthetic golden character sheets (note that FLUX.2 klein-4B renders several scenes with cinematic storybook realism alongside more painterly shots, which makes the explicit `"Made with AI"` end card and platform AI toggle especially important).
4. **File Metadata & Watermarks:** Exported MP4s carry `-metadata comment=` listing every actual model that produced the final assets (`Gemini 3.8 Flash TTS`, `Gemini 3.8 Flash-Lite TTS`, `FLUX.2 klein-4B`, `Wan 2.2`, `ACE-Step 1.5`). Gemini TTS outputs may carry SynthID; open-weight models (`FLUX.2 klein-4B`, `Wan 2.2`, `ACE-Step 1.5`) do not embed C2PA/SynthID by default, and local FFmpeg re-encoding does not strip metadata intentionally but may attenuate audio watermarks — documented honestly here.
