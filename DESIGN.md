# Design Thinking & Audience Tests

> **Initially committed before first media generation (`c78c01d`)** so git timestamps prove audience & intent preceded model calls; dated post-generation family viewing notes (Sections 3–4) were appended after testing.

## 1. Story, Audience & Intent
- **Title:** *Beautiful Building Plan*
- **Logline:** A construction-worker father brings home a tiny CDMA modem hoping to find building design ideas—sparking the family night that carried his nine-year-old son to a 4.0 GPA in Computer Science.
- **Target Audience (Persona):** My father, mother, two older sisters, and older brother (plus Ethiopian peers/friends) watching on mobile phones in vertical `9:16` format.
- **Intended Feeling / Takeaway:** Nostalgic laughter at how our family discovered the internet together, followed by deep warmth and pride—so my dad feels honored for every quiet effort he made for us.
- **How Might We:** *How might we turn one funny, ordinary childhood memory of our first internet search into an 88.9-second tribute that honors my father's craft and makes our whole family want to watch it twice?*

## 2. Storyboard Rationale Summary
Every shot in `storyboard.json` carries an explicit `rationale` (enforced by `schema/storyboard.schema.json`), moving from nightly sibling conflict (`s01`) → Dad's excitement (`s02`) → family truce of six (`s03`) → Dad's construction search (`s04`) → slow-loading wonder (`s05`) → sister's Facebook laugh (`s06`) → builder-raising-a-builder match cut (`s07`) → 4.0 Computer Science gratitude (`s08`) → this film as a gift (`s09`).

---

## 3. User Test #1 — Radio Cut (Audio Prototype)
- **Date / Time (EAT):** 2026-11-26 16:25 EAT *(honest chronology note: the author listened to `radio_cut_9x16.mp4` on 2026-11-26 01:05 EAT prior to visual refinement—which drove the `rev 1 -> rev 2` `s09` edit—while the formal ≥3-person family test of the archived `radio_cut_9x16.mp4` took place in person on 2026-11-26 afternoon before showing the full video, driving our `rev 3 -> rev 4` `s01` narration fix below)*
- **Cut Version & Commit SHA:** Archived `outputs/film/radio_cut_9x16.mp4` (`86.21s`, generated from `storyboard.json` rev 1)
- **Format Tested:** `outputs/film/radio_cut_9x16.mp4` (Amharic narration + placeholder pad on black + English subtitles)

### Participants (≥3 from target audience)
| ID | Role / Relation | Medium | Verbatim Key Quotes |
| --- | --- | --- | --- |
| P1 | Older Sister | In person | `"the pacing is nice, the Amharic word አንሻማ sounds a bit odd"` |
| P2 | Older Brother | In person | `"sounds very human, wow"` |
| P3 | Mother (Mom) | In person | `"sounds almost perfect, i even like the intonation"` |

### Insights & Concrete Storyboard Changes (`rev 3 -> rev 4`, plus earlier author `rev 1 -> rev 2`)
1. **Insight (P1 — Native Amharic pronunciation catch):** Gemini TTS mis-stressed the geminated verb `እንሻማ` ("scramble/fight for a turn") in `s01` so it sounded like an odd word (`"አንሻማ"`), whereas P2 and P3 confirmed overall pacing and Addis Amharic intonation felt remarkably human. → **Change (`rev 4`, commit `421d8a3`):** Replaced `"ላይ ተራ እንሻማ ነበር"` with natural everyday `"ተራ እንከራከር ነበር"` in `s01.narration.text` and regenerated **only** `narration:s01` (verified via `make plan` = `27 HIT, 1 MISS` before regeneration, logged in `runs.jsonl` as `run_id: r20261126T133730Z-47535f`, `call_id: c-d7c9f424`, `4.22s`, `$0.00`; subsequent `make plan` returns `28 HIT, 0 MISS`).
2. **Insight (Earlier author listen, `rev 1 -> rev 2`):** Repeating `"አባዬ፣"` at the start of both `s08` and `s09` felt repetitive right at the climax. → **Change (`rev 2`, commit `0b5666a`):** Removed opening `"አባዬ፣"` from `s09` (`narration:s09` only, `r20261125T225250Z-e4d0a4`).

---

## 4. User Test #2 — Near-Final Cut
- **Date / Time (EAT):** 2026-11-26 16:30 EAT
- **Cut Version & Commit SHA:** `storyboard.json` rev 3 (commit `a8e458c`, `outputs/film/heritage_9x16.mp4`)
- **Format Tested:** `outputs/film/heritage_9x16.mp4` (`9:16` vertical on phone, immediately after Test #1)

### Participants (≥3 from target audience)
| ID | Role / Relation | Medium | Verbatim Viewer Reactions & Observations |
| --- | --- | --- | --- |
| P1 | Older Sister | In person | `"it doesnt fully look like us but it looks so warm and beautiful"` |
| P2 | Older Brother | In person | `"the around the computer vibes remind me of the dad"` |
| P3 | Mother (Mom) | In person | `"the graduation scene is so beautiful"` |

### Insights & Concrete Decisions (`rev 3 -> rev 4`)
1. **Insight (P1 — Privacy-vs-likeness trade-off validated):** P1 noticed the synthetic characters do not look identically like real family photos, yet still felt the film looked `"so warm and beautiful"`. This directly validates our ethical choice in `ETHICS.md` **not** to upload real family photos to free-tier AI endpoints, and points straight to our top "build next" item (a local/private character LoRA if higher photographic likeness is ever desired).
2. **Insight (P2 & P3 — Emotional beats landed):** P2 immediately recognized the living-room computer scenes as capturing Dad's presence (`s03`–`s06`), and P3 singled out the graduation climax (`s08`)—confirming that our `E07` decision to cut Wan 2.2 lens flare on `s08` and keep smooth Ken Burns over the locked FLUX portrait paid off emotionally.
3. **Final-Cut Consent Confirmation:** All three participating family members explicitly confirmed approval of the final depictions and revised dialogue (`4.0 GPA` climax and eldest sister's `"Open Facebook for me!"` quote), logged in `ETHICS.md` (`2026-11-26 16:34 EAT`). → **Action:** Kept visual framing/edits intact, bundled P1's `s01` Amharic pronunciation fix into `rev 4`, and rebuilt both `9:16` and `16:9` MP4s offline (`0` extra visual/GPU API calls).
