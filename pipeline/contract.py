"""Storyboard contract loading, JSON Schema validation, semantic checks, and prompt resolution."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = ROOT_DIR / "schema" / "storyboard.schema.json"


class ContractError(ValueError):
    """Raised when storyboard.json violates schema or semantic rules."""


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ContractError(f"File not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"Invalid JSON in {path}: {exc}") from exc


def _balance_two_lines(text: str, max_chars: int) -> str | None:
    """Wrap text into 1 or 2 balanced lines <= max_chars without dropping words, or None if it won't fit."""
    if len(text) <= max_chars:
        return text
    words = text.split()
    if len(words) < 2:
        return text
    best: tuple[int, str, str] | None = None
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) <= max_chars and len(l2) <= max_chars:
            # Penalize single-word orphans heavily; prefer clause punctuation on line 1; minimize imbalance
            orphan_penalty = 60 if (len(words[i:]) == 1 or len(words[:i]) == 1) else 0
            punct_bonus = -10 if l1[-1] in ",;—.!?" else 0
            score = orphan_penalty + punct_bonus + abs(len(l1) - len(l2))
            if best is None or score < best[0]:
                best = (score, l1, l2)
    return f"{best[1]}\n{best[2]}" if best is not None else None


def _split_into_balanced_chunks(text: str, max_chars: int, max_lines: int) -> list[str]:
    """Recursively split an overlong group into balanced, lossless chunks without tiny orphans."""
    if max_lines == 2:
        fitted = _balance_two_lines(text, max_chars)
        if fitted is not None:
            return [fitted]
    else:
        lines = textwrap.wrap(text, width=max_chars, break_long_words=False, break_on_hyphens=False)
        if len(lines) <= max_lines:
            return ["\n".join(lines)]

    words = text.split()
    if len(words) <= 2:
        return [text]

    # Try every word boundary split; prefer splits where both halves fit in 2 lines,
    # avoiding tiny (<3 words) orphans and preferring natural punctuation boundaries.
    best_split: tuple[int, str, str] | None = None
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        l_fit = _balance_two_lines(left, max_chars) if max_lines == 2 else None
        r_fit = _balance_two_lines(right, max_chars) if max_lines == 2 else None
        both_fit = (l_fit is not None and r_fit is not None) if max_lines == 2 else False
        orphan_pen = 200 if (i < 3 or (len(words) - i) < 3) else 0
        fit_pen = 0 if both_fit else 500
        punct_bonus = -25 if left[-1] in ".!?—;," else 0
        score = fit_pen + orphan_pen + punct_bonus + abs(len(left) - len(right))
        if best_split is None or score < best_split[0]:
            best_split = (score, left, right)

    assert best_split is not None
    _, left_s, right_s = best_split
    return _split_into_balanced_chunks(left_s, max_chars, max_lines) + _split_into_balanced_chunks(
        right_s, max_chars, max_lines
    )


def wrap_subtitle_lines(text: str, max_chars: int = 40, max_lines: int = 2) -> list[str]:
    """Split subtitle text into lossless, punctuation-aware, balanced chunks (<= max_lines, <= max_chars/line)."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    if max_lines == 2:
        fitted = _balance_two_lines(cleaned, max_chars)
        if fitted is not None:
            return [fitted]

    # Split at strong sentence boundaries (including closing quotes like '!" '), grouping when they fit
    clauses = [
        c.strip()
        for c in re.split(r'(?<=[.!?—;])\s+|(?<=[.!?—;]["”\'\u2019])\s+', cleaned)
        if c.strip()
    ]
    grouped: list[str] = []
    cur = ""
    for cl in clauses:
        cand = f"{cur} {cl}".strip() if cur else cl
        if max_lines == 2 and _balance_two_lines(cand, max_chars) is not None:
            cur = cand
        elif max_lines != 2 and len(cand) <= max_chars * max_lines:
            cur = cand
        else:
            if cur:
                grouped.append(cur)
            cur = cl
    if cur:
        grouped.append(cur)

    chunks: list[str] = []
    for grp in grouped:
        chunks.extend(_split_into_balanced_chunks(grp, max_chars, max_lines))
    return chunks


def validate_storyboard(
    storyboard_path: Path,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    check_files: bool = False,
    measured_narration_durations: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Validate storyboard.json against Draft 2020-12 schema and semantic invariants."""
    sb = load_json(storyboard_path)
    schema = load_json(schema_path)

    validator = Draft202012Validator(schema)
    schema_errors = sorted(validator.iter_errors(sb), key=lambda e: list(e.path))
    if schema_errors:
        formatted = []
        for err in schema_errors[:15]:
            loc = ".".join(str(p) for p in err.path) or "<root>"
            formatted.append(f"  - {loc}: {err.message}")
        raise ContractError("JSON Schema validation failed:\n" + "\n".join(formatted))

    errors: list[str] = []
    base_dir = storyboard_path.resolve().parent

    # Unique IDs & strict consent_ref file + anchor verification
    ethics_path = base_dir / "ETHICS.md"
    file_cache: dict[Path, str] = {}
    if ethics_path.exists():
        file_cache[ethics_path.resolve()] = ethics_path.read_text(encoding="utf-8")
    char_map: dict[str, dict[str, Any]] = {}
    for ch in sb["characters"]:
        cid = ch["id"]
        if cid in char_map:
            errors.append(f"Duplicate character id: {cid}")
        char_map[cid] = ch
        cref = str(ch.get("consent_ref", "")).strip()
        if "#" not in cref:
            errors.append(f"Character '{cid}' consent_ref '{cref}' must use '<file>#<anchor>' format (e.g. ETHICS.md#consent-01)")
        else:
            ref_file, anchor = cref.split("#", 1)
            ref_file = ref_file.strip()
            anchor = anchor.strip()
            if not ref_file or not anchor:
                errors.append(f"Character '{cid}' consent_ref '{cref}' must include non-empty file and anchor")
            else:
                ref_path = (base_dir / ref_file).resolve()
                if not ref_path.is_relative_to(base_dir):
                    errors.append(f"Character '{cid}' consent_ref '{cref}' escapes repository root")
                elif ref_file != "ETHICS.md" or ethics_path.exists() or check_files:
                    if not ref_path.exists():
                        errors.append(f"Character '{cid}' consent_ref '{cref}' points to missing file '{ref_file}'")
                    else:
                        ref_text = file_cache.setdefault(ref_path, ref_path.read_text(encoding="utf-8"))
                        if f'id="{anchor}"' not in ref_text and f"`{anchor}`" not in ref_text:
                            errors.append(
                                f"Character '{cid}' consent_ref '{cref}' anchor '{anchor}' not found in {ref_file}"
                            )
        if check_files and ch.get("golden_ref"):
            ref_path = base_dir / ch["golden_ref"]
            if not ref_path.exists():
                errors.append(f"Missing golden_ref file for character '{cid}': {ch['golden_ref']}")

    loc_map: dict[str, dict[str, Any]] = {}
    for loc in sb["locations"]:
        lid = loc["id"]
        if lid in loc_map:
            errors.append(f"Duplicate location id: {lid}")
        loc_map[lid] = loc
        if check_files and loc.get("ref"):
            ref_path = base_dir / loc["ref"]
            if not ref_path.exists():
                errors.append(f"Missing ref file for location '{lid}': {loc['ref']}")

    # Export aspect IDs must cover both v916 and h169 without duplicates, with even valid dimensions
    export_ids_list = [e["id"] for e in sb["exports"]]
    if len(export_ids_list) != len(set(export_ids_list)):
        errors.append(f"Duplicate export id in exports: {export_ids_list}")
    export_ids = set(export_ids_list)
    if export_ids != {"v916", "h169"}:
        errors.append(f"exports must contain both 'v916' and 'h169', got {sorted(export_ids)}")
    for exp in sb["exports"]:
        w, h = int(exp["size"][0]), int(exp["size"][1])
        if w % 2 != 0 or h % 2 != 0:
            errors.append(f"Export '{exp['id']}' size [{w}, {h}] must have even dimensions for yuv420p")
        if exp["id"] == "v916" and h <= w:
            errors.append(f"Export 'v916' size [{w}, {h}] must be vertical (height > width)")
        if exp["id"] == "h169" and w <= h:
            errors.append(f"Export 'h169' size [{w}, {h}] must be horizontal (width > height)")

    # Music selected seed must be in candidate_seeds
    music = sb["music"]
    if music["selected_seed"] not in music["candidate_seeds"]:
        errors.append(
            f"music.selected_seed ({music['selected_seed']}) must be in music.candidate_seeds"
        )

    # Shot checks
    seen_shots: set[str] = set()
    total_shots_s = 0.0
    max_candidates = sb["defaults"]["keyframe"]["candidates"]
    sub_max_chars = sb["subtitles"]["max_chars"]

    for shot in sb["shots"]:
        sid = shot["id"]
        if sid in seen_shots:
            errors.append(f"Duplicate shot id: {sid}")
        seen_shots.add(sid)

        total_shots_s += float(shot["duration_s"])

        for cid in shot["characters"]:
            if cid not in char_map:
                errors.append(f"Shot {sid}: unknown character ref '{cid}'")

        loc_id = shot.get("location")
        if loc_id is not None and loc_id not in loc_map:
            errors.append(f"Shot {sid}: unknown location ref '{loc_id}'")

        kf = shot["keyframe"]
        if kf["selected"] >= max_candidates:
            errors.append(
                f"Shot {sid}: keyframe.selected ({kf['selected']}) >= defaults.keyframe.candidates ({max_candidates})"
            )

        for ref_id in kf.get("refs", []):
            if ref_id not in char_map and ref_id not in loc_map:
                errors.append(f"Shot {sid}: unknown keyframe.refs entry '{ref_id}'")
            elif check_files and ref_id in char_map and not char_map[ref_id].get("golden_ref"):
                errors.append(f"Shot {sid}: keyframe.refs references '{ref_id}' which has no golden_ref assigned")

        motion = shot["motion"]
        if motion["mode"] == "wan" and not motion.get("prompt", "").strip():
            errors.append(f"Shot {sid}: motion.mode='wan' requires a non-empty motion.prompt")

        narr = shot["narration"]
        text = narr["text"].strip()
        sub = narr["subtitle_en"].strip()
        if text and not sub:
            errors.append(f"Shot {sid}: narration.text is present but subtitle_en is empty")

        if sub:
            for chunk in wrap_subtitle_lines(sub, max_chars=sub_max_chars, max_lines=sb["subtitles"]["max_lines"]):
                for line in chunk.split("\n"):
                    if len(line) > sub_max_chars + 12:
                        errors.append(
                            f"Shot {sid}: unwrappable subtitle token exceeds max_chars ({len(line)} > {sub_max_chars})"
                        )

        # Narration timing fit check
        lead_in = float(narr.get("lead_in_s", sb["defaults"]["narration"].get("pre_pad_s", 0.35)))
        post_pad = float(sb["defaults"]["narration"].get("post_pad_s", 0.45))
        available = float(shot["duration_s"]) - lead_in
        if measured_narration_durations and sid in measured_narration_durations:
            dur = measured_narration_durations[sid]
            if dur > available + 0.15:
                errors.append(
                    f"Shot {sid}: measured narration ({dur:.2f}s) exceeds slot ({available:.2f}s)"
                )
        elif text:
            eff_avail = max(available - post_pad * 0.5, 0.5)
            words = len(text.split())
            geez_chars = sum(1 for ch in text if "\u1200" <= ch <= "\u137F")
            if words > 0 and (words / eff_avail) > 4.5:
                errors.append(
                    f"Shot {sid}: narration text ({words} words) likely too long for {shot['duration_s']}s shot"
                )
            elif geez_chars > 0 and (geez_chars / eff_avail) > 10.5:
                errors.append(
                    f"Shot {sid}: Amharic narration ({geez_chars} fidel chars) likely too dense for {shot['duration_s']}s shot"
                )

    total_runtime_s = total_shots_s + float(sb["end_card"]["duration_s"])
    if not (60.0 <= total_runtime_s <= 90.0):
        errors.append(
            f"Total film duration (shots {total_shots_s:.1f}s + end_card {sb['end_card']['duration_s']}s "
            f"= {total_runtime_s:.1f}s) must be between 60s and 90s"
        )
    if measured_narration_durations:
        pre_def = float(sb["defaults"]["narration"].get("pre_pad_s", 0.35))
        post_def = float(sb["defaults"]["narration"].get("post_pad_s", 0.45))
        actual_shots_s = 0.0
        for shot in sb["shots"]:
            sid = shot["id"]
            lead_in = float(shot["narration"].get("lead_in_s", pre_def))
            m_dur = measured_narration_durations.get(sid, 0.0)
            actual_shots_s += max(float(shot["duration_s"]), (lead_in + m_dur + post_def) if m_dur > 0 else 0.0)
        actual_total_s = actual_shots_s + float(sb["end_card"]["duration_s"])
        if not (60.0 <= actual_total_s <= 90.0):
            errors.append(
                f"Measured assembled duration ({actual_total_s:.1f}s incl. end card) must be between 60s and 90s"
            )

    for cue in music.get("cues", []):
        if cue["end_s"] <= cue["start_s"]:
            errors.append(f"Music cue '{cue['id']}': end_s ({cue['end_s']}) <= start_s ({cue['start_s']})")
        if cue["end_s"] > total_runtime_s + 5.0:
            errors.append(
                f"Music cue '{cue['id']}': end_s ({cue['end_s']}) exceeds total runtime ({total_runtime_s:.1f}s)"
            )

    if errors:
        raise ContractError("Semantic validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    return sb


def resolve_keyframe_prompt(sb: dict[str, Any], shot: dict[str, Any]) -> str:
    """Assemble deterministic full image prompt with style block, character descriptions, and location."""
    char_map = {c["id"]: c for c in sb["characters"]}
    loc_map = {l["id"]: l for l in sb["locations"]}

    kf_prompt = shot["keyframe"]["prompt"].strip()
    parts: list[str] = [kf_prompt]

    # Do not inject full facial/costume character descriptions into explicit hands-only inserts
    is_hands_only = shot["keyframe"].get("refs") == [] and "hands only" in kf_prompt.lower()
    if not is_hands_only:
        for cid in shot["characters"]:
            desc = char_map[cid]["description"].strip()
            parts.append(f"Character ({char_map[cid]['name']}): {desc}")

    loc_id = shot.get("location")
    if loc_id and loc_id in loc_map:
        parts.append(f"Setting: {loc_map[loc_id]['description'].strip()}")

    parts.append(f"Style: {sb['style']['block'].strip()}")
    # Scoped continuity anchors: shot override -> location override -> global style anchors
    if "continuity_anchors" in shot:
        anchors_list = shot.get("continuity_anchors") or []
    elif loc_id and loc_id in loc_map and "continuity_anchors" in loc_map[loc_id]:
        anchors_list = loc_map[loc_id].get("continuity_anchors") or []
    else:
        anchors_list = sb["style"].get("continuity_anchors") or []

    if anchors_list:
        anchors = "; ".join(anchors_list)
        parts.append(f"Continuity anchors: {anchors}")

    return ". ".join(parts)


def apply_pronounce(text: str, pronounce: dict[str, str] | None) -> str:
    """Apply explicit TTS pronunciation substitutions (e.g. '4.0' -> 'አራት ነጥብ ዜሮ')."""
    if not pronounce:
        return text
    out = text
    # Replace longest keys first to avoid partial shadowing
    for src in sorted(pronounce.keys(), key=len, reverse=True):
        if src:
            out = out.replace(src, pronounce[src])
    return out


def resolve_ref_paths(sb: dict[str, Any], shot: dict[str, Any], base_dir: Path = ROOT_DIR) -> list[Path]:
    """Return ordered list of existing reference image paths for a shot."""
    char_map = {c["id"]: c for c in sb["characters"]}
    loc_map = {l["id"]: l for l in sb["locations"]}
    paths: list[Path] = []
    seen: set[Path] = set()

    # Respect explicit `"refs": []` (e.g. hands-only inserts) — only fall back to characters if `refs` is omitted/None
    raw_refs = shot["keyframe"].get("refs")
    ref_ids = list(shot["characters"]) if raw_refs is None else list(raw_refs)
    for ref_id in ref_ids:
        rel = None
        if ref_id in char_map:
            rel = char_map[ref_id].get("golden_ref")
        elif ref_id in loc_map:
            rel = loc_map[ref_id].get("ref")
        if rel:
            p = (base_dir / rel).resolve()
            if p.exists() and p not in seen:
                paths.append(p)
                seen.add(p)
    return paths


def resolve_narration_params(sb: dict[str, Any], shot: dict[str, Any]) -> dict[str, Any]:
    """Merge default and per-shot narration settings."""
    defaults = sb["defaults"]["narration"]
    narr = shot["narration"]
    return {
        "model": defaults["model"],
        "language": sb["meta"]["language"],
        "language_name": sb["meta"].get("language_name", sb["meta"]["language"]),
        "voice": narr.get("voice") or defaults["voice"],
        "style": narr.get("style") or defaults["style"],
        "text": narr["text"].strip(),
        "pronounce": narr.get("pronounce", {}),
    }


def resolve_motion_params(sb: dict[str, Any], shot: dict[str, Any]) -> dict[str, Any]:
    """Merge default and per-shot motion settings."""
    defaults = sb["defaults"]["motion"]
    motion = shot["motion"]
    return {
        "mode": motion["mode"],
        "model": defaults["model"] if motion["mode"] == "wan" else f"ffmpeg:{motion['mode']}",
        "prompt": motion.get("prompt", "").strip(),
        "seed": motion.get("seed", shot["keyframe"]["seed"]),
        "frames": motion.get("frames", defaults["frames"]),
        "steps": motion.get("steps", defaults["steps"]),
        "size": defaults["size"],
        "fps": sb["meta"]["fps"],
        "duration_s": shot["duration_s"],
        "trim_start_s": motion.get("trim_start_s", 0.0),
        "trim_end_s": motion.get("trim_end_s", 0.0),
        "kenburns": motion.get("kenburns"),
    }
