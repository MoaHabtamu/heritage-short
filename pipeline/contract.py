"""Storyboard contract loading, JSON Schema validation, semantic checks, and prompt resolution."""

from __future__ import annotations

import json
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


def wrap_subtitle_lines(text: str, max_chars: int = 40, max_lines: int = 2) -> list[str]:
    """Split subtitle text into chunks of at most `max_lines` lines, each <= `max_chars`."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    lines = textwrap.wrap(cleaned, width=max_chars, break_long_words=False, break_on_hyphens=False)
    chunks: list[str] = []
    for i in range(0, len(lines), max_lines):
        chunks.append("\n".join(lines[i : i + max_lines]))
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

    # Unique IDs
    char_map: dict[str, dict[str, Any]] = {}
    for ch in sb["characters"]:
        cid = ch["id"]
        if cid in char_map:
            errors.append(f"Duplicate character id: {cid}")
        char_map[cid] = ch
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

    return " | ".join(parts)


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
