"""Unit tests for storyboard JSON Schema and semantic contract validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pipeline.contract import ContractError, ROOT_DIR, validate_storyboard

TEMPLATE_PATH = ROOT_DIR / "schema" / "storyboard.template.json"


def _write_sb(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "storyboard.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def test_template_storyboard_is_valid() -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    assert len(sb["shots"]) == 9


def test_rejects_unknown_root_property(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    sb["unexpected_field"] = True
    with pytest.raises(ContractError, match="JSON Schema"):
        validate_storyboard(_write_sb(tmp_path, sb))


def test_rejects_short_shot_rationale(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    sb["shots"][0]["rationale"] = "Too short"
    with pytest.raises(ContractError, match="JSON Schema"):
        validate_storyboard(_write_sb(tmp_path, sb))


def test_rejects_runtime_out_of_60_to_90_bounds(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    for s in sb["shots"]:
        s["duration_s"] = 4.0  # 36s + 3s = 39s < 60s
    with pytest.raises(ContractError, match="between 60s and 90s"):
        validate_storyboard(_write_sb(tmp_path, sb))


def test_rejects_unknown_character_reference(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    sb["shots"][0]["characters"] = ["nonexistent_char"]
    with pytest.raises(ContractError, match="unknown character ref"):
        validate_storyboard(_write_sb(tmp_path, sb))


def test_rejects_narration_overflow_against_measured_audio(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    p = _write_sb(tmp_path, sb)
    with pytest.raises(ContractError, match="exceeds slot"):
        validate_storyboard(p, measured_narration_durations={"s01": 12.0})


def test_rejects_invalid_wan_frame_count(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    bad = copy.deepcopy(sb)
    bad["shots"][1]["motion"]["frames"] = 50  # not 4k+1
    with pytest.raises(ContractError, match="JSON Schema"):
        validate_storyboard(_write_sb(tmp_path, bad))


def test_rejects_odd_or_duplicate_exports(tmp_path: Path) -> None:
    sb = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    bad = copy.deepcopy(sb)
    bad["exports"][0]["size"] = [1081, 1920]
    with pytest.raises(ContractError, match="even dimensions"):
        validate_storyboard(_write_sb(tmp_path, bad))

    dup = copy.deepcopy(sb)
    dup["exports"].append({"id": "v916", "size": [1080, 1920]})
    with pytest.raises(ContractError, match="Duplicate export id"):
        validate_storyboard(_write_sb(tmp_path, dup))
