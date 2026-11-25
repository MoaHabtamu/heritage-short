"""Unit tests proving single-shot cache invalidation, engine isolation, and secret redaction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from pipeline.cache import (
    Manifest,
    build_plan,
    key_for_keyframe,
    key_for_narration,
    key_for_shot_motion,
)
from pipeline.contract import ROOT_DIR, validate_storyboard
from pipeline.runlog import RunLogger, merge_external_runs, read_runs

TEMPLATE_PATH = ROOT_DIR / "schema" / "storyboard.template.json"


def _seed_full_manifest(sb: dict, tmp_path: Path) -> Manifest:
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    for shot in sb["shots"]:
        sid = shot["id"]
        # Narration
        nk = key_for_narration(sb, shot)
        nw = tmp_path / "outputs" / "narration" / f"{sid}_{nk}.wav"
        nw.parent.mkdir(parents=True, exist_ok=True)
        nw.write_bytes(b"RIFF_FAKE_WAV")
        manifest.record("narration", sid, nk, "gemini-tts", [nw], "r-init")

        # Keyframes
        kk = key_for_keyframe(sb, shot, base_dir=tmp_path)
        kf = tmp_path / "outputs" / "keyframes" / sid / f"{kk}_c0.jpg"
        kf.parent.mkdir(parents=True, exist_ok=True)
        kf.write_bytes(b"FAKE_JPEG_DATA_" + sid.encode())
        manifest.record("keyframes", sid, kk, "flux-2-klein-4b", [kf], "r-init")

        # Shots
        mode = shot["motion"]["mode"]
        sk = key_for_shot_motion(sb, shot, kf, effective_engine=mode)
        sm = tmp_path / "outputs" / "shots" / f"{sid}_{sk}.mp4"
        sm.parent.mkdir(parents=True, exist_ok=True)
        sm.write_bytes(b"FAKE_MP4_" + sid.encode())
        manifest.record("shots", sid, sk, mode, [sm], "r-init")

    # Music
    from pipeline.cache import key_for_music

    mk = key_for_music(sb)
    mw = tmp_path / "outputs" / "music" / f"score_{mk}_seed101.wav"
    mw.parent.mkdir(parents=True, exist_ok=True)
    mw.write_bytes(b"FAKE_MUSIC")
    manifest.record("music", "score", mk, "ACE-Step-1.5", [mw], "r-init")
    return manifest


def test_one_keyframe_prompt_edit_invalidates_only_one_shot(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    manifest = _seed_full_manifest(sb, tmp_path)

    # Baseline: 100% cache hits
    rows_before = build_plan(sb, manifest, gpu_executor="kaggle", base_dir=tmp_path)
    assert all(r.status == "HIT" for r in rows_before)

    # Edit ONLY shot s03's keyframe prompt (a Ken Burns shot — exact walkthrough demo)
    sb_edit = copy.deepcopy(sb)
    sb_edit["shots"][2]["keyframe"]["prompt"] += ", warm morning steam rising"
    rows_after = build_plan(sb_edit, manifest, gpu_executor="kaggle", base_dir=tmp_path)

    kf_misses = [r.item_id for r in rows_after if r.stage == "keyframes" and r.status == "MISS"]
    narr_misses = [r.item_id for r in rows_after if r.stage == "narration" and r.status == "MISS"]
    music_misses = [r.item_id for r in rows_after if r.stage == "music" and r.status == "MISS"]

    assert kf_misses == ["s03"]
    assert narr_misses == []
    assert music_misses == []


def test_one_narration_edit_invalidates_only_one_narration_shot(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    manifest = _seed_full_manifest(sb, tmp_path)

    sb_edit = copy.deepcopy(sb)
    sb_edit["shots"][4]["narration"]["text"] = "Updated narration sentence for shot five."
    rows = build_plan(sb_edit, manifest, gpu_executor="kaggle", base_dir=tmp_path)

    misses = [(r.stage, r.item_id) for r in rows if r.status != "HIT"]
    assert misses == [("narration", "s05")]


def test_changing_selected_candidate_does_not_invalidate_keyframe_api_call(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    k0 = key_for_keyframe(sb, sb["shots"][0], base_dir=tmp_path)
    sb2 = copy.deepcopy(sb)
    sb2["shots"][0]["keyframe"]["selected"] = 2
    k2 = key_for_keyframe(sb2, sb2["shots"][0], base_dir=tmp_path)
    assert k0 == k2


def test_kenburns_fallback_never_collides_with_wan_cache_key(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    kf = tmp_path / "kf.jpg"
    kf.write_bytes(b"img")
    k_wan = key_for_shot_motion(sb, sb["shots"][1], kf, effective_engine="wan")
    k_fb = key_for_shot_motion(sb, sb["shots"][1], kf, effective_engine="kenburns_fallback")
    assert k_wan != k_fb


def test_runlog_redacts_secrets_and_merges_deduplicated(tmp_path: Path) -> None:
    runs_path = tmp_path / "runs.jsonl"
    logger = RunLogger(runs_path, run_id="r-test")
    logger.log(
        stage="smoke",
        shot_id="s01",
        provider="google-ai-studio",
        model="gemini-3.8-flash",
        executor="api",
        params={"api_key": "AIzaSyFakeKey1234567890123456789012345", "voice": "Kore"},
        seed=None,
        input_key="abc",
        attempt=1,
        status="error",
        latency_ms=120,
        error="Failed with Bearer supersecrettoken1234567890",
        call_id="c-dup1",
    )

    raw = runs_path.read_text(encoding="utf-8")
    assert "AIzaSyFakeKey" not in raw
    assert "supersecrettoken" not in raw

    ext = tmp_path / "gpu_runs.jsonl"
    ext.write_text(
        json.dumps({"call_id": "c-dup1", "stage": "shots"}) + "\n"
        + json.dumps({"call_id": "c-new2", "stage": "shots"}) + "\n",
        encoding="utf-8",
    )
    added = merge_external_runs(ext, runs_path)
    assert added == 1
    assert len(read_runs(runs_path)) == 2
