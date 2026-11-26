"""Unit tests proving single-shot cache invalidation, engine isolation, and secret redaction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from pipeline.cache import (
    Manifest,
    build_plan,
    key_for_keyframe,
    key_for_music,
    key_for_narration,
    key_for_shot_motion,
)
from pipeline.contract import ROOT_DIR, apply_pronounce, resolve_keyframe_prompt, resolve_ref_paths, validate_storyboard
from pipeline.providers.ffmpeg import _ass_timestamp
from pipeline.providers.kaggle import prepare_job_bundle
from pipeline.runlog import RunLogger, merge_external_runs, read_runs, sanitize_obj
from pipeline.stages.assemble import _actual_end_card_lines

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
    shot_misses = [r.item_id for r in rows_after if r.stage == "shots" and r.status == "MISS"]
    narr_misses = [r.item_id for r in rows_after if r.stage == "narration" and r.status == "MISS"]
    music_misses = [r.item_id for r in rows_after if r.stage == "music" and r.status == "MISS"]

    assert kf_misses == ["s03"]
    assert shot_misses == ["s03"]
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
        json.dumps({"call_id": "c-dup1", "stage": "shots", "input_key": "keep-me"}) + "\n"
        + json.dumps({"call_id": "c-new2", "stage": "shots", "input_key": "keep-me", "params": {"key": "D minor"}, "units": {"input_tokens": 12}}) + "\n",
        encoding="utf-8",
    )
    added = merge_external_runs(ext, runs_path)
    assert added == 1
    records = read_runs(runs_path)
    assert len(records) == 2
    # Legitimate telemetry fields must NOT be redacted
    merged = records[1]
    assert merged["input_key"] == "keep-me"
    assert merged["params"]["key"] == "D minor"
    assert merged["units"]["input_tokens"] == 12
    assert sanitize_obj({"kaggle_key": "abc", "cf_api_token": "xyz", "cache_key": "ok"}) == {
        "kaggle_key": "[REDACTED]",
        "cf_api_token": "[REDACTED]",
        "cache_key": "ok",
    }


def test_clean_clone_without_kaggle_preserves_cached_wan_and_acestep(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    manifest = _seed_full_manifest(sb, tmp_path)

    # Even with gpu_executor="kenburns" (simulating clean clone with no Kaggle credentials),
    # previously cached Wan shots and ACE-Step music MUST remain HIT and never be overwritten.
    rows = build_plan(sb, manifest, gpu_executor="kenburns", base_dir=tmp_path)
    assert all(r.status == "HIT" for r in rows)


def test_music_drone_fallback_key_never_collides_with_acestep() -> None:
    sb = validate_storyboard(TEMPLATE_PATH)
    assert key_for_music(sb, "acestep") != key_for_music(sb, "drone_fallback")


def test_apply_pronounce_and_scoped_prompt_anchors() -> None:
    assert apply_pronounce("በ 4.0 ውጤት", {"4.0": "አራት ነጥብ ዜሮ"}) == "በ አራት ነጥብ ዜሮ ውጤት"
    real_sb_path = ROOT_DIR / "storyboard.json"
    if real_sb_path.exists():
        sb = validate_storyboard(real_sb_path)
        s08 = next(s for s in sb["shots"] if s["id"] == "s08")
        p08 = resolve_keyframe_prompt(sb, s08)
        assert "CRT" not in p08
        assert "late-2000s" not in p08
        s02 = next(s for s in sb["shots"] if s["id"] == "s02")
        p02 = resolve_keyframe_prompt(sb, s02)
        assert "CRT" in p02


def test_kaggle_bundle_embeds_manifest_and_inputs(tmp_path: Path) -> None:
    fake_kf = tmp_path / "kf_s02.jpg"
    fake_kf.write_bytes(b"\xff\xd8\xff\xe0FAKE_JPEG_BYTES")
    bundle = prepare_job_bundle(
        job_name="test_wan",
        manifest_payload={"run_id": "r-test", "jobs": [{"shot_id": "s02", "keyframe_file": "kf_s02.jpg"}]},
        input_files=[fake_kf],
        worker_script=ROOT_DIR / "gpu" / "wan_worker.py",
        base_dir=tmp_path,
    )
    pushed_script = (bundle / "wan_worker.py").read_text(encoding="utf-8")
    assert 'EMBEDDED_BUNDLE_B64 = ""' not in pushed_script
    assert 'EMBEDDED_BUNDLE_B64 = "' in pushed_script


def test_wan_worker_frames_valid_handles_float_0_1() -> None:
    from gpu.wan_worker import _frames_valid

    # Valid [0, 1] float frames as returned by diffusers by default
    valid_float = [
        [[[0.15 + ((r + c) % 5) * 0.15, 0.3, 0.7] for c in range(8)] for r in range(8)]
        for _ in range(2)
    ]
    ok, mean_v, std_v = _frames_valid(valid_float)
    assert ok is True and mean_v > 50.0 and std_v > 10.0

    # All-black frame must fail
    black = [[[[0.0, 0.0, 0.0] for _ in range(4)] for _ in range(4)] for _ in range(2)]
    ok_b, _, _ = _frames_valid(black)
    assert ok_b is False

    # NaN frame must fail
    nan_frame = [[[[float("nan"), 0.5, 0.5] for _ in range(2)] for _ in range(2)]]
    ok_n, _, _ = _frames_valid(nan_frame)
    assert ok_n is False

    # uint8/int all-1s dark frame must NOT be scaled by 255x and must fail
    dark_int = [[[[1, 1, 1] for _ in range(4)] for _ in range(4)] for _ in range(2)]
    ok_d, _, _ = _frames_valid(dark_int)
    assert ok_d is False


def test_explicit_empty_refs_respected_and_hands_only_skips_face_desc(tmp_path: Path) -> None:
    real_sb_path = ROOT_DIR / "storyboard.json"
    if not real_sb_path.exists():
        return
    sb = validate_storyboard(real_sb_path)
    # Give dad an existing golden_ref on disk
    ref_file = tmp_path / "refs" / "dad.jpg"
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    ref_file.write_bytes(b"FAKE_REF")
    sb["characters"][0]["golden_ref"] = "refs/dad.jpg"

    s02 = next(s for s in sb["shots"] if s["id"] == "s02")
    assert s02["keyframe"]["refs"] == []
    assert resolve_ref_paths(sb, s02, base_dir=tmp_path) == []
    assert "Character (Dad" not in resolve_keyframe_prompt(sb, s02)

    s05 = next(s for s in sb["shots"] if s["id"] == "s05")
    assert resolve_ref_paths(sb, s05, base_dir=tmp_path) == [ref_file.resolve()]


def test_ass_timestamp_rollover_and_redaction_and_dynamic_end_card(tmp_path: Path) -> None:
    assert _ass_timestamp(59.996) == "0:01:00.00"
    assert _ass_timestamp(3599.999) == "1:00:00.00"

    redacted = sanitize_obj(
        {
            "token": "secret1",
            "accessToken": "secret2",
            "apiKey": "secret3",
            "input_tokens": 42,
            "output_tokens": 18,
            "input_key": "abc123",
            "key": "D minor",
        }
    )
    assert redacted["token"] == "[REDACTED]"
    assert redacted["accessToken"] == "[REDACTED]"
    assert redacted["apiKey"] == "[REDACTED]"
    assert redacted["input_tokens"] == 42
    assert redacted["output_tokens"] == 18
    assert redacted["input_key"] == "abc123"
    assert redacted["key"] == "D minor"

    sb = validate_storyboard(TEMPLATE_PATH)
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"x")
    manifest.record("shots", "s02", "k", "kenburns_fallback", [dummy], "r1")
    manifest.record("music", "score", "k", "ffmpeg:drone_fallback", [dummy], "r1")
    ec_lines = _actual_end_card_lines(sb, manifest)
    assert "FFmpeg Ken Burns" in ec_lines[-1]
    assert "FFmpeg Ambient Pad" in ec_lines[-1]
    assert "Wan 2.2" not in ec_lines[-1]
    assert "ACE-Step" not in ec_lines[-1]


def test_wan_cache_key_independent_of_slot_duration_and_balanced_subtitles(tmp_path: Path) -> None:
    from pipeline.contract import wrap_subtitle_lines

    sb = validate_storyboard(TEMPLATE_PATH)
    kf = tmp_path / "kf.jpg"
    kf.write_bytes(b"img")
    shot_a = copy.deepcopy(sb["shots"][1])
    shot_b = copy.deepcopy(sb["shots"][1])
    shot_a["duration_s"] = 8.0
    shot_b["duration_s"] = 11.1
    assert key_for_shot_motion(sb, shot_a, kf, effective_engine="wan") == key_for_shot_motion(
        sb, shot_b, kf, effective_engine="wan"
    )
    # Ken Burns clips render exact duration_s, so their cache key MUST depend on duration_s
    assert key_for_shot_motion(sb, shot_a, kf, effective_engine="kenburns") != key_for_shot_motion(
        sb, shot_b, kf, effective_engine="kenburns"
    )

    # Balanced, lossless subtitle wrapping: zero dropped words & zero tiny orphans across real storyboard
    chunks = wrap_subtitle_lines("Today, I build just like Dad—with code.", max_chars=38, max_lines=2)
    assert len(chunks) == 1
    lines = chunks[0].split("\n")
    assert all(len(ln.split()) >= 2 for ln in lines)

    real_sb_path = ROOT_DIR / "storyboard.json"
    if real_sb_path.exists():
        real_sb = validate_storyboard(real_sb_path)
        for sh in real_sb["shots"]:
            sub = sh["narration"]["subtitle_en"].strip()
            wrapped_chunks = wrap_subtitle_lines(sub, max_chars=38, max_lines=2)
            reconstructed = " ".join(c.replace("\n", " ") for c in wrapped_chunks)
            assert reconstructed == " ".join(sub.split()), f"Word loss in {sh['id']}: {reconstructed!r} != {sub!r}"
            for ch in wrapped_chunks:
                ch_lines = ch.split("\n")
                assert len(ch_lines) <= 2
                assert len(ch.split()) >= 3, f"Tiny orphan chunk in {sh['id']}: {ch!r}"
                assert all(len(ln) <= 38 for ln in ch_lines)

    # Regression: quoted sentence ending ('!" ') must split cleanly without stranding next word
    quoted_s06 = (
        'Right away, my eldest sister shouted, "Open Facebook for me!" '
        "None of us knew what it was—we laughed until midnight trying anyway."
    )
    q_chunks = wrap_subtitle_lines(quoted_s06, max_chars=38, max_lines=2)
    assert len(q_chunks) == 2
    assert q_chunks[0].endswith('"Open Facebook for me!"'), f"Bad quote split: {q_chunks!r}"
    assert q_chunks[1].startswith("None of us"), f"Bad quote split: {q_chunks!r}"

    # Measured runtime validation catches narration overrun past 90s
    import pytest
    from pipeline.contract import ContractError

    overrun = {s["id"]: 12.0 for s in sb["shots"]}
    with pytest.raises(ContractError, match="Measured assembled duration"):
        validate_storyboard(TEMPLATE_PATH, measured_narration_durations=overrun)


def test_plan_reports_cached_fallback_engine_and_ass_cues_never_invert(tmp_path: Path) -> None:
    from pipeline.providers.ffmpeg import build_ass_subtitles

    sb = validate_storyboard(TEMPLATE_PATH)
    manifest = _seed_full_manifest(sb, tmp_path)
    # Record a fallback TTS engine on s09 under the exact same cache key
    s09 = sb["shots"][-1]
    k09 = key_for_narration(sb, s09)
    wav09 = tmp_path / "outputs" / "narration" / f"s09_{k09}.wav"
    manifest.record("narration", "s09", k09, "gemini-3.8-flash-lite-tts", [wav09], "r-fb")
    rows = build_plan(sb, manifest, gpu_executor="kenburns", base_dir=tmp_path)
    s09_row = next(r for r in rows if r.stage == "narration" and r.item_id == "s09")
    assert s09_row.status == "HIT"
    assert s09_row.engine == "gemini-3.8-flash-lite-tts"

    # Stress-test ASS cue monotonicity with a very long subtitle in a short 0.8s speech span
    ass_out = tmp_path / "stress.ass"
    build_ass_subtitles(
        sb,
        [
            {
                "shot_id": "s01",
                "speech_start_s": 0.5,
                "speech_dur_s": 0.8,
                "subtitle_en": (
                    "One extraordinarily long subtitle sentence designed to split into many "
                    "multiple sequential cards inside an impossibly brief speech window."
                ),
            }
        ],
        "v916",
        1080,
        1920,
        ass_out,
    )
    dialogues = [ln for ln in ass_out.read_text(encoding="utf-8").splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogues) >= 2
    prev_end = -1.0
    for d in dialogues:
        parts = d.split(",")
        st_s = sum(float(x) * m for x, m in zip(parts[1].split(":"), (3600, 60, 1)))
        en_s = sum(float(x) * m for x, m in zip(parts[2].split(":"), (3600, 60, 1)))
        assert en_s > st_s, f"Inverted ASS cue: {d}"
        assert st_s >= prev_end - 0.02, f"Overlapping ASS cue: {d}"
        prev_end = en_s


