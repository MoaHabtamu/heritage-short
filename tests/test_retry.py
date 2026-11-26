"""Unit tests for retry backoff, error classification, costs reporting, consent anchors, and offline guards."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pipeline.cache import Manifest, key_for_keyframe, key_for_music, key_for_narration, key_for_shot_motion
from pipeline.cli import _cer, _wer
from pipeline.contract import ContractError, ROOT_DIR, validate_storyboard
from pipeline.costs import generate_costs_md
from pipeline.providers.gemini import _classify_gemini_error
from pipeline.retry import PermanentError, TransientError, call_with_retry
from pipeline.runlog import RunLogger, merge_external_runs, read_runs
from pipeline.stages.assemble import _detect_media_anomalies, evaluate_qc_gates, run_assemble
from pipeline.stages.music import run_music
from pipeline.stages.shots import run_shots


def test_retry_transient_respects_retry_after_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("pipeline.retry.time.sleep", lambda s: sleeps.append(s))
    calls = {"n": 0}
    retries_seen: list[tuple[int, float]] = []

    def flaky(attempt: int) -> str:
        calls["n"] = attempt
        if attempt == 1:
            raise TransientError("429 rate limited", retry_after_s=7.5)
        if attempt == 2:
            raise TransientError("503 service unavailable")
        return "ok"

    out = call_with_retry(
        flaky,
        max_attempts=3,
        base_delay_s=1.0,
        on_retry=lambda att, _exc, delay: retries_seen.append((att, delay)),
    )
    assert out == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert 7.5 <= sleeps[0] <= 10.5
    assert sleeps[1] >= 2.0
    assert retries_seen[0][0] == 1
    assert retries_seen[0][1] == sleeps[0]


def test_retry_permanent_fails_fast_without_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("pipeline.retry.time.sleep", lambda s: sleeps.append(s))
    attempts = {"n": 0}

    def bad(attempt: int) -> str:
        attempts["n"] = attempt
        raise PermanentError("400 INVALID_ARGUMENT")

    with pytest.raises(PermanentError, match="400 INVALID_ARGUMENT"):
        call_with_retry(bad, max_attempts=3)
    assert attempts["n"] == 1
    assert sleeps == []


def test_classify_gemini_error_distinguishes_daily_quota_vs_rpm_and_404() -> None:
    assert isinstance(_classify_gemini_error(RuntimeError("404 NOT_FOUND model missing")), PermanentError)
    assert isinstance(_classify_gemini_error(RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel")), PermanentError)
    rpm_err = _classify_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: 42.5s"))
    assert isinstance(rpm_err, TransientError)
    assert rpm_err.retry_after_s == pytest.approx(42.5)


def test_cer_and_wer_strip_ethiopic_and_latin_punctuation() -> None:
    ref = "አባዬ፣ ፊልም።"
    hyp = "አባዬ ፊልም"
    assert _cer(ref, hyp, strip_punct=False) > 0.0
    assert _cer(ref, hyp, strip_punct=True) == 0.0
    assert _wer(ref, hyp) == 0.0


def test_costs_md_computes_ok_only_percentiles_and_separates_local_ffmpeg(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl"
    rows = [
        {"stage": "shots", "provider": "kaggle", "status": "error", "latency_ms": 5000, "gpu_s": 5.0, "cost_usd": 0.0, "list_usd": 0.001},
        {"stage": "shots", "provider": "kaggle", "status": "kaggle_error_fallback", "latency_ms": 120000, "gpu_s": None, "cost_usd": 0.0, "list_usd": 0.0},
        {"stage": "shots", "provider": "kaggle", "status": "ok", "latency_ms": 1000000, "gpu_s": 1000.0, "cost_usd": 0.0, "list_usd": 0.097},
        {"stage": "ceiling_tts", "provider": "google-ai-studio", "status": "ok", "latency_ms": 4000, "params": {"asr_model": "gemini-3.5-flash-lite"}, "units": {"chars": 50}, "cost_usd": 0.0, "list_usd": 0.001},
        {"stage": "ceiling_tts", "provider": "google-ai-studio", "status": "ok", "latency_ms": 7200, "params": {"asr_model": "gemini-3.5-flash-lite"}, "units": {"chars": 100, "input_tokens": 30}, "cost_usd": 0.0, "list_usd": 0.002},
        {"stage": "assemble", "provider": "local-ffmpeg", "status": "ok", "latency_ms": 120000, "gpu_s": None, "cost_usd": 0.0, "list_usd": 0.0},
    ]
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    md = generate_costs_md(runs)
    # p50 reflects ONLY the 1000s ok run; Failed / Orch Wall counts ONLY gpu_s=None rows (2.00 min, not 2.08)
    assert "| `shots` | 3 (1 / 2) | 1 | 1000.00 | 1000.00 | 16.75 | 2.00 |" in md
    assert "| `ceiling_tts (ASR-only)` | 1 (1 / 0) | 1 | 4.00 | 4.00 |" in md
    assert "| `ceiling_tts (TTS+ASR)` | 1 (1 / 0) | 1 | 7.20 | 7.20 |" in md
    assert "| `assemble` | 1 | 1 | 120.00 | 120.00 |" in md


def test_validate_storyboard_verifies_consent_ref_anchor_and_rejects_missing_file(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    (tmp_path / "ETHICS.md").write_text('| <a id="consent-01"></a>`consent-01` | Person |\n', encoding="utf-8")

    sb_bad_anchor = copy.deepcopy(sb)
    sb_bad_anchor["characters"][0]["consent_ref"] = "ETHICS.md#consent-999"
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb_bad_anchor), encoding="utf-8")
    with pytest.raises(ContractError, match="consent-999"):
        validate_storyboard(sb_path)

    sb_missing_file = copy.deepcopy(sb)
    sb_missing_file["characters"][0]["consent_ref"] = "MISSING.md#no-record"
    sb_path.write_text(json.dumps(sb_missing_file), encoding="utf-8")
    with pytest.raises(ContractError, match="missing file 'MISSING.md'"):
        validate_storyboard(sb_path)


def test_music_offline_fails_fast_even_with_inbox_and_assemble_rejects_missing_narration(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    logger = RunLogger(tmp_path / "runs.jsonl", run_id="r-test", base_dir=tmp_path)

    # Even if an untracked inbox WAV exists, offline=True must refuse to import it
    ck_ace = key_for_music(sb, effective_engine="acestep")
    inbox_wav = tmp_path / "inbox" / f"score_{ck_ace}_seed{sb['music']['selected_seed']}.wav"
    inbox_wav.parent.mkdir(parents=True, exist_ok=True)
    inbox_wav.write_bytes(b"RIFF_INBOX")
    with pytest.raises(RuntimeError, match="OFFLINE=1 cache miss for music:score"):
        run_music(sb, manifest, logger, gpu_executor="kenburns", offline=True, base_dir=tmp_path)

    dummy_music = tmp_path / "score.wav"
    dummy_music.write_bytes(b"RIFF_DUMMY")
    with pytest.raises(RuntimeError, match="Missing or stale cached narration WAV"):
        run_assemble(sb, manifest, dummy_music, run_id="r-test", base_dir=tmp_path)


def test_shots_and_assemble_reject_stale_keyframe_after_prompt_edit(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    logger = RunLogger(tmp_path / "runs.jsonl", run_id="r-test", base_dir=tmp_path)

    # Populate valid cached narration, keyframes, and shot clips for original storyboard
    for shot in sb["shots"]:
        sid = shot["id"]
        if shot["narration"]["text"].strip():
            wav = tmp_path / "outputs" / "narration" / f"{sid}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFF_WAV")
            manifest.record("narration", sid, key_for_narration(sb, shot), "tts", [wav], "r-init")
        kf = tmp_path / "outputs" / "keyframes" / sid / "c0.jpg"
        kf.parent.mkdir(parents=True, exist_ok=True)
        kf.write_bytes(b"JPEG_BYTES")
        manifest.record("keyframes", sid, key_for_keyframe(sb, shot, base_dir=tmp_path), "flux", [kf], "r-init")
        clip = tmp_path / "outputs" / "shots" / f"{sid}.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"MP4_BYTES")
        eff = shot["motion"]["mode"]
        manifest.record("shots", sid, key_for_shot_motion(sb, shot, kf, effective_engine=eff), eff, [clip], "r-init")

    # Mutate ONLY s01 keyframe prompt while leaving old image & clip intact in manifest
    sb_edited = copy.deepcopy(sb)
    sb_edited["shots"][0]["keyframe"]["prompt"] += " with a warm brass lantern on the table"

    with pytest.raises(RuntimeError, match="Shot s01: keyframe is missing or stale"):
        run_shots(sb_edited, manifest, logger, gpu_executor="kenburns", only_shots={"s01"}, base_dir=tmp_path)

    dummy_music = tmp_path / "score.wav"
    dummy_music.write_bytes(b"RIFF_DUMMY")
    # Stub probe_media so _compute_timeline reads dummy WAVs and reaches the keyframe freshness guard
    import pipeline.stages.assemble as asm_mod

    orig_probe = asm_mod.probe_media
    asm_mod.probe_media = lambda _p: {"duration_s": 5.0}
    try:
        with pytest.raises(RuntimeError, match="Missing or stale keyframe for s01"):
            run_assemble(sb_edited, manifest, dummy_music, run_id="r-test", base_dir=tmp_path)
    finally:
        asm_mod.probe_media = orig_probe


def test_shots_offline_fails_fast_for_kenburns_miss(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    logger = RunLogger(tmp_path / "runs.jsonl", run_id="r-test", base_dir=tmp_path)
    shot0 = sb["shots"][0]
    kf = tmp_path / "outputs" / "keyframes" / shot0["id"] / "c0.jpg"
    kf.parent.mkdir(parents=True, exist_ok=True)
    kf.write_bytes(b"JPEG_BYTES")
    manifest.record("keyframes", shot0["id"], key_for_keyframe(sb, shot0, base_dir=tmp_path), "flux", [kf], "r-init")

    with pytest.raises(RuntimeError, match="OFFLINE=1 cache miss for shot s01"):
        run_shots(sb, manifest, logger, gpu_executor="kenburns", only_shots={"s01"}, offline=True, base_dir=tmp_path)


def test_qc_gate_and_anomaly_detector_enforce_nonzero_exit_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FailProc:
        returncode = 1
        stdout = ""
        stderr = "ffmpeg error: invalid stream"

    monkeypatch.setattr("pipeline.stages.assemble.subprocess.run", lambda *a, **k: _FailProc())
    with pytest.raises(RuntimeError, match="FFmpeg freezedetect failed"):
        _detect_media_anomalies(tmp_path / "bad.mp4", end_card_start_s=80.0)

    good = {
        "v916": {
            "duration_s": 88.88,
            "aac_true_peak_db": -1.27,
            "aac_lufs": -14.25,
            "narrative_freeze_s": 0.0,
            "silence_events": 0,
            "pix_fmt": "yuv420p",
        }
    }
    passed, failures = evaluate_qc_gates(good)
    assert passed is True and failures == []

    bad = copy.deepcopy(good)
    bad["v916"]["aac_true_peak_db"] = -0.4
    bad["v916"]["narrative_freeze_s"] = 2.5
    bad["v916"]["silence_events"] = 1
    bad["v916"]["pix_fmt"] = "yuvj420p"
    passed_bad, failures_bad = evaluate_qc_gates(bad)
    assert passed_bad is False
    assert len(failures_bad) == 4


def test_merge_external_runs_stamps_null_git_sha(tmp_path: Path) -> None:
    ext = tmp_path / "gpu_runs.jsonl"
    target = tmp_path / "runs.jsonl"
    ext.write_text(json.dumps({"call_id": "kg-nullsha", "stage": "shots", "git_sha": None}) + "\n", encoding="utf-8")
    added = merge_external_runs(ext, target, base_dir=ROOT_DIR)
    assert added == 1
    rows = read_runs(target)
    assert rows[0]["git_sha"] not in (None, "", "uncommitted")
