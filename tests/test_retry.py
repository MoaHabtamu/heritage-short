"""Unit tests for retry backoff, error classification, costs reporting, consent anchors, and offline guards."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pipeline.cache import Manifest
from pipeline.cli import _cer, _wer
from pipeline.contract import ContractError, ROOT_DIR, validate_storyboard
from pipeline.costs import generate_costs_md
from pipeline.providers.gemini import _classify_gemini_error
from pipeline.retry import PermanentError, TransientError, call_with_retry
from pipeline.runlog import RunLogger
from pipeline.stages.assemble import run_assemble
from pipeline.stages.music import run_music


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
        {"stage": "shots", "provider": "kaggle", "status": "ok", "latency_ms": 1000000, "gpu_s": 1000.0, "cost_usd": 0.0, "list_usd": 0.097},
        {"stage": "assemble", "provider": "local-ffmpeg", "status": "ok", "latency_ms": 120000, "gpu_s": None, "cost_usd": 0.0, "list_usd": 0.0},
    ]
    runs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    md = generate_costs_md(runs)
    # p50 must reflect ONLY the 1000s ok run, never dragged down by the 5s OOM error
    assert "| `shots` | 2 (1 / 1) | 1 | 1000.00 | 1000.00 |" in md
    assert "| `assemble` | 1 | 1 | 120.00 | 120.00 |" in md


def test_validate_storyboard_verifies_consent_ref_anchor_against_ethics_md(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    sb_bad = copy.deepcopy(sb)
    sb_bad["characters"][0]["consent_ref"] = "ETHICS.md#consent-999"
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb_bad), encoding="utf-8")
    (tmp_path / "ETHICS.md").write_text("| `consent-01` | Person |\n", encoding="utf-8")
    with pytest.raises(ContractError, match="consent-999"):
        validate_storyboard(sb_path)


def test_music_offline_fails_fast_and_assemble_rejects_missing_narration(tmp_path: Path) -> None:
    sb = validate_storyboard(ROOT_DIR / "schema" / "storyboard.template.json")
    manifest = Manifest(tmp_path / "outputs" / "manifest.json", base_dir=tmp_path)
    logger = RunLogger(tmp_path / "runs.jsonl", run_id="r-test", base_dir=tmp_path)
    with pytest.raises(RuntimeError, match="OFFLINE=1 cache miss for music:score"):
        run_music(sb, manifest, logger, gpu_executor="kenburns", offline=True, base_dir=tmp_path)

    dummy_music = tmp_path / "score.wav"
    dummy_music.write_bytes(b"RIFF_DUMMY")
    with pytest.raises(RuntimeError, match="Missing or stale cached narration WAV"):
        run_assemble(sb, manifest, dummy_music, run_id="r-test", base_dir=tmp_path)
