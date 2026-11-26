"""Append-only runs.jsonl telemetry logger with secret redaction and GPU log merging."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.contract import ROOT_DIR

DEFAULT_RUNS_PATH = ROOT_DIR / "runs.jsonl"

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z_-]{20,}"),
    re.compile(r"cfut_[0-9A-Za-z_-]{20,}"),
    re.compile(r"KGAT_[0-9A-Za-z_-]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    re.compile(r"(api[_-]?key|token|secret|password)\s*[=:]\s*\S+", re.IGNORECASE),
]


def redact_text(text: str | None) -> str | None:
    if text is None:
        return None
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


_SECRET_KEY_PATTERNS = re.compile(
    r"(^|_)(api_?key|access_?key|kaggle_?key|secret|password|passwd|authorization|auth_?token|api_?token|access_?token|refresh_?token|cf_api_token|bearer|token)(_|$)|(?:apiKey|accessToken|authToken|refreshToken)$",
    re.IGNORECASE,
)


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if _SECRET_KEY_PATTERNS.search(str(k)):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = sanitize_obj(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    return obj


def new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"r{ts}-{uuid.uuid4().hex[:6]}"


def new_call_id() -> str:
    return f"c-{uuid.uuid4().hex[:8]}"


def git_sha(base_dir: Path = ROOT_DIR) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(base_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def git_is_dirty(base_dir: Path = ROOT_DIR) -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(base_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _rel_output_path(raw_path: str, base_dir: Path = ROOT_DIR) -> str:
    try:
        p = Path(raw_path)
        if p.is_absolute():
            return p.resolve().relative_to(base_dir.resolve()).as_posix()
    except Exception:
        pass
    return raw_path


class RunLogger:
    """Writes strictly one JSON line per actual model call / attempt."""

    def __init__(
        self,
        path: Path = DEFAULT_RUNS_PATH,
        run_id: str | None = None,
        *,
        experiment_id: str | None = None,
        base_dir: Path = ROOT_DIR,
    ) -> None:
        self.path = path
        self.run_id = run_id or new_run_id()
        self.base_dir = base_dir
        self._default_experiment_id = experiment_id or os.environ.get("HERITAGE_EXPERIMENT_ID") or None
        self._git_sha = git_sha(base_dir)
        self._git_dirty = git_is_dirty(base_dir)
        self._host = os.environ.get("HERITAGE_HOST", socket.gethostname())

    def log(
        self,
        *,
        stage: str,
        shot_id: str | None,
        provider: str,
        model: str,
        executor: str,
        params: dict[str, Any],
        seed: int | None,
        input_key: str,
        attempt: int,
        status: str,
        latency_ms: int | None,
        cost_usd: float = 0.0,
        list_usd: float | None = None,
        gpu_s: float | None = None,
        units: dict[str, Any] | None = None,
        outputs: list[dict[str, str]] | None = None,
        error: str | None = None,
        call_id: str | None = None,
        experiment_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_outputs: list[dict[str, str]] = []
        for item in outputs or []:
            if isinstance(item, dict) and "path" in item:
                norm_outputs.append({**item, "path": _rel_output_path(str(item["path"]), self.base_dir)})
            else:
                norm_outputs.append(item)

        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "call_id": call_id or new_call_id(),
            "stage": stage,
            "shot_id": shot_id,
            "experiment_id": experiment_id if experiment_id is not None else self._default_experiment_id,
            "provider": provider,
            "model": model,
            "executor": executor,
            "params": sanitize_obj(params),
            "seed": seed,
            "input_key": input_key,
            "attempt": attempt,
            "status": status,
            "error": redact_text(error),
            "latency_ms": int(latency_ms) if latency_ms is not None else None,
            "gpu_s": round(gpu_s, 3) if gpu_s is not None else None,
            "units": units or {},
            "cost_usd": round(float(cost_usd), 6),
            "list_usd": round(float(list_usd), 6) if list_usd is not None else None,
            "outputs": norm_outputs,
            "git_sha": self._git_sha,
            "git_dirty": self._git_dirty,
            "host": self._host,
        }
        if extra:
            record.update(sanitize_obj(extra))

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def read_runs(path: Path = DEFAULT_RUNS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def merge_external_runs(
    external_jsonl: Path,
    target_jsonl: Path = DEFAULT_RUNS_PATH,
    *,
    base_dir: Path = ROOT_DIR,
) -> int:
    """Merge GPU worker logs into runs.jsonl, deduplicating by call_id and stamping git provenance."""
    if not external_jsonl.exists():
        return 0
    existing_ids = {r.get("call_id") for r in read_runs(target_jsonl) if r.get("call_id")}
    cur_sha = git_sha(base_dir)
    cur_dirty = git_is_dirty(base_dir)
    cur_exp = os.environ.get("HERITAGE_EXPERIMENT_ID") or None
    added = 0
    target_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with target_jsonl.open("a", encoding="utf-8") as out:
        for rec in read_runs(external_jsonl):
            cid = rec.get("call_id")
            if cid and cid in existing_ids:
                continue
            enriched = dict(rec)
            if not enriched.get("git_sha"):
                enriched["git_sha"] = cur_sha
            if enriched.get("git_dirty") is None:
                enriched["git_dirty"] = cur_dirty
            if not enriched.get("experiment_id") and cur_exp:
                enriched["experiment_id"] = cur_exp
            elif "experiment_id" not in enriched:
                enriched["experiment_id"] = cur_exp
            out.write(json.dumps(sanitize_obj(enriched), ensure_ascii=False) + "\n")
            if cid:
                existing_ids.add(cid)
            added += 1
    return added
