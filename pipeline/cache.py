"""Content-addressed input hashing, manifest management, and execution plan generation."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.contract import (
    ROOT_DIR,
    resolve_keyframe_prompt,
    resolve_motion_params,
    resolve_narration_params,
    resolve_ref_paths,
)

# Bump manually when a stage's generation logic intentionally changes.
# We do NOT hash .py source files so refactoring doesn't invalidate the film.
STAGE_VERSIONS: dict[str, str] = {
    "narration": "1",
    "keyframes": "1",
    "shots": "1",
    "music": "1",
    "assemble": "1",
}

DEFAULT_MANIFEST_PATH = ROOT_DIR / "outputs" / "manifest.json"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_hash(obj: Any, length: int = 16) -> str:
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest[:length]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Manifest:
    """Tracks cached outputs by stage and item_id with SHA-256 verification."""

    def __init__(self, path: Path = DEFAULT_MANIFEST_PATH, base_dir: Path = ROOT_DIR) -> None:
        self.path = path
        self.base_dir = base_dir
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "entries": {}}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if "entries" not in loaded:
                loaded["entries"] = {}
            return loaded
        except json.JSONDecodeError:
            return {"version": 1, "entries": {}}

    def save(self) -> None:
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(self.path, self.data)

    @staticmethod
    def _slot(stage: str, item_id: str) -> str:
        return f"{stage}:{item_id}"

    def get(self, stage: str, item_id: str) -> dict[str, Any] | None:
        return self.data["entries"].get(self._slot(stage, item_id))

    def remove(self, stage: str, item_id: str) -> None:
        slot = self._slot(stage, item_id)
        if slot in self.data["entries"]:
            del self.data["entries"][slot]
            self.save()

    def is_hit(self, stage: str, item_id: str, cache_key: str, verify_hash: bool = False) -> bool:
        entry = self.get(stage, item_id)
        if not entry or entry.get("cache_key") != cache_key:
            return False
        files = entry.get("files", [])
        if not files:
            return False
        for item in files:
            p = self.base_dir / item["path"]
            if not p.exists() or p.stat().st_size == 0:
                return False
            if verify_hash and item.get("sha256") and file_sha256(p) != item["sha256"]:
                return False
        return True

    def record(
        self,
        stage: str,
        item_id: str,
        cache_key: str,
        engine: str,
        file_paths: list[Path],
        run_id: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rel_files = []
        for fp in file_paths:
            abs_fp = fp.resolve()
            try:
                rel = abs_fp.relative_to(self.base_dir.resolve()).as_posix()
            except ValueError:
                rel = abs_fp.as_posix()
            rel_files.append({"path": rel, "sha256": file_sha256(abs_fp)})

        entry: dict[str, Any] = {
            "stage": stage,
            "item_id": item_id,
            "cache_key": cache_key,
            "engine": engine,
            "files": rel_files,
            "run_id": run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            entry["extra"] = extra

        self.data["entries"][self._slot(stage, item_id)] = entry
        self.save()
        return entry


def key_for_narration(sb: dict[str, Any], shot: dict[str, Any]) -> str:
    params = resolve_narration_params(sb, shot)
    return canonical_hash(
        {
            "stage": "narration",
            "v": STAGE_VERSIONS["narration"],
            "params": params,
        }
    )


def key_for_keyframe(sb: dict[str, Any], shot: dict[str, Any], base_dir: Path = ROOT_DIR) -> str:
    """Note: keyframe.selected is intentionally excluded so changing pick does not regenerate."""
    kf = shot["keyframe"]
    model = kf.get("model") or sb["defaults"]["keyframe"]["model"]
    fallback_model = sb["defaults"]["keyframe"].get("fallback_model", "")
    refs = resolve_ref_paths(sb, shot, base_dir=base_dir)
    ref_hashes = [{"name": p.name, "sha256": file_sha256(p)} for p in refs]
    return canonical_hash(
        {
            "stage": "keyframes",
            "v": STAGE_VERSIONS["keyframes"],
            "model": model,
            "fallback_model": fallback_model,
            "candidates": sb["defaults"]["keyframe"]["candidates"],
            "steps": sb["defaults"]["keyframe"].get("steps", 4),
            "size": sb["style"]["master"]["size"],
            "negative": sb["style"].get("negative", ""),
            "resolved_prompt": resolve_keyframe_prompt(sb, shot),
            "seed": kf["seed"],
            "refs": ref_hashes,
        }
    )


def selected_keyframe_path(
    manifest: Manifest,
    shot: dict[str, Any],
    base_dir: Path = ROOT_DIR,
) -> Path | None:
    entry = manifest.get("keyframes", shot["id"])
    if not entry:
        return None
    files = entry.get("files", [])
    idx = int(shot["keyframe"]["selected"])
    if 0 <= idx < len(files):
        p = base_dir / files[idx]["path"]
        return p if p.exists() else None
    if files:
        p = base_dir / files[0]["path"]
        return p if p.exists() else None
    return None


def key_for_shot_motion(
    sb: dict[str, Any],
    shot: dict[str, Any],
    keyframe_path: Path | None,
    effective_engine: str,
) -> str:
    params = resolve_motion_params(sb, shot)
    if effective_engine == "wan":
        # Wan generates fixed `frames` @ `fps`; slot `duration_s` is applied in assembly, not on GPU.
        params = {k: v for k, v in params.items() if k != "duration_s"}
    kf_sha = file_sha256(keyframe_path) if (keyframe_path and keyframe_path.exists()) else "MISSING_KEYFRAME"
    return canonical_hash(
        {
            "stage": "shots",
            "v": STAGE_VERSIONS["shots"],
            "engine": effective_engine,
            "keyframe_sha256": kf_sha,
            "params": params,
        }
    )


def key_for_music(sb: dict[str, Any], effective_engine: str = "acestep") -> str:
    music = sb["music"]
    return canonical_hash(
        {
            "stage": "music",
            "v": STAGE_VERSIONS["music"],
            "engine": effective_engine,
            "model": music["model"],
            "caption": music["caption"].strip(),
            "bpm": music["bpm"],
            "key": music["key"],
            "duration_s": music["duration_s"],
            "instrumental": music["instrumental"],
            "candidate_seeds": music["candidate_seeds"],
        }
    )


@dataclass
class PlanRow:
    stage: str
    item_id: str
    cache_key: str
    engine: str
    status: str  # HIT | MISS | FALLBACK | SKIP
    reason: str


def build_plan(
    sb: dict[str, Any],
    manifest: Manifest,
    gpu_executor: str = "auto",
    base_dir: Path = ROOT_DIR,
) -> list[PlanRow]:
    from pipeline.providers.kaggle import resolve_gpu_executor

    resolved_gpu = resolve_gpu_executor(gpu_executor)
    rows: list[PlanRow] = []

    # Narration
    for shot in sb["shots"]:
        sid = shot["id"]
        if not shot["narration"]["text"].strip():
            rows.append(PlanRow("narration", sid, "-", "none", "SKIP", "silent shot"))
            continue
        k = key_for_narration(sb, shot)
        hit = manifest.is_hit("narration", sid, k)
        actual_eng = (manifest.get("narration", sid) or {}).get("engine") if hit else None
        rows.append(
            PlanRow(
                "narration",
                sid,
                k,
                actual_eng or sb["defaults"]["narration"]["model"],
                "HIT" if hit else "MISS",
                "cached" if hit else "new or modified narration",
            )
        )

    # Keyframes
    kf_hits: dict[str, bool] = {}
    for shot in sb["shots"]:
        sid = shot["id"]
        k = key_for_keyframe(sb, shot, base_dir=base_dir)
        hit = manifest.is_hit("keyframes", sid, k)
        kf_hits[sid] = hit
        model = shot["keyframe"].get("model") or sb["defaults"]["keyframe"]["model"]
        actual_kf_eng = (manifest.get("keyframes", sid) or {}).get("engine") if hit else None
        rows.append(
            PlanRow(
                "keyframes",
                sid,
                k,
                actual_kf_eng or model,
                "HIT" if hit else "MISS",
                "cached" if hit else "new or modified keyframe prompt/refs",
            )
        )

    # Shots (motion)
    for shot in sb["shots"]:
        sid = shot["id"]
        mode = shot["motion"]["mode"]
        kf_path = selected_keyframe_path(manifest, shot, base_dir=base_dir)

        # If the upstream keyframe is dirty, downstream motion will also regenerate
        if not kf_hits.get(sid, False):
            eff = "kenburns_fallback" if (mode == "wan" and resolved_gpu == "kenburns") else mode
            k_pending = key_for_shot_motion(sb, shot, None, effective_engine=eff)
            rows.append(
                PlanRow(
                    "shots",
                    sid,
                    k_pending,
                    eff,
                    "FALLBACK" if eff == "kenburns_fallback" else "MISS",
                    "upstream keyframe changed",
                )
            )
            continue

        # Always honor an already-cached Wan clip first (preserves clean-clone OFFLINE=1 reproduction)
        if mode == "wan":
            k_wan = key_for_shot_motion(sb, shot, kf_path, effective_engine="wan")
            if manifest.is_hit("shots", sid, k_wan):
                rows.append(PlanRow("shots", sid, k_wan, "wan", "HIT", "cached wan clip"))
                continue

        effective_engine = mode
        is_fallback = False
        if mode == "wan" and resolved_gpu == "kenburns":
            effective_engine = "kenburns_fallback"
            is_fallback = True
        k = key_for_shot_motion(sb, shot, kf_path, effective_engine=effective_engine)
        hit = manifest.is_hit("shots", sid, k)
        if hit:
            status, reason = "HIT", "cached"
        elif is_fallback:
            status, reason = "FALLBACK", "GPU_EXECUTOR=kenburns fallback"
        else:
            status, reason = "MISS", "keyframe or motion changed"
        rows.append(PlanRow("shots", sid, k, effective_engine, status, reason))

    # Music — honor cached ACE-Step score first; keep drone fallback under a separate key
    mk_ace = key_for_music(sb, effective_engine="acestep")
    if manifest.is_hit("music", "score", mk_ace):
        rows.append(PlanRow("music", "score", mk_ace, sb["music"]["model"], "HIT", "cached"))
    elif resolved_gpu == "kenburns":
        mk_fb = key_for_music(sb, effective_engine="drone_fallback")
        fb_hit = manifest.is_hit("music", "score", mk_fb)
        rows.append(
            PlanRow(
                "music",
                "score",
                mk_fb,
                "ffmpeg:drone_fallback",
                "HIT" if fb_hit else "FALLBACK",
                "cached fallback" if fb_hit else "GPU_EXECUTOR=kenburns drone fallback",
            )
        )
    else:
        rows.append(PlanRow("music", "score", mk_ace, sb["music"]["model"], "MISS", "new or modified score cues"))

    return rows


def format_plan_table(rows: list[PlanRow]) -> str:
    header = f"{'STAGE':<10} {'ITEM':<8} {'STATUS':<9} {'KEY':<16} {'ENGINE':<28} REASON"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        eng = r.engine if len(r.engine) <= 28 else "..." + r.engine[-25:]
        lines.append(f"{r.stage:<10} {r.item_id:<8} {r.status:<9} {r.cache_key:<16} {eng:<28} {r.reason}")
    hits = sum(1 for r in rows if r.status == "HIT")
    misses = sum(1 for r in rows if r.status == "MISS")
    fallbacks = sum(1 for r in rows if r.status == "FALLBACK")
    lines.append(sep)
    lines.append(f"Summary: {hits} HIT, {misses} MISS, {fallbacks} FALLBACK (total {len(rows)} items)")
    return "\n".join(lines)


def save_plan_artifact(rows: list[PlanRow], run_id: str, base_dir: Path = ROOT_DIR) -> Path:
    out_path = base_dir / "outputs" / "runs" / run_id / "plan.json"
    atomic_write_json(
        out_path,
        {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "items": [asdict(r) for r in rows],
        },
    )
    return out_path
