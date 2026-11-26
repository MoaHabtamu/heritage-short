"""Stage 3: Moving shots via dirty-set Kaggle Wan 2.2 batching + local Ken Burns fallback."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from pipeline.cache import Manifest, key_for_keyframe, key_for_shot_motion, selected_keyframe_path
from pipeline.contract import ROOT_DIR, resolve_motion_params
from pipeline.measure import probe_media
from pipeline.providers.ffmpeg import render_kenburns_clip
from pipeline.providers.kaggle import (
    prepare_job_bundle,
    push_and_poll_kaggle,
    resolve_gpu_executor,
)
from pipeline.runlog import RunLogger, git_sha, merge_external_runs


def _render_local_kenburns_master(
    sb: dict[str, Any],
    shot: dict[str, Any],
    keyframe_path: Path,
    out_mp4: Path,
    cache_key: str,
    effective_engine: str,
    manifest: Manifest,
    logger: RunLogger,
) -> Path:
    t0 = time.perf_counter()
    master_w, master_h = sb["style"]["master"]["size"]
    kb = shot["motion"].get("kenburns") or {"from": [1.0, 0.5, 0.5], "to": [1.08, 0.5, 0.46]}
    if shot["motion"]["mode"] == "still":
        kb = {"from": [1.0, 0.5, 0.5], "to": [1.0, 0.5, 0.5]}

    render_kenburns_clip(
        keyframe_path,
        out_mp4,
        duration_s=float(shot["duration_s"]),
        dst_w=master_w,
        dst_h=master_h,
        fps=int(sb["meta"]["fps"]),
        focus_x=0.5,
        focus_y=0.5,
        kb_from=tuple(kb["from"]),
        kb_to=tuple(kb["to"]),
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    info = probe_media(out_mp4)
    manifest.record(
        "shots",
        shot["id"],
        cache_key,
        engine=effective_engine,
        file_paths=[out_mp4],
        run_id=logger.run_id,
        extra={"duration_s": round(info["duration_s"], 3)},
    )
    logger.log(
        stage="shots",
        shot_id=shot["id"],
        provider="local-ffmpeg",
        model=effective_engine,
        executor="local",
        params={"duration_s": shot["duration_s"], "kenburns": kb, "size": [master_w, master_h]},
        seed=None,
        input_key=cache_key,
        attempt=1,
        status="fallback" if "fallback" in effective_engine else "ok",
        latency_ms=latency_ms,
        cost_usd=0.0,
        list_usd=0.0,
        outputs=[{"path": str(out_mp4)}],
    )
    return out_mp4


def run_shots(
    sb: dict[str, Any],
    manifest: Manifest,
    logger: RunLogger,
    *,
    gpu_executor: str = "auto",
    only_shots: set[str] | None = None,
    force: bool = False,
    offline: bool = False,
    base_dir: Path = ROOT_DIR,
) -> dict[str, Path]:
    """Generate missing moving clips; batch all dirty Wan shots into a single Kaggle push."""
    executor = resolve_gpu_executor(gpu_executor)
    shots_dir = base_dir / "outputs" / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    dirty_wan: list[dict[str, Any]] = []
    dirty_local: list[tuple[dict[str, Any], Path, str, str]] = []
    used_inbox = False

    for shot in sb["shots"]:
        sid = shot["id"]
        if only_shots and sid not in only_shots:
            continue
        expected_kf_key = key_for_keyframe(sb, shot, base_dir=base_dir)
        if not manifest.is_hit("keyframes", sid, expected_kf_key, verify_hash=offline):
            raise RuntimeError(
                f"Shot {sid}: keyframe is missing or stale in manifest (expected key={expected_kf_key}). "
                "Run `make stage STAGE=keyframes` or `make film` first."
            )
        kf_path = selected_keyframe_path(manifest, shot, base_dir=base_dir)
        if kf_path is None:
            raise RuntimeError(f"Shot {sid}: missing keyframe file in manifest. Run keyframes stage first.")

        mode = shot["motion"]["mode"]

        # Always honor an existing cached Wan clip first so clean-clone `OFFLINE=1`
        # without Kaggle credentials reproduces the published film instead of overwriting it.
        if mode == "wan" and not force:
            wan_key = key_for_shot_motion(sb, shot, kf_path, effective_engine="wan")
            if manifest.is_hit("shots", sid, wan_key, verify_hash=offline):
                entry = manifest.get("shots", sid)
                assert entry is not None
                resolved[sid] = base_dir / entry["files"][0]["path"]
                continue
            # In OFFLINE=1 mode, also accept a valid cached kenburns_fallback even if Kaggle creds exist
            if offline:
                fb_key = key_for_shot_motion(sb, shot, kf_path, effective_engine="kenburns_fallback")
                if manifest.is_hit("shots", sid, fb_key, verify_hash=True):
                    entry = manifest.get("shots", sid)
                    assert entry is not None
                    resolved[sid] = base_dir / entry["files"][0]["path"]
                    continue

        if mode == "wan" and executor in ("kaggle", "manual"):
            effective_engine = "wan"
        elif mode == "wan":
            effective_engine = "kenburns_fallback"
        else:
            effective_engine = mode

        ckey = key_for_shot_motion(sb, shot, kf_path, effective_engine=effective_engine)
        if not force and manifest.is_hit("shots", sid, ckey, verify_hash=offline):
            entry = manifest.get("shots", sid)
            assert entry is not None
            resolved[sid] = base_dir / entry["files"][0]["path"]
            continue

        if offline:
            raise RuntimeError(
                f"OFFLINE=1 cache miss for shot {sid} (engine={effective_engine}, key={ckey}). "
                "Run without OFFLINE=1 or populate outputs/shots/."
            )

        if effective_engine == "wan":
            inbox_clip = base_dir / "inbox" / f"{sid}_{ckey}.mp4"
            if inbox_clip.exists() and inbox_clip.stat().st_size > 0:
                dst = shots_dir / f"{sid}_{ckey}.mp4"
                shutil.copy2(inbox_clip, dst)
                info = probe_media(dst)
                manifest.record(
                    "shots",
                    sid,
                    ckey,
                    engine="wan",
                    file_paths=[dst],
                    run_id=logger.run_id,
                    extra={"duration_s": round(info["duration_s"], 3), "source": "inbox"},
                )
                resolved[sid] = dst
                used_inbox = True
                continue

            mparams = resolve_motion_params(sb, shot)
            dirty_wan.append(
                {
                    "shot_id": sid,
                    "cache_key": ckey,
                    "keyframe_path": kf_path,
                    "keyframe_name": f"{sid}_{kf_path.name}",
                    "params": mparams,
                }
            )
        else:
            dirty_local.append((shot, kf_path, ckey, effective_engine))

    if used_inbox:
        inbox_log = base_dir / "inbox" / "gpu_runs.jsonl"
        if inbox_log.exists():
            merge_external_runs(inbox_log, logger.path, base_dir=base_dir)

    # 1. Dispatch dirty Wan shots in ONE Kaggle batch (or prepare manual bundle)
    if dirty_wan:
        cur_sha = git_sha(base_dir)
        input_files: list[Path] = []
        jobs_spec: list[dict[str, Any]] = []
        staging = base_dir / "build" / "_wan_stage"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        for item in dirty_wan:
            staged_kf = staging / item["keyframe_name"]
            # Downscale to Wan input size (e.g. 640x640) before embedding so the pushed script stays compact
            tw, th = int(item["params"]["size"][0]), int(item["params"]["size"][1])
            with Image.open(item["keyframe_path"]) as img:
                img.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS).save(
                    staged_kf, format="JPEG", quality=88, optimize=True
                )
            input_files.append(staged_kf)
            jobs_spec.append(
                {
                    "shot_id": item["shot_id"],
                    "cache_key": item["cache_key"],
                    "keyframe_file": item["keyframe_name"],
                    "output_file": f"{item['shot_id']}_{item['cache_key']}.mp4",
                    "git_sha": cur_sha,
                    **item["params"],
                }
            )

        if executor == "manual":
            bundle_dir = prepare_job_bundle(
                job_name="wan22_batch",
                manifest_payload={"run_id": logger.run_id, "git_sha": cur_sha, "jobs": jobs_spec},
                input_files=input_files,
                worker_script=base_dir / "gpu" / "wan_worker.py",
                base_dir=base_dir,
                strict_username=False,
            )
            raise RuntimeError(
                f"Prepared manual Kaggle Wan bundle at {bundle_dir}. "
                f"Run {bundle_dir / 'wan_worker.py'} on Kaggle T4, copy generated *.mp4 and gpu_runs.jsonl "
                f"into {base_dir / 'inbox'}, then rerun `make film GPU_EXECUTOR=manual` "
                f"(or use `make film GPU_EXECUTOR=kenburns` for local fallback)."
            )

        kaggle_out = base_dir / "build" / f"kaggle_wan22_{logger.run_id}_out"
        t_kg = time.perf_counter()
        recovered_sids: set[str] = set()
        try:
            bundle_dir = prepare_job_bundle(
                job_name="wan22_batch",
                manifest_payload={"run_id": logger.run_id, "git_sha": cur_sha, "jobs": jobs_spec},
                input_files=input_files,
                worker_script=base_dir / "gpu" / "wan_worker.py",
                base_dir=base_dir,
                strict_username=True,
            )
            push_and_poll_kaggle(bundle_dir, kaggle_out, runs_path=logger.path, base_dir=base_dir)
            for item in dirty_wan:
                sid = item["shot_id"]
                ckey = item["cache_key"]
                produced = kaggle_out / f"{sid}_{ckey}.mp4"
                if produced.exists() and produced.stat().st_size > 0:
                    dst = shots_dir / produced.name
                    shutil.copy2(produced, dst)
                    info = probe_media(dst)
                    manifest.record(
                        "shots",
                        sid,
                        ckey,
                        engine="wan",
                        file_paths=[dst],
                        run_id=logger.run_id,
                        extra={"duration_s": round(info["duration_s"], 3), "source": "kaggle"},
                    )
                    resolved[sid] = dst
                    recovered_sids.add(sid)
                else:
                    shot_obj = next(s for s in sb["shots"] if s["id"] == sid)
                    fb_key = key_for_shot_motion(sb, shot_obj, item["keyframe_path"], effective_engine="kenburns_fallback")
                    dirty_local.append((shot_obj, item["keyframe_path"], fb_key, "kenburns_fallback"))
        except Exception as exc:
            wall_ms = int((time.perf_counter() - t_kg) * 1000)
            remaining = [i for i in dirty_wan if i["shot_id"] not in recovered_sids]
            logger.log(
                stage="shots",
                shot_id=",".join(i["shot_id"] for i in remaining),
                provider="kaggle",
                model=sb["defaults"]["motion"]["model"],
                executor="kaggle",
                params={"batch_size": len(remaining)},
                seed=None,
                input_key="wan-batch",
                attempt=1,
                status="kaggle_error_fallback",
                latency_ms=wall_ms,
                error=str(exc),
            )
            print(
                f"[shots] WARNING: Kaggle Wan batch failed ({exc}); falling back remaining shots to local Ken Burns.",
                file=sys.stderr,
            )
            for item in remaining:
                shot_obj = next(s for s in sb["shots"] if s["id"] == item["shot_id"])
                fb_key = key_for_shot_motion(sb, shot_obj, item["keyframe_path"], effective_engine="kenburns_fallback")
                dirty_local.append((shot_obj, item["keyframe_path"], fb_key, "kenburns_fallback"))

    # 2. Render local Ken Burns / still shots
    for shot, kf_path, ckey, eff_engine in dirty_local:
        out_mp4 = shots_dir / f"{shot['id']}_{ckey}.mp4"
        resolved[shot["id"]] = _render_local_kenburns_master(
            sb, shot, kf_path, out_mp4, ckey, eff_engine, manifest, logger
        )

    return resolved
