"""Stage 2: Character reference sheet and keyframe generation (Cloudflare FLUX.2 klein-4B)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.cache import Manifest, canonical_hash, file_sha256, key_for_keyframe
from pipeline.contract import ROOT_DIR, resolve_keyframe_prompt, resolve_ref_paths
from pipeline.costs import estimate_list_usd
from pipeline.measure import check_image_valid, compute_image_similarity
from pipeline.providers.cloudflare import FLUX1_SCHNELL, FLUX2_KLEIN_4B, generate_image
from pipeline.runlog import RunLogger


def generate_character_sheets(
    sb: dict[str, Any],
    logger: RunLogger,
    *,
    candidates: int = 4,
    base_dir: Path = ROOT_DIR,
) -> list[Path]:
    """Generate candidate character reference sheets before generating any story keyframes."""
    refs_dir = base_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    width, height = sb["style"]["master"]["size"]
    model = sb["defaults"]["keyframe"]["model"]

    for ch in sb["characters"]:
        if not ch.get("ref_sheet_prompt"):
            continue
        cid = ch["id"]
        base_seed = int(ch.get("ref_seed", 4200))
        prompt = ch["ref_sheet_prompt"]
        full_prompt = f"{prompt}. {sb['style']['block']}"
        for idx in range(candidates):
            seed = base_seed + idx
            out_path = refs_dir / f"{cid}_cand_{idx}_s{seed}.jpg"
            if out_path.exists() and out_path.stat().st_size > 0:
                created.append(out_path)
                continue
            last_err: Exception | None = None
            # Cloudflare FLUX.2 klein-4B has stochastic false-positive code:3030 output flags on portraits;
            # retry across distinct seeds before falling back to FLUX.1 schnell.
            for attempt_idx, try_seed in enumerate((seed, seed + 17, seed + 53, seed + 101, seed + 211), start=1):
                try:
                    meta = generate_image(
                        full_prompt,
                        out_path,
                        model=model,
                        width=width,
                        height=height,
                        steps=sb["defaults"]["keyframe"].get("steps", 4),
                        seed=try_seed,
                        negative_prompt=sb["style"].get("negative", ""),
                    )
                    ok, stats = check_image_valid(out_path)
                    logger.log(
                        stage="ref_sheet",
                        shot_id=cid,
                        provider="cloudflare",
                        model=meta["model"],
                        executor="api",
                        params={"width": width, "height": height, "candidate": idx},
                        seed=try_seed,
                        input_key=canonical_hash({"character": cid, "prompt": full_prompt, "seed": try_seed}),
                        attempt=attempt_idx,
                        status="ok" if ok else "invalid_image",
                        latency_ms=meta["latency_ms"],
                        units=meta["units"],
                        list_usd=estimate_list_usd("cloudflare", meta["model"], meta["units"]),
                        outputs=[{"path": str(out_path)}],
                        extra={"image_stats": stats},
                    )
                    created.append(out_path)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    logger.log(
                        stage="ref_sheet",
                        shot_id=cid,
                        provider="cloudflare",
                        model=model,
                        executor="api",
                        params={"width": width, "height": height, "candidate": idx},
                        seed=try_seed,
                        input_key=canonical_hash({"character": cid, "prompt": full_prompt, "seed": try_seed}),
                        attempt=attempt_idx,
                        status="error",
                        latency_ms=0,
                        error=str(exc),
                    )
                    if "3030" not in str(exc):
                        break
            if last_err is not None:
                # Non-fatal if we already have other candidates for this character
                continue
    return created


def _generate_with_fallback_ladder(
    prompt: str,
    out_path: Path,
    *,
    primary_model: str,
    fallback_model: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    ref_images: list[Path],
    negative_prompt: str,
    logger: RunLogger,
    shot_id: str,
    cache_key: str,
) -> tuple[str, dict[str, Any]]:
    """Ladder: klein-4B + ref (2 seeds) -> klein-4B text-only (2 seeds) -> FLUX.1 schnell text-only."""
    ladder: list[tuple[str, list[Path], str, int]] = []
    if ref_images:
        ladder.append((primary_model, ref_images, "ref_conditioned", seed))
        ladder.append((primary_model, ref_images, "ref_conditioned_reseed", seed + 37))
    ladder.append((primary_model, [], "text_only", seed))
    ladder.append((primary_model, [], "text_only_reseed", seed + 73))
    if fallback_model and fallback_model != primary_model:
        ladder.append((fallback_model, [], "fallback_model", seed))

    last_exc: Exception | None = None
    for idx, (model_id, refs, mode_label, try_seed) in enumerate(ladder, start=1):
        def _on_retry(attempt: int, exc: Exception, sleep_s: float, _m=model_id, _ml=mode_label, _nr=len(refs), _s=try_seed) -> None:
            logger.log(
                stage="keyframes",
                shot_id=shot_id,
                provider="cloudflare",
                model=_m,
                executor="api",
                params={"width": width, "height": height, "steps": steps, "n_refs": _nr, "mode": _ml, "retry_sleep_s": round(sleep_s, 1)},
                seed=_s,
                input_key=cache_key,
                attempt=attempt,
                status="retry",
                latency_ms=0,
                error=str(exc),
            )

        try:
            meta = generate_image(
                prompt,
                out_path,
                model=model_id,
                width=width,
                height=height,
                steps=steps,
                seed=try_seed,
                ref_images=refs,
                negative_prompt=negative_prompt,
                on_retry=_on_retry,
            )
            ok, stats = check_image_valid(out_path)
            if not ok:
                raise RuntimeError(f"Generated image failed validity check: {stats}")
            logged_seed = try_seed if "flux-2-klein" in model_id else None
            logger.log(
                stage="keyframes",
                shot_id=shot_id,
                provider="cloudflare",
                model=model_id,
                executor="api",
                params={
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "n_refs": len(refs),
                    "mode": mode_label,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "ref_hashes": [{"name": p.name, "sha256": file_sha256(p)[:12]} for p in refs],
                },
                seed=logged_seed,
                input_key=cache_key,
                attempt=idx,
                status="ok",
                latency_ms=meta["latency_ms"],
                units=meta["units"],
                list_usd=estimate_list_usd("cloudflare", model_id, meta["units"]),
                outputs=[{"path": str(out_path)}],
                extra={"image_stats": stats},
            )
            return f"{model_id}:{mode_label}", meta
        except Exception as exc:
            last_exc = exc
            logged_seed = try_seed if "flux-2-klein" in model_id else None
            logger.log(
                stage="keyframes",
                shot_id=shot_id,
                provider="cloudflare",
                model=model_id,
                executor="api",
                params={
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "n_refs": len(refs),
                    "mode": mode_label,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "ref_hashes": [{"name": p.name, "sha256": file_sha256(p)[:12]} for p in refs],
                },
                seed=logged_seed,
                input_key=cache_key,
                attempt=idx,
                status="error",
                latency_ms=0,
                error=str(exc),
            )
    assert last_exc is not None
    raise last_exc


def run_keyframes(
    sb: dict[str, Any],
    manifest: Manifest,
    logger: RunLogger,
    *,
    only_shots: set[str] | None = None,
    force: bool = False,
    offline: bool = False,
    base_dir: Path = ROOT_DIR,
) -> dict[str, Path]:
    """Generate candidate keyframes for each dirty shot and record selected path in manifest."""
    width, height = sb["style"]["master"]["size"]
    kf_defaults = sb["defaults"]["keyframe"]
    num_candidates = int(kf_defaults["candidates"])
    steps = int(kf_defaults.get("steps", 4))
    fallback_model = kf_defaults.get("fallback_model", FLUX1_SCHNELL)
    resolved: dict[str, Path] = {}

    for shot in sb["shots"]:
        sid = shot["id"]
        if only_shots and sid not in only_shots:
            continue
        ckey = key_for_keyframe(sb, shot, base_dir=base_dir)
        if not force and manifest.is_hit("keyframes", sid, ckey, verify_hash=offline):
            entry = manifest.get("keyframes", sid)
            assert entry is not None
            sel = min(int(shot["keyframe"]["selected"]), len(entry["files"]) - 1)
            resolved[sid] = base_dir / entry["files"][sel]["path"]
            continue
        if offline:
            raise RuntimeError(f"OFFLINE=1 cache miss for keyframes:{sid} (key={ckey})")

        shot_dir = base_dir / "outputs" / "keyframes" / sid
        shot_dir.mkdir(parents=True, exist_ok=True)
        prompt = resolve_keyframe_prompt(sb, shot)
        refs = resolve_ref_paths(sb, shot, base_dir=base_dir)
        primary_model = shot["keyframe"].get("model") or kf_defaults["model"] or FLUX2_KLEIN_4B
        base_seed = int(shot["keyframe"]["seed"])

        cand_paths: list[Path] = []
        cand_engines: list[str] = []
        similarities: list[dict[str, Any]] = []
        for cidx in range(num_candidates):
            out_path = shot_dir / f"{ckey}_c{cidx}.jpg"
            engine_used, _ = _generate_with_fallback_ladder(
                prompt,
                out_path,
                primary_model=primary_model,
                fallback_model=fallback_model,
                width=width,
                height=height,
                steps=steps,
                seed=base_seed + cidx,
                ref_images=refs,
                negative_prompt=sb["style"].get("negative", ""),
                logger=logger,
                shot_id=sid,
                cache_key=ckey,
            )
            cand_paths.append(out_path)
            cand_engines.append(engine_used)
            if refs:
                similarities.append(compute_image_similarity(out_path, refs[0]))

        sel = min(int(shot["keyframe"]["selected"]), len(cand_paths) - 1)
        manifest.record(
            "keyframes",
            sid,
            ckey,
            engine=cand_engines[sel],
            file_paths=cand_paths,
            run_id=logger.run_id,
            extra={
                "candidate_engines": cand_engines,
                **({"similarities_vs_ref0": similarities} if similarities else {}),
            },
        )
        resolved[sid] = cand_paths[sel]

    return resolved
