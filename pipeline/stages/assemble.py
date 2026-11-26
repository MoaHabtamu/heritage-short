"""Stage 5: Radio cut and final dual-aspect (9:16 + 16:9) film assembly."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from pipeline.cache import (
    Manifest,
    canonical_hash,
    file_sha256,
    key_for_keyframe,
    key_for_narration,
    key_for_shot_motion,
    selected_keyframe_path,
)
from pipeline.contract import ROOT_DIR
from pipeline.measure import probe_media
from pipeline.providers.ffmpeg import (
    assemble_final_export,
    build_ass_subtitles,
    generate_drone_placeholder,
    mix_and_master_audio,
    render_end_card_video,
    render_radio_cut,
    render_video_segment,
)
from pipeline.runlog import RunLogger


def _detect_media_anomalies(mp4_path: Path, end_card_start_s: float) -> dict[str, Any]:
    """Run deterministic FFmpeg freezedetect and silencedetect QC on an exported MP4."""
    freeze_proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(mp4_path),
            "-vf",
            "freezedetect=n=-60dB:d=1.0",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if freeze_proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg freezedetect failed on {mp4_path} (exit {freeze_proc.returncode}): "
            f"{freeze_proc.stderr.strip()[-400:]}"
        )
    freezes: list[dict[str, float]] = []
    cur_start: float | None = None
    for ln in freeze_proc.stderr.splitlines():
        m_st = re.search(r"freeze_start:\s*([0-9.]+)", ln)
        if m_st:
            cur_start = float(m_st.group(1))
        m_dur = re.search(r"freeze_duration:\s*([0-9.]+)", ln)
        if m_dur and cur_start is not None:
            freezes.append({"start_s": round(cur_start, 2), "duration_s": round(float(m_dur.group(1)), 2)})
            cur_start = None
    narrative_freeze_s = round(
        sum(f["duration_s"] for f in freezes if f["start_s"] < end_card_start_s - 0.1), 2
    )

    sil_proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(mp4_path),
            "-af",
            "silencedetect=n=-50dB:d=1.5",
            "-vn",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if sil_proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg silencedetect failed on {mp4_path} (exit {sil_proc.returncode}): "
            f"{sil_proc.stderr.strip()[-400:]}"
        )
    silences = [round(float(x), 2) for x in re.findall(r"silence_duration:\s*([0-9.]+)", sil_proc.stderr)]

    stream_proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt,color_range,color_space",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
    )
    if stream_proc.returncode != 0 or not stream_proc.stdout.strip():
        raise RuntimeError(
            f"ffprobe video stream inspection failed on {mp4_path} (exit {stream_proc.returncode}): "
            f"{stream_proc.stderr.strip()[-400:]}"
        )
    streams = json.loads(stream_proc.stdout).get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe returned no video stream for {mp4_path}")
    vstream: dict[str, Any] = streams[0]

    return {
        "narrative_freeze_s": narrative_freeze_s,
        "all_freezes": freezes,
        "silence_events": len(silences),
        "silence_total_s": round(sum(silences), 2),
        "pix_fmt": vstream.get("pix_fmt"),
        "color_range": vstream.get("color_range"),
        "color_space": vstream.get("color_space"),
    }


QC_THRESHOLDS: dict[str, Any] = {
    "duration_min_s": 60.0,
    "duration_max_s": 90.0,
    "max_true_peak_db": -1.0,
    "lufs_min": -16.5,
    "lufs_max": -12.0,
    "max_narrative_freeze_s": 0.0,
    "max_silence_events": 0,
    "required_pix_fmt": "yuv420p",
}


def evaluate_qc_gates(
    exports_report: dict[str, Any],
    *,
    enforce_bounds: bool = True,
) -> tuple[bool, list[str]]:
    """Evaluate hard post-render QC thresholds across all exported MP4s."""
    failures: list[str] = []
    for aspect_id, rep in sorted(exports_report.items()):
        dur = float(rep.get("duration_s", 0.0))
        if enforce_bounds and not (QC_THRESHOLDS["duration_min_s"] <= dur <= QC_THRESHOLDS["duration_max_s"]):
            failures.append(f"{aspect_id}: duration_s={dur:.2f} outside [60.0, 90.0]")
        tp = float(rep.get("aac_true_peak_db", 0.0))
        if tp > QC_THRESHOLDS["max_true_peak_db"]:
            failures.append(f"{aspect_id}: aac_true_peak_db={tp:.2f} exceeds {QC_THRESHOLDS['max_true_peak_db']:.1f} dBTP")
        lufs = float(rep.get("aac_lufs", -99.0))
        if not (QC_THRESHOLDS["lufs_min"] <= lufs <= QC_THRESHOLDS["lufs_max"]):
            failures.append(f"{aspect_id}: aac_lufs={lufs:.2f} outside [{QC_THRESHOLDS['lufs_min']}, {QC_THRESHOLDS['lufs_max']}]")
        freeze_s = float(rep.get("narrative_freeze_s", 0.0))
        if freeze_s > QC_THRESHOLDS["max_narrative_freeze_s"]:
            failures.append(f"{aspect_id}: narrative_freeze_s={freeze_s:.2f} > 0.0")
        sil = int(rep.get("silence_events", 0))
        if sil > QC_THRESHOLDS["max_silence_events"]:
            failures.append(f"{aspect_id}: silence_events={sil} > 0")
        pix_fmt = rep.get("pix_fmt")
        if pix_fmt != QC_THRESHOLDS["required_pix_fmt"]:
            failures.append(f"{aspect_id}: pix_fmt={pix_fmt!r} != {QC_THRESHOLDS['required_pix_fmt']!r}")
    return len(failures) == 0, failures


def _compute_timeline(
    sb: dict[str, Any],
    manifest: Manifest,
    base_dir: Path,
    *,
    require_narration: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Build exact shot timeline using verified current narration WAV durations."""
    pre_default = float(sb["defaults"]["narration"].get("pre_pad_s", 0.35))
    post_default = float(sb["defaults"]["narration"].get("post_pad_s", 0.45))

    cursor = 0.0
    timings: list[dict[str, Any]] = []
    for shot in sb["shots"]:
        sid = shot["id"]
        narr = shot["narration"]
        lead_in = float(narr.get("lead_in_s", pre_default))
        wav_path: Path | None = None
        wav_dur = 0.0
        if narr["text"].strip():
            ckey = key_for_narration(sb, shot)
            if manifest.is_hit("narration", sid, ckey):
                entry = manifest.get("narration", sid)
                assert entry is not None
                p = base_dir / entry["files"][0]["path"]
                if p.exists():
                    wav_path = p
                    wav_dur = probe_media(p)["duration_s"]
            if require_narration and wav_path is None:
                raise RuntimeError(
                    f"Missing or stale cached narration WAV for {sid} (expected key={ckey}). "
                    "Run `make stage STAGE=narration` or `make film` before assembling."
                )

        slot_dur = max(float(shot["duration_s"]), (lead_in + wav_dur + post_default) if wav_dur > 0 else 0.0)
        timings.append(
            {
                "shot": shot,
                "shot_id": sid,
                "start_s": cursor,
                "duration_s": slot_dur,
                "speech_start_s": cursor + lead_in,
                "speech_dur_s": wav_dur if wav_dur > 0 else max(1.0, slot_dur - lead_in - 0.3),
                "wav_path": wav_path,
                "subtitle_en": narr.get("subtitle_en", ""),
            }
        )
        cursor += slot_dur

    total_duration_s = cursor + float(sb["end_card"]["duration_s"])
    return timings, total_duration_s


def _actual_models_comment(sb: dict[str, Any], manifest: Manifest) -> str:
    """Derive MP4 metadata credits from the engines that actually produced the final assets."""
    kf_engines = sorted({(manifest.get("keyframes", s["id"]) or {}).get("engine", sb["defaults"]["keyframe"]["model"]) for s in sb["shots"]})
    shot_engines = sorted({(manifest.get("shots", s["id"]) or {}).get("engine", s["motion"]["mode"]) for s in sb["shots"]})
    narr_engines = sorted({(manifest.get("narration", s["id"]) or {}).get("engine", sb["defaults"]["narration"]["model"]) for s in sb["shots"] if s["narration"]["text"].strip()})
    music_engine = (manifest.get("music", "score") or {}).get("engine", sb["music"]["model"])
    return (
        f"AI-Generated Short | Keyframes: {', '.join(kf_engines)} | "
        f"Motion: {', '.join(shot_engines)} | "
        f"Music: {music_engine} | Narration: {', '.join(narr_engines) or 'none'}"
    )


def _actual_end_card_lines(sb: dict[str, Any], manifest: Manifest) -> list[str]:
    """Ensure the visible AI end card credits only engines that actually produced the final assets."""
    lines = list(sb["end_card"]["lines"])
    kf_engines = {(manifest.get("keyframes", s["id"]) or {}).get("engine", "") for s in sb["shots"]}
    shot_engines = {(manifest.get("shots", s["id"]) or {}).get("engine", "") for s in sb["shots"]}
    music_engine = (manifest.get("music", "score") or {}).get("engine", "")

    credits: list[str] = ["Gemini TTS"]
    if any("schnell" in e for e in kf_engines) and any("klein" in e for e in kf_engines):
        credits.append("FLUX.2 klein + FLUX.1 schnell")
    elif any("schnell" in e for e in kf_engines):
        credits.append("FLUX.1 schnell")
    else:
        credits.append("FLUX.2 klein")

    if "wan" in shot_engines:
        credits.append("Wan 2.2 + FFmpeg")
    else:
        credits.append("FFmpeg Ken Burns")

    if "drone_fallback" in music_engine:
        credits.append("FFmpeg Ambient Pad")
    else:
        credits.append("ACE-Step 1.5")

    credit_line = " · ".join(credits)
    # Replace the last line if it is a model-credit line (contains '·')
    if lines and "·" in lines[-1]:
        lines[-1] = credit_line
    return lines


def run_radio_cut(
    sb: dict[str, Any],
    manifest: Manifest,
    *,
    base_dir: Path = ROOT_DIR,
) -> dict[str, Any]:
    """Assemble audio-only prototype (narration + ambient pad on black + subtitles) for User Test #1."""
    timings, total_s = _compute_timeline(sb, manifest, base_dir)
    out_dir = base_dir / "outputs" / "film"
    out_dir.mkdir(parents=True, exist_ok=True)

    pad_wav = base_dir / "outputs" / "tmp" / "radio_placeholder_music.wav"
    generate_drone_placeholder(pad_wav, duration_s=total_s + 2.0)

    master_wav = base_dir / "outputs" / "tmp" / "radio_master.wav"
    mix_stats = mix_and_master_audio(timings, pad_wav, total_s, sb["mix"], master_wav)

    ass_path = base_dir / "outputs" / "subtitles" / "radio_v916.ass"
    build_ass_subtitles(sb, timings, "v916", 1080, 1920, ass_path)

    out_mp4 = out_dir / "radio_cut_9x16.mp4"
    probe = render_radio_cut(
        master_wav,
        ass_path,
        out_mp4,
        duration_s=total_s,
        width=1080,
        height=1920,
        fps=int(sb["meta"]["fps"]),
    )
    per_shot = [
        {
            "shot_id": t["shot_id"],
            "planned_s": float(t["shot"]["duration_s"]),
            "actual_slot_s": round(t["duration_s"], 2),
            "speech_s": round(t["speech_dur_s"], 2),
        }
        for t in timings
    ]
    return {
        "path": str(out_mp4),
        "duration_s": round(probe["duration_s"], 2),
        "within_60_90_bounds": 60.0 <= total_s <= 90.0,
        "shots": per_shot,
        "mix": mix_stats,
    }


def run_assemble(
    sb: dict[str, Any],
    manifest: Manifest,
    music_wav: Path,
    *,
    run_id: str,
    logger: RunLogger | None = None,
    base_dir: Path = ROOT_DIR,
    enforce_bounds: bool = True,
    verify_inputs: bool = True,
    enforce_qc: bool = True,
) -> dict[str, Any]:
    """Build cached per-aspect shot segments, master audio, subtitles, end card, QC report, and both MP4s."""
    t_start = time.perf_counter()
    timings, total_s = _compute_timeline(sb, manifest, base_dir, require_narration=verify_inputs)
    if enforce_bounds and not (60.0 <= total_s <= 90.0):
        stretched = [
            f"{t['shot_id']} ({t['duration_s']:.1f}s vs planned {t['shot']['duration_s']}s)"
            for t in timings
            if t["duration_s"] > float(t["shot"]["duration_s"]) + 0.05
        ]
        raise RuntimeError(
            f"Assembled runtime {total_s:.2f}s violates the hard 60-90s constraint. "
            f"Stretched shots: {', '.join(stretched) or 'none'}. Trim narration or shot durations."
        )

    # Verify both keyframe and shot manifest entries match current storyboard (prevent stale assembly)
    if verify_inputs:
        for item in timings:
            shot = item["shot"]
            sid = item["shot_id"]
            expected_kf_key = key_for_keyframe(sb, shot, base_dir=base_dir)
            if not manifest.is_hit("keyframes", sid, expected_kf_key):
                kf_entry = manifest.get("keyframes", sid) or {}
                raise RuntimeError(
                    f"Missing or stale keyframe for {sid} in manifest (have key={kf_entry.get('cache_key')}, "
                    f"expected key={expected_kf_key}). Run `make stage STAGE=keyframes` and "
                    "`make stage STAGE=shots` or `make film` before assembling."
                )
            shot_entry = manifest.get("shots", sid)
            if not shot_entry or not shot_entry.get("files"):
                raise RuntimeError(f"Missing rendered shot clip for {sid} in manifest")
            kf_path = selected_keyframe_path(manifest, shot, base_dir=base_dir)
            if kf_path is None:
                raise RuntimeError(f"Missing selected keyframe for {sid} in manifest")
            eff_engine = str(shot_entry.get("engine") or shot["motion"]["mode"])
            expected_shot_key = key_for_shot_motion(sb, shot, kf_path, effective_engine=eff_engine)
            if not manifest.is_hit("shots", sid, expected_shot_key):
                raise RuntimeError(
                    f"Stale shot clip for {sid} in manifest (have key={shot_entry.get('cache_key')}, "
                    f"expected key={expected_shot_key} for engine={eff_engine}). "
                    "Run `make stage STAGE=shots` or `make film` before assembling."
                )

    # 1. Master audio once (shared identically by both aspect ratios)
    master_wav = base_dir / "outputs" / "tmp" / "final_master_48k.wav"
    mix_stats = mix_and_master_audio(
        timings,
        music_wav,
        total_s,
        sb["mix"],
        master_wav,
        cues=sb["music"].get("cues"),
    )

    exports_report: dict[str, Any] = {}
    models_used = _actual_models_comment(sb, manifest)
    fps = int(sb["meta"]["fps"])

    for exp in sb["exports"]:
        aspect_id = exp["id"]
        dst_w, dst_h = int(exp["size"][0]), int(exp["size"][1])
        seg_dir = base_dir / "outputs" / "segments" / aspect_id
        seg_dir.mkdir(parents=True, exist_ok=True)

        segment_paths: list[Path] = []
        for item in timings:
            shot = item["shot"]
            sid = item["shot_id"]
            shot_entry = manifest.get("shots", sid)
            if not shot_entry or not shot_entry.get("files"):
                raise RuntimeError(f"Missing rendered shot clip for {sid} in manifest")
            src_clip = base_dir / shot_entry["files"][0]["path"]
            is_wan = shot_entry.get("engine") == "wan"
            framing = shot["framing"][aspect_id]
            # Only apply Wan edge trims to actual Wan clips, never to Ken Burns clips
            trim_s = float(shot["motion"].get("trim_start_s", 0.0)) if is_wan else 0.0
            trim_e = float(shot["motion"].get("trim_end_s", 0.0)) if is_wan else 0.0
            transition_in = str(shot.get("transition_in", "cut"))

            seg_key = canonical_hash(
                {
                    "v": 3,
                    "src_sha": file_sha256(src_clip),
                    "aspect": aspect_id,
                    "size": [dst_w, dst_h],
                    "duration_s": round(item["duration_s"], 3),
                    "fps": fps,
                    "framing": framing,
                    "trim": [trim_s, trim_e],
                    "is_wan": is_wan,
                    "transition_in": transition_in,
                }
            )
            seg_mp4 = seg_dir / f"{sid}_{seg_key}.mp4"
            if not seg_mp4.exists() or seg_mp4.stat().st_size == 0:
                render_video_segment(
                    src_clip,
                    seg_mp4,
                    duration_s=item["duration_s"],
                    dst_w=dst_w,
                    dst_h=dst_h,
                    fps=fps,
                    focus_x=float(framing["focus_x"]),
                    focus_y=float(framing["focus_y"]),
                    trim_start_s=trim_s,
                    trim_end_s=trim_e,
                    is_wan=is_wan,
                    transition_in=transition_in,
                )
            segment_paths.append(seg_mp4)

        # Deterministic Pillow + FFmpeg AI disclosure end card (reflecting actual engines used)
        ec = sb["end_card"]
        ec_lines = _actual_end_card_lines(sb, manifest)
        ec_key = canonical_hash({"v": 3, "lines": ec_lines, "dur": ec["duration_s"], "size": [dst_w, dst_h], "fps": fps})
        ec_mp4 = seg_dir / f"end_card_{ec_key}.mp4"
        if not ec_mp4.exists():
            render_end_card_video(
                ec_mp4,
                lines=ec_lines,
                duration_s=float(ec["duration_s"]),
                dst_w=dst_w,
                dst_h=dst_h,
                fps=fps,
            )
        segment_paths.append(ec_mp4)

        ass_path = base_dir / "outputs" / "subtitles" / f"{aspect_id}.ass"
        build_ass_subtitles(sb, timings, aspect_id, dst_w, dst_h, ass_path)

        out_name = "heritage_9x16.mp4" if aspect_id == "v916" else "heritage_16x9.mp4"
        out_mp4 = base_dir / "outputs" / "film" / out_name
        result = assemble_final_export(
            segment_paths,
            master_wav,
            ass_path,
            out_mp4,
            metadata_comment=models_used,
        )
        manifest.record(
            "assemble",
            aspect_id,
            canonical_hash(
                {
                    "segments": [p.name for p in segment_paths],
                    "ass": file_sha256(ass_path),
                    "audio": file_sha256(master_wav),
                }
            ),
            engine="ffmpeg",
            file_paths=[out_mp4],
            run_id=run_id,
            extra={
                "duration_s": round(result["probe"]["duration_s"], 2),
                "lufs": round(result["aac_loudness"]["input_i"], 2),
                "true_peak_db": round(result["aac_loudness"]["input_tp"], 2),
            },
        )
        end_card_start_s = total_s - float(ec["duration_s"])
        qc_anomalies = _detect_media_anomalies(out_mp4, end_card_start_s=end_card_start_s)
        exports_report[aspect_id] = {
            "path": str(out_mp4.relative_to(base_dir)) if out_mp4.is_relative_to(base_dir) else str(out_mp4),
            "sha256": file_sha256(out_mp4),
            "duration_s": round(result["probe"]["duration_s"], 2),
            "size": f"{result['probe']['width']}x{result['probe']['height']}",
            "aac_lufs": round(result["aac_loudness"]["input_i"], 2),
            "aac_true_peak_db": round(result["aac_loudness"]["input_tp"], 2),
            "aac_lra": round(result["aac_loudness"]["input_lra"], 2),
            **qc_anomalies,
        }

    wall_ms = int((time.perf_counter() - t_start) * 1000)
    qc_passed, qc_failures = evaluate_qc_gates(exports_report, enforce_bounds=enforce_bounds)
    qc_payload = {
        "run_id": run_id,
        "storyboard_revision": sb["meta"].get("revision"),
        "target_duration_s": sb["meta"].get("target_duration_s"),
        "models_comment": models_used,
        "assemble_wall_ms": wall_ms,
        "qc_passed": qc_passed,
        "qc_thresholds": QC_THRESHOLDS,
        "qc_failures": qc_failures,
        "mix": mix_stats,
        "exports": exports_report,
    }
    qc_path = base_dir / "outputs" / "film" / "qc_report.json"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps(qc_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if logger is not None:
        logger.log(
            stage="assemble",
            shot_id="film",
            provider="local-ffmpeg",
            model="ffmpeg:assemble_dual_aspect",
            executor="local",
            params={"exports": sorted(exports_report.keys()), "fps": fps},
            seed=None,
            input_key=canonical_hash(
                {k: v["sha256"] for k, v in sorted(exports_report.items())}
            ),
            attempt=1,
            status="ok" if qc_passed else "qc_failed",
            error="; ".join(qc_failures) if qc_failures else None,
            latency_ms=wall_ms,
            cost_usd=0.0,
            list_usd=0.0,
            outputs=[{"path": v["path"]} for v in exports_report.values()] + [{"path": str(qc_path)}],
            extra={
                "qc_passed": qc_passed,
                "qc_summary": {
                    k: {
                        "duration_s": v["duration_s"],
                        "aac_lufs": v["aac_lufs"],
                        "aac_true_peak_db": v["aac_true_peak_db"],
                        "narrative_freeze_s": v["narrative_freeze_s"],
                        "silence_events": v["silence_events"],
                    }
                    for k, v in exports_report.items()
                },
            },
        )

    if enforce_qc and not qc_passed:
        raise RuntimeError(
            "Hard post-render QC gate failed (details persisted to outputs/film/qc_report.json):\n"
            + "\n".join(f"  - {f}" for f in qc_failures)
        )

    return {"mix": mix_stats, "exports": exports_report, "qc_report": str(qc_path), "qc_passed": qc_passed}
