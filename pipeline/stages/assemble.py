"""Stage 5: Radio cut and final dual-aspect (9:16 + 16:9) film assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.cache import Manifest, canonical_hash, file_sha256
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


def _compute_timeline(
    sb: dict[str, Any],
    manifest: Manifest,
    base_dir: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Build exact shot timeline using measured WAV durations when available."""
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
        entry = manifest.get("narration", sid)
        if entry and entry.get("files"):
            p = base_dir / entry["files"][0]["path"]
            if p.exists():
                wav_path = p
                wav_dur = probe_media(p)["duration_s"]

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
    return {"path": str(out_mp4), "duration_s": round(probe["duration_s"], 2), "mix": mix_stats}


def run_assemble(
    sb: dict[str, Any],
    manifest: Manifest,
    music_wav: Path,
    *,
    run_id: str,
    base_dir: Path = ROOT_DIR,
) -> dict[str, Any]:
    """Build cached per-aspect shot segments, master audio, subtitles, end card, and both MP4s."""
    timings, total_s = _compute_timeline(sb, manifest, base_dir)

    # 1. Master audio once (shared identically by both aspect ratios)
    master_wav = base_dir / "outputs" / "tmp" / "final_master_48k.wav"
    mix_stats = mix_and_master_audio(timings, music_wav, total_s, sb["mix"], master_wav)

    exports_report: dict[str, Any] = {}
    models_used = (
        f"AI-Generated Short | Keyframes: {sb['defaults']['keyframe']['model']} | "
        f"Video: {sb['defaults']['motion']['model']} + FFmpeg | "
        f"Music: {sb['music']['model']} | Narration: {sb['defaults']['narration']['model']}"
    )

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
            framing = shot["framing"][aspect_id]
            trim_s = float(shot["motion"].get("trim_start_s", 0.0))
            trim_e = float(shot["motion"].get("trim_end_s", 0.0))

            seg_key = canonical_hash(
                {
                    "src_sha": file_sha256(src_clip),
                    "aspect": aspect_id,
                    "size": [dst_w, dst_h],
                    "duration_s": round(item["duration_s"], 3),
                    "fps": sb["meta"]["fps"],
                    "framing": framing,
                    "trim": [trim_s, trim_e],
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
                    fps=int(sb["meta"]["fps"]),
                    focus_x=float(framing["focus_x"]),
                    focus_y=float(framing["focus_y"]),
                    trim_start_s=trim_s,
                    trim_end_s=trim_e,
                )
            segment_paths.append(seg_mp4)

        # Deterministic Pillow + FFmpeg AI disclosure end card
        ec = sb["end_card"]
        ec_key = canonical_hash({"lines": ec["lines"], "dur": ec["duration_s"], "size": [dst_w, dst_h]})
        ec_mp4 = seg_dir / f"end_card_{ec_key}.mp4"
        if not ec_mp4.exists():
            render_end_card_video(
                ec_mp4,
                lines=ec["lines"],
                duration_s=float(ec["duration_s"]),
                dst_w=dst_w,
                dst_h=dst_h,
                fps=int(sb["meta"]["fps"]),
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
            canonical_hash({"segments": [p.name for p in segment_paths], "ass": file_sha256(ass_path)}),
            engine="ffmpeg",
            file_paths=[out_mp4],
            run_id=run_id,
            extra={
                "duration_s": round(result["probe"]["duration_s"], 2),
                "lufs": round(result["aac_loudness"]["input_i"], 2),
                "true_peak_db": round(result["aac_loudness"]["input_tp"], 2),
            },
        )
        exports_report[aspect_id] = {
            "path": str(out_mp4),
            "duration_s": round(result["probe"]["duration_s"], 2),
            "size": f"{result['probe']['width']}x{result['probe']['height']}",
            "aac_lufs": round(result["aac_loudness"]["input_i"], 2),
            "aac_true_peak_db": round(result["aac_loudness"]["input_tp"], 2),
        }

    return {"mix": mix_stats, "exports": exports_report}
