"""Deterministic local FFmpeg 7.1 + Pillow media processing and film assembly."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from pipeline.contract import ROOT_DIR, wrap_subtitle_lines
from pipeline.measure import measure_loudness, probe_media

FONTS_DIR = ROOT_DIR / "assets" / "fonts"


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr.strip()}")


def _atomic_ffmpeg_output(target: Path, build_args_fn) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".tmp_{target.name}")
    _run_ffmpeg(build_args_fn(tmp))
    os.replace(tmp, target)
    return target


def resample_wav_48k(src: Path, dst: Path) -> Path:
    return _atomic_ffmpeg_output(
        dst,
        lambda tmp: ["-i", str(src), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp)],
    )


def generate_drone_placeholder(out_wav: Path, duration_s: float = 85.0) -> Path:
    """Generate a gentle, deterministic D-minor ambient drone (radio cut & music fallback)."""
    expr = (
        "0.07*sin(2*PI*146.83*t)+0.05*sin(2*PI*220.0*t)+0.04*sin(2*PI*293.66*t)"
        "+0.02*sin(2*PI*349.23*t)*(0.6+0.4*sin(2*PI*0.12*t))"
    )
    fade_out_start = max(0.5, duration_s - 3.0)
    af = f"lowpass=f=900,afade=t=in:st=0:d=2.0,afade=t=out:st={fade_out_start:.2f}:d=3.0"
    return _atomic_ffmpeg_output(
        out_wav,
        lambda tmp: [
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc='{expr}':s=48000:d={duration_s:.2f}",
            "-af",
            af,
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp),
        ],
    )


def _crop_filter_for_aspect(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    focus_x: float,
    focus_y: float,
) -> str:
    """Compute aspect-preserving center/anchor crop + lanczos scale filter."""
    target_ar = dst_w / dst_h
    src_ar = src_w / src_h
    if src_ar > target_ar:
        crop_h = src_h
        crop_w = int(round(src_h * target_ar))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_ar))
    # Even dimensions for yuv420p
    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, crop_h - (crop_h % 2))

    max_x = max(0, src_w - crop_w)
    max_y = max(0, src_h - crop_h)
    x = int(round(max(0.0, min(1.0, focus_x)) * max_x))
    y = int(round(max(0.0, min(1.0, focus_y)) * max_y))
    return f"crop={crop_w}:{crop_h}:{x}:{y},scale={dst_w}:{dst_h}:flags=lanczos"


def render_kenburns_clip(
    image_path: Path,
    out_mp4: Path,
    *,
    duration_s: float,
    dst_w: int,
    dst_h: int,
    fps: int = 24,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
    kb_from: tuple[float, float, float] = (1.0, 0.5, 0.5),
    kb_to: tuple[float, float, float] = (1.10, 0.5, 0.45),
) -> Path:
    """Animate a still keyframe into a smooth constant-fps H.264 clip using FFmpeg zoompan."""
    with Image.open(image_path) as img:
        src_w, src_h = img.size

    frames = max(1, int(round(duration_s * fps)))
    # Pre-crop image to target aspect at high resolution, then apply smooth zoompan
    pre_w = dst_w * 2
    pre_h = dst_h * 2
    crop_scale = _crop_filter_for_aspect(src_w, src_h, pre_w, pre_h, focus_x, focus_y)

    z0, fx0, fy0 = kb_from
    z1, fx1, fy1 = kb_to
    dz = (z1 - z0) / max(frames - 1, 1)
    dfx = (fx1 - fx0) / max(frames - 1, 1)
    dfy = (fy1 - fy0) / max(frames - 1, 1)

    z_expr = f"{z0:.4f}+{dz:.6f}*on"
    x_expr = f"(iw-iw/zoom)*max(0,min(1,{fx0:.4f}+{dfx:.6f}*on))"
    y_expr = f"(ih-ih/zoom)*max(0,min(1,{fy0:.4f}+{dfy:.6f}*on))"

    vf = (
        f"{crop_scale},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={dst_w}x{dst_h}:fps={fps},"
        f"scale=out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p"
    )
    return _atomic_ffmpeg_output(
        out_mp4,
        lambda tmp: [
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-frames:v",
            str(frames),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-an",
            str(tmp),
        ],
    )


def render_video_segment(
    src_mp4: Path,
    out_mp4: Path,
    *,
    duration_s: float,
    dst_w: int,
    dst_h: int,
    fps: int = 24,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
    trim_start_s: float = 0.0,
    trim_end_s: float = 0.0,
    is_wan: bool = False,
    transition_in: str = "cut",
) -> Path:
    """Trim, crop-to-aspect, upscale cleanly, and fit a clip to exact shot duration."""
    info = probe_media(src_mp4)
    src_w = info["width"] or 640
    src_h = info["height"] or 640
    src_dur = max(0.5, info["duration_s"])
    usable = max(0.5, src_dur - trim_start_s - trim_end_s)

    crop_scale = _crop_filter_for_aspect(src_w, src_h, dst_w, dst_h, focus_x, focus_y)

    # For Wan clips shorter than the shot slot, apply gentle nostalgic slowdown (up to 1.65x),
    # then smoothly continue the tail with a gentle 6% Ken Burns push-in from the exact final
    # frame instead of a static tpad clone (eliminates frozen frames cleanly).
    slow_factor = 1.0
    if is_wan and usable < duration_s:
        slow_factor = min(1.65, duration_s / usable)
    effective_dur = usable * slow_factor

    target_frames = max(1, int(round(duration_s * fps)))
    wan_frames = min(target_frames, max(1, int(round(effective_dur * fps))))
    tail_frames = target_frames - wan_frames
    pts_expr = f"setpts=(PTS-STARTPTS)*{slow_factor:.4f}" if slow_factor > 1.01 else "setpts=PTS-STARTPTS"
    fps_filter = f"framerate=fps={fps}" if (is_wan and slow_factor > 1.01) else f"fps={fps}"
    fade_in = ",fade=t=in:st=0:d=0.5" if transition_in == "fade" else ""
    color_args = [
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]

    if is_wan and tail_frames >= 4:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        part_a = out_mp4.with_name(f".tmp_wana_{out_mp4.name}")
        last_png = out_mp4.with_name(f".tmp_wanlast_{out_mp4.stem}.png")
        part_b = out_mp4.with_name(f".tmp_wanb_{out_mp4.name}")
        try:
            vf_a = (
                f"trim=start={trim_start_s:.3f}:duration={usable:.3f},{pts_expr},"
                f"{crop_scale},unsharp=3:3:0.35:3:3:0.0,{fps_filter},"
                f"tpad=stop_mode=clone:stop_duration=0.5,"
                f"scale=out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p"
            )
            _run_ffmpeg(
                [
                    "-i",
                    str(src_mp4),
                    "-vf",
                    vf_a,
                    "-frames:v",
                    str(wan_frames),
                    "-r",
                    str(fps),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "16",
                    *color_args,
                    "-an",
                    str(part_a),
                ]
            )
            # Extract exact final frame of part_a for pixel-matched gentle zoom continuation
            _run_ffmpeg(["-sseof", "-0.05", "-i", str(part_a), "-update", "1", "-frames:v", "1", str(last_png)])
            render_kenburns_clip(
                last_png,
                part_b,
                duration_s=tail_frames / float(fps),
                dst_w=dst_w,
                dst_h=dst_h,
                fps=fps,
                focus_x=0.5,
                focus_y=0.5,
                kb_from=(1.0, 0.5, 0.5),
                kb_to=(1.07, 0.5, 0.48),
            )
            fc = (
                f"[0:v][1:v]concat=n=2:v=1:a=0{fade_in},"
                f"scale=out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p[v]"
            )
            return _atomic_ffmpeg_output(
                out_mp4,
                lambda tmp: [
                    "-i",
                    str(part_a),
                    "-i",
                    str(part_b),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(target_frames),
                    "-r",
                    str(fps),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    *color_args,
                    "-an",
                    str(tmp),
                ],
            )
        finally:
            part_a.unlink(missing_ok=True)
            last_png.unlink(missing_ok=True)
            part_b.unlink(missing_ok=True)

    pad_s = max(0.0, duration_s - effective_dur)
    tpad = f",tpad=stop_mode=clone:stop_duration={pad_s + 0.5:.3f}" if (pad_s > 0.01 or is_wan) else ""
    vf = (
        f"trim=start={trim_start_s:.3f}:duration={usable:.3f},{pts_expr},"
        f"{crop_scale},unsharp=3:3:0.35:3:3:0.0,{fps_filter}{tpad}{fade_in},"
        f"scale=out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p"
    )
    return _atomic_ffmpeg_output(
        out_mp4,
        lambda tmp: [
            "-i",
            str(src_mp4),
            "-vf",
            vf,
            "-frames:v",
            str(target_frames),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            *color_args,
            "-an",
            str(tmp),
        ],
    )


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        FONTS_DIR / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"),
        FONTS_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def render_end_card_video(
    out_mp4: Path,
    *,
    lines: list[str],
    duration_s: float,
    dst_w: int,
    dst_h: int,
    fps: int = 24,
) -> Path:
    """Render deterministic Pillow AI-disclosure end card PNG and encode with fade in/out."""
    png_path = out_mp4.with_suffix(".png")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (dst_w, dst_h), color=(18, 16, 15))
    draw = ImageDraw.Draw(img)

    is_vertical = dst_h > dst_w
    max_text_w = int(dst_w * 0.84)
    title_size = int(dst_w * (0.072 if is_vertical else 0.045))
    body_size = int(dst_w * (0.038 if is_vertical else 0.024))

    def _fit_font(text: str, bold: bool, base_sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        sz = base_sz
        while sz >= 16:
            f = _load_font(bold, sz)
            bb = draw.textbbox((0, 0), text, font=f)
            if (bb[2] - bb[0]) <= max_text_w:
                return f
            sz -= 2
        return _load_font(bold, 16)

    rendered_lines: list[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont, tuple[int, int, int]]] = []
    for idx, text in enumerate(lines):
        if idx == 0:
            rendered_lines.append((text, _fit_font(text, True, title_size), (245, 232, 200)))
        else:
            rendered_lines.append((text, _fit_font(text, False, body_size), (210, 202, 190)))

    line_heights = []
    for text, font, _ in rendered_lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        line_heights.append(bbox[3] - bbox[1])

    gap = int(body_size * 0.95)
    total_h = sum(line_heights) + gap * max(0, len(rendered_lines) - 1)
    y = (dst_h - total_h) // 2

    for (text, font, color), lh in zip(rendered_lines, line_heights):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        x = (dst_w - tw) // 2
        draw.text((x, y), text, font=font, fill=color)
        y += lh + gap

    img.save(png_path, format="PNG")
    target_frames = max(1, int(round(duration_s * fps)))
    fade_out_st = max(0.2, duration_s - 0.5)
    vf = (
        f"fade=t=in:st=0:d=0.15,fade=t=out:st={fade_out_st:.2f}:d=0.5,"
        f"scale=out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p"
    )
    return _atomic_ffmpeg_output(
        out_mp4,
        lambda tmp: [
            "-loop",
            "1",
            "-i",
            str(png_path),
            "-vf",
            vf,
            "-frames:v",
            str(target_frames),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-an",
            str(tmp),
        ],
    )


def _ass_timestamp(sec: float) -> str:
    total_cs = int(round(max(0.0, sec) * 100))
    total_s, cs = divmod(total_cs, 100)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    sb: dict[str, Any],
    shot_timings: list[dict[str, Any]],
    aspect_id: str,
    width: int,
    height: int,
    out_ass: Path,
) -> Path:
    """Emit deterministic ASS subtitle file with aspect-specific safe margins."""
    sub_cfg = sb["subtitles"]
    st = sub_cfg["styles"][aspect_id]
    font_name = sub_cfg["font"]
    max_chars = int(sub_cfg["max_chars"])
    max_lines = int(sub_cfg["max_lines"])

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            (
                f"Style: Default,{font_name},{st['size']},&H00FFFFFF,&H000000FF,"
                f"&H90000000,&H90000000,0,0,0,0,100,100,0,0,3,10,0,2,"
                f"{st['margin_lr']},{st['margin_lr']},{st['margin_v']},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    for item in shot_timings:
        sub_text = item.get("subtitle_en", "").strip()
        if not sub_text:
            continue
        chunks = wrap_subtitle_lines(sub_text, max_chars=max_chars, max_lines=max_lines)
        if not chunks:
            continue
        span_start = float(item["speech_start_s"])
        span_dur = max(0.8, float(item["speech_dur_s"]))
        span_end = span_start + span_dur
        total_chars = sum(len(c) for c in chunks) or 1
        cursor = span_start
        min_slot = min(0.35, span_dur / max(len(chunks), 1))
        for cidx, chunk in enumerate(chunks):
            share = span_dur * (len(chunk) / total_chars)
            if cidx == len(chunks) - 1:
                end = max(cursor + 0.05, span_end)
            else:
                remaining_chunks = len(chunks) - cidx - 1
                max_end = max(cursor + min_slot, span_end - remaining_chunks * min_slot)
                end = min(max_end, cursor + max(min_slot, share))
            escaped = chunk.replace("\n", "\\N")
            events.append(
                f"Dialogue: 0,{_ass_timestamp(cursor)},{_ass_timestamp(end)},Default,,0,0,0,,{escaped}"
            )
            cursor = end

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def mix_and_master_audio(
    shot_audio_items: list[dict[str, Any]],
    music_wav: Path,
    total_duration_s: float,
    mix_cfg: dict[str, Any],
    out_master_wav: Path,
    cues: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble narration stem, duck music via sidechaincompress, and run 2-pass loudnorm (-14 LUFS)."""
    work_dir = out_master_wav.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    narr_bed = work_dir / ".tmp_narr_bed.wav"
    pre_master = work_dir / ".tmp_pre_master.wav"

    # 1. Build narration bed across full timeline
    valid_audio = [x for x in shot_audio_items if x.get("wav_path") and Path(x["wav_path"]).exists()]
    if valid_audio:
        inputs: list[str] = [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=mono:sample_rate=48000:d={total_duration_s:.3f}",
        ]
        filters: list[str] = ["[0:a]aformat=sample_rates=48000:channel_layouts=mono[base]"]
        mix_labels = ["[base]"]
        for idx, item in enumerate(valid_audio, start=1):
            inputs.extend(["-i", str(item["wav_path"])])
            delay_ms = max(0, int(round(float(item["speech_start_s"]) * 1000)))
            lbl = f"[n{idx}]"
            filters.append(
                f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=mono,"
                f"loudnorm=I={mix_cfg['narration_lufs']}:TP=-1.5:LRA=11,"
                f"adelay={delay_ms}|{delay_ms}{lbl}"
            )
            mix_labels.append(lbl)
        filters.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
            f"atrim=0:{total_duration_s:.3f},aformat=sample_rates=48000:channel_layouts=stereo[out]"
        )
        _run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-c:a",
                "pcm_s16le",
                str(narr_bed),
            ]
        )
    else:
        _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=channel_layout=stereo:sample_rate=48000:d={total_duration_s:.3f}",
                "-c:a",
                "pcm_s16le",
                str(narr_bed),
            ]
        )

    # 2. Trim trailing silence from score (so end card is never silent), apply cue gains, and duck under narration
    duck = mix_cfg["duck"]
    fade_out_st = max(0.5, total_duration_s - 2.0)

    cue_gain_filters = ""
    if cues:
        parts_vol: list[str] = []
        for cue in cues:
            gdb = float(cue.get("gain_db", 0.0))
            if abs(gdb) >= 0.05:
                st = float(cue["start_s"])
                en = float(cue["end_s"])
                parts_vol.append(f"volume={gdb:.2f}dB:enable='between(t,{st:.2f},{en:.2f})'")
        if parts_vol:
            cue_gain_filters = "," + ",".join(parts_vol)

    # Gently pitch-preserving stretch (max 6% slower) if film slightly exceeds score's active length
    # so the score resolves continuously across the end card with zero audible loop seam.
    atempo_filter = ""
    music_dur = probe_media(music_wav)["duration_s"]
    if music_dur > 10.0 and total_duration_s > (music_dur - 5.0):
        # Account for up to ~4.7s of trailing silence stripped by silenceremove
        est_active = max(10.0, music_dur - 4.7)
        if est_active < total_duration_s + 0.3:
            tempo = max(0.94, min(1.0, est_active / (total_duration_s + 0.4)))
            if tempo < 0.995:
                atempo_filter = f"atempo={tempo:.4f},"

    fc = (
        f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[vox][sc];"
        f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
        f"areverse,silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB,areverse,"
        f"{atempo_filter}"
        f"aloop=loop=-1:size=2e+09,atrim=0:{total_duration_s:.3f},"
        f"equalizer=f=2000:t=q:w=1.2:g=-3,"
        f"loudnorm=I={mix_cfg['music_premix_lufs']}:TP=-2.0:LRA=11{cue_gain_filters},"
        f"afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_st:.2f}:d=2.0[m];"
        f"[m][sc]sidechaincompress=threshold={duck['threshold']}:ratio={duck['ratio']}:"
        f"attack={duck['attack_ms']}:release={duck['release_ms']}:makeup=1[ducked];"
        f"[vox][ducked]amix=inputs=2:duration=first:normalize=0[mix]"
    )
    _run_ffmpeg(
        [
            "-i",
            str(narr_bed),
            "-i",
            str(music_wav),
            "-filter_complex",
            fc,
            "-map",
            "[mix]",
            "-c:a",
            "pcm_s16le",
            str(pre_master),
        ]
    )

    # 3. Two-pass EBU R128 loudness normalization (guard against silent/-inf pass-1 measurement)
    target_i = float(mix_cfg["target_lufs"])
    target_tp = float(mix_cfg["true_peak_db"])
    stats = measure_loudness(pre_master, target_i=target_i, target_tp=target_tp, target_lra=11.0)
    if math.isfinite(stats["input_i"]) and stats["input_i"] > -70.0:
        ln_filter = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA=11:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true"
        )
        _atomic_ffmpeg_output(
            out_master_wav,
            lambda tmp: ["-i", str(pre_master), "-af", ln_filter, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(tmp)],
        )
    else:
        _atomic_ffmpeg_output(
            out_master_wav,
            lambda tmp: ["-i", str(pre_master), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(tmp)],
        )
    final_stats = measure_loudness(out_master_wav, target_i=target_i, target_tp=target_tp, target_lra=11.0)

    narr_bed.unlink(missing_ok=True)
    pre_master.unlink(missing_ok=True)
    return {"pass1": stats, "master": final_stats}


def _escape_ffmpeg_path(path: Path) -> str:
    # Escape characters special to FFmpeg filtergraph arguments
    return str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def assemble_final_export(
    segment_mp4s: list[Path],
    master_wav: Path,
    ass_path: Path,
    out_mp4: Path,
    *,
    metadata_comment: str,
) -> dict[str, Any]:
    """Concat video segments, burn ASS subtitles using bundled fonts, and mux mastered AAC audio."""
    concat_file = out_mp4.with_suffix(".concat.txt")
    concat_file.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for seg in segment_mp4s:
        escaped = str(seg.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ass_escaped = _escape_ffmpeg_path(ass_path)
    fonts_escaped = _escape_ffmpeg_path(FONTS_DIR)
    vf = f"ass='{ass_escaped}':fontsdir='{fonts_escaped}',scale=out_range=tv:out_color_matrix=bt709,format=yuv420p"

    _atomic_ffmpeg_output(
        out_mp4,
        lambda tmp: [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-i",
            str(master_wav),
            "-vf",
            vf,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-metadata",
            f"comment={metadata_comment}",
            "-shortest",
            str(tmp),
        ],
    )
    concat_file.unlink(missing_ok=True)

    probe = probe_media(out_mp4)
    aac_loudness = measure_loudness(out_mp4)
    return {"probe": probe, "aac_loudness": aac_loudness}


def render_radio_cut(
    master_wav: Path,
    ass_path: Path,
    out_mp4: Path,
    *,
    duration_s: float,
    width: int = 1080,
    height: int = 1920,
    fps: int = 24,
) -> dict[str, Any]:
    """Render narration + placeholder score on black screen with burned-in English subtitles."""
    ass_escaped = _escape_ffmpeg_path(ass_path)
    fonts_escaped = _escape_ffmpeg_path(FONTS_DIR)
    vf = f"ass='{ass_escaped}':fontsdir='{fonts_escaped}',format=yuv420p"
    _atomic_ffmpeg_output(
        out_mp4,
        lambda tmp: [
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r={fps}:d={duration_s:.3f}",
            "-i",
            str(master_wav),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp),
        ],
    )
    return probe_media(out_mp4)
