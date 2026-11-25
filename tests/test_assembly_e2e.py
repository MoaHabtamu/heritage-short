"""End-to-end FFmpeg + Pillow media assembly smoke test (zero external API keys required)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from pipeline.contract import ROOT_DIR, validate_storyboard
from pipeline.measure import probe_media
from pipeline.providers.ffmpeg import (
    assemble_final_export,
    build_ass_subtitles,
    generate_drone_placeholder,
    mix_and_master_audio,
    render_end_card_video,
    render_kenburns_clip,
    render_video_segment,
)

TEMPLATE_PATH = ROOT_DIR / "schema" / "storyboard.template.json"


def _make_test_image(path: Path, color: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (512, 512), color=color)
    draw = ImageDraw.Draw(img)
    draw.ellipse((140, 140, 372, 372), fill=(240, 210, 150))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=90)
    return path


def _make_test_voice(path: Path, duration_s: float = 1.8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:sample_rate=48000:duration={duration_s}",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    return path


def test_ffmpeg_end_to_end_dual_aspect_assembly(tmp_path: Path) -> None:
    sb = validate_storyboard(TEMPLATE_PATH)

    # Create 2 short synthetic shots + end card (~6s total) to verify full FFmpeg graph quickly
    img1 = _make_test_image(tmp_path / "kf1.jpg", (90, 60, 40))
    img2 = _make_test_image(tmp_path / "kf2.jpg", (40, 60, 95))
    wav1 = _make_test_voice(tmp_path / "v1.wav", 1.5)
    wav2 = _make_test_voice(tmp_path / "v2.wav", 1.5)

    music = generate_drone_placeholder(tmp_path / "music.wav", duration_s=8.0)

    timings = [
        {
            "shot_id": "s01",
            "start_s": 0.0,
            "duration_s": 2.5,
            "speech_start_s": 0.3,
            "speech_dur_s": 1.5,
            "wav_path": wav1,
            "subtitle_en": "Before the sun cleared the ridge, morning began.",
        },
        {
            "shot_id": "s02",
            "start_s": 2.5,
            "duration_s": 2.5,
            "speech_start_s": 2.8,
            "speech_dur_s": 1.5,
            "wav_path": wav2,
            "subtitle_en": "Her hands moved with a quiet inherited rhythm.",
        },
    ]

    master_wav = tmp_path / "master.wav"
    mix_stats = mix_and_master_audio(timings, music, 7.0, sb["mix"], master_wav)
    assert master_wav.exists()
    assert -17.0 <= mix_stats["master"]["input_i"] <= -11.0

    for aspect_id, (w, h) in [("v916", (540, 960)), ("h169", (960, 540))]:
        seg1 = render_kenburns_clip(img1, tmp_path / f"seg1_{aspect_id}.mp4", duration_s=2.5, dst_w=w, dst_h=h, fps=24)
        seg2 = render_kenburns_clip(img2, tmp_path / f"seg2_{aspect_id}.mp4", duration_s=2.5, dst_w=w, dst_h=h, fps=24)
        ec = render_end_card_video(
            tmp_path / f"ec_{aspect_id}.mp4",
            lines=["Made with AI", "Test End Card"],
            duration_s=2.0,
            dst_w=w,
            dst_h=h,
            fps=24,
        )
        ass_path = build_ass_subtitles(sb, timings, aspect_id, w, h, tmp_path / f"{aspect_id}.ass")
        out_mp4 = tmp_path / f"film_{aspect_id}.mp4"
        res = assemble_final_export([seg1, seg2, ec], master_wav, ass_path, out_mp4, metadata_comment="AI test")
        probe = probe_media(out_mp4)
        assert probe["width"] == w
        assert probe["height"] == h
        assert probe["video_codec"] == "h264"
        assert probe["audio_codec"] == "aac"
        assert 6.5 <= probe["duration_s"] <= 7.5
        assert res["aac_loudness"]["input_tp"] <= 0.0


def test_wan_segment_hits_exact_target_frame_count(tmp_path: Path) -> None:
    """Verify slowed 121-frame Wan clip produces exact target frames (192 for 8.0s @ 24fps) with zero drift."""
    raw_wan = tmp_path / "wan_121f.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x640:rate=24",
            "-frames:v",
            "121",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw_wan),
        ],
        check=True,
    )
    out_seg = tmp_path / "seg_8s.mp4"
    render_video_segment(
        raw_wan,
        out_seg,
        duration_s=8.0,
        dst_w=540,
        dst_h=960,
        fps=24,
        trim_start_s=0.25,
        trim_end_s=0.25,
        is_wan=True,
    )
    nb_frames = int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nw=1:nk=1",
                str(out_seg),
            ],
            text=True,
        ).strip()
    )
    info = probe_media(out_seg)
    assert nb_frames == 192
    assert 7.95 <= info["duration_s"] <= 8.05
