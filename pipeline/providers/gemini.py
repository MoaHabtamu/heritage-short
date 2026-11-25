"""Google AI Studio (Gemini Flash text, audio transcription, and Gemini TTS) adapter."""

from __future__ import annotations

import base64
import os
import time
import wave
from pathlib import Path
from typing import Any

from pipeline.providers.ffmpeg import resample_wav_48k
from pipeline.retry import PermanentError, TransientError, call_with_retry


def _classify_gemini_error(exc: Exception) -> Exception:
    msg = str(exc)
    lower = msg.lower()
    if any(k in lower for k in ("api key", "permission_denied", "401", "403", "invalid_argument", "400", "safety")):
        return PermanentError(msg)
    if "quota" in lower and ("per day" in lower or "rpd" in lower or "daily" in lower):
        return PermanentError(f"Daily quota exhausted: {msg}")
    if any(k in lower for k in ("429", "resource_exhausted", "500", "502", "503", "504", "timeout", "temporarily")):
        return TransientError(msg)
    return TransientError(msg)


def _client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise PermanentError("GEMINI_API_KEY is not set in environment or .env")
    from google import genai  # lazy import so offline runs stay light

    return genai.Client(api_key=api_key)


def generate_text(
    prompt: str,
    *,
    model: str | None = None,
    response_mime_type: str | None = None,
    temperature: float = 0.4,
) -> tuple[str, dict[str, Any]]:
    """Call Gemini Flash for script/storyboard drafting or translation."""
    model_id = model or os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.8-flash")
    client = _client()
    from google.genai import types

    cfg_kwargs: dict[str, Any] = {"temperature": temperature}
    if response_mime_type:
        cfg_kwargs["response_mime_type"] = response_mime_type
    config = types.GenerateContentConfig(**cfg_kwargs)

    def _attempt(_n: int) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model_id, contents=prompt, config=config)
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(resp, "usage_metadata", None)
        meta = {
            "model": model_id,
            "latency_ms": latency_ms,
            "units": {
                "input_tokens": getattr(usage, "prompt_token_count", 0) if usage else 0,
                "output_tokens": getattr(usage, "candidates_token_count", 0) if usage else 0,
            },
        }
        return (resp.text or "").strip(), meta

    return call_with_retry(_attempt, max_attempts=3)


def generate_tts_wav(
    text: str,
    out_wav: Path,
    *,
    voice: str = "Kore",
    style: str = "warm, unhurried, clear storytelling",
    language: str = "am-ET",
    model: str | None = None,
) -> dict[str, Any]:
    """Generate speech via Gemini TTS and write a 48 kHz mono WAV."""
    model_id = model or os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    client = _client()
    from google.genai import types

    prompt = f"Speak in {language} with a {style} tone. Read ONLY the following text verbatim:\n\n{text}"
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )

    def _attempt(_n: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model_id, contents=prompt, config=config)
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        latency_ms = int((time.perf_counter() - t0) * 1000)

        audio_bytes: bytes | None = None
        mime_type = "audio/L16;rate=24000"
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    audio_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                    mime_type = getattr(inline, "mime_type", mime_type) or mime_type
                    break
            if audio_bytes:
                break

        if not audio_bytes:
            raise TransientError("Gemini TTS response contained no audio payload")

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        raw_tmp = out_wav.with_suffix(".raw.wav")
        if "wav" in mime_type.lower() and audio_bytes[:4] == b"RIFF":
            raw_tmp.write_bytes(audio_bytes)
        else:
            # Gemini TTS returns raw 24 kHz 16-bit little-endian mono PCM
            with wave.open(str(raw_tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)

        resample_wav_48k(raw_tmp, out_wav)
        raw_tmp.unlink(missing_ok=True)

        return {
            "model": model_id,
            "latency_ms": latency_ms,
            "mime_type": mime_type,
            "units": {"chars": len(text)},
        }

    return call_with_retry(_attempt, max_attempts=3)


def transcribe_audio(
    audio_path: Path,
    language_hint: str,
    *,
    model: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Transcribe an audio file using Gemini Flash for the multilingual ceiling audit."""
    model_id = model or os.environ.get("GEMINI_LITE_MODEL", "gemini-3.8-flash-lite")
    client = _client()
    from google.genai import types

    audio_bytes = audio_path.read_bytes()
    contents = [
        f"Transcribe this {language_hint} audio verbatim in its native script. Return ONLY the transcript text.",
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
    ]

    def _attempt(_n: int) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model_id, contents=contents)
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return (resp.text or "").strip(), {"model": model_id, "latency_ms": latency_ms}

    return call_with_retry(_attempt, max_attempts=3)
