"""Google AI Studio (Gemini Flash text, audio transcription, and Gemini TTS) adapter."""

from __future__ import annotations

import base64
import os
import re
import time
import wave
from pathlib import Path
from typing import Any, Callable

from pipeline.providers.ffmpeg import resample_wav_48k
from pipeline.retry import PermanentError, TransientError, call_with_retry


def _parse_retry_delay_s(msg: str) -> float | None:
    m = re.search(r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+in\s+)([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _classify_gemini_error(exc: Exception) -> Exception:
    msg = str(exc)
    lower = msg.lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    retry_after = _parse_retry_delay_s(msg)

    if code in (400, 401, 403, 404):
        return PermanentError(msg)
    if any(
        k in lower
        for k in (
            "api key",
            "permission_denied",
            "invalid_argument",
            "not_found",
            "is not found",
            "safety",
        )
    ) or re.search(r"\b(?:http|status|code|error)\D*(?:400|401|403|404)\b", lower):
        return PermanentError(msg)
    if ("quota" in lower or "generaterequestsperday" in lower) and any(
        k in lower for k in ("per day", "per_day", "perday", "rpd", "daily")
    ):
        return PermanentError(f"Daily quota exhausted: {msg}")
    if code in (429, 500, 502, 503, 504) or any(
        k in lower for k in ("429", "resource_exhausted", "500", "502", "503", "504", "timeout", "temporarily", "unavailable")
    ):
        return TransientError(msg, retry_after_s=retry_after)
    return TransientError(msg, retry_after_s=retry_after)


def _client(api_version: str = "v1beta"):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise PermanentError("GEMINI_API_KEY is not set in environment or .env")
    from google import genai  # lazy import so offline runs stay light

    # google-genai >= 3.x defaults to v1 where speechConfig / TTS preview fields are absent;
    # pin v1beta so gemini-3.8-flash-tts and SpeechMetadata work reliably.
    return genai.Client(api_key=api_key, http_options={"api_version": api_version})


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
    voice: str = "Charon",
    style: str = "warm, unhurried, clear storytelling",
    language: str = "am-ET",
    language_name: str | None = None,
    model: str | None = None,
    raw_prompt: bool = False,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> dict[str, Any]:
    """Generate speech via Gemini TTS and write a 48 kHz mono WAV.

    Passes ONLY the spoken text in Part.text and sets delivery direction via
    Part.speech_metadata.style (Gemini 3.8 TTS contract) so instructions are never
    read aloud. Falls back cleanly if an older TTS model rejects speech_metadata
    or language_code with INVALID_ARGUMENT.
    """
    model_id = model or os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    client = _client()
    from google.genai import types

    def _build_request(use_speech_meta: bool, use_lang_code: bool) -> tuple[Any, Any]:
        speech_kwargs: dict[str, Any] = {
            "voice_config": types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        }
        if use_lang_code and language:
            speech_kwargs["language_code"] = language

        if raw_prompt:
            contents: Any = text
            sys_inst = None
        elif use_speech_meta and hasattr(types, "SpeechMetadata"):
            part = types.Part(
                text=text,
                speech_metadata=types.SpeechMetadata(style=style) if style else None,
            )
            contents = types.Content(role="user", parts=[part])
            sys_inst = None
        else:
            lang_label = language_name or language
            contents = text
            sys_inst = f"Speak in {lang_label} with a {style} tone. Read ONLY the user text verbatim."

        cfg_kwargs: dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "speech_config": types.SpeechConfig(**speech_kwargs),
        }
        if sys_inst:
            cfg_kwargs["system_instruction"] = sys_inst
        return contents, types.GenerateContentConfig(**cfg_kwargs)

    def _attempt(_n: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        contents, config = _build_request(use_speech_meta=True, use_lang_code=True)
        compat_retries: list[dict[str, Any]] = []
        try:
            resp = client.models.generate_content(model=model_id, contents=contents, config=config)
        except Exception as exc:
            first_ms = int((time.perf_counter() - t0) * 1000)
            classified = _classify_gemini_error(exc)
            # If model rejects speech_metadata or language_code (400 INVALID_ARGUMENT), retry once cleanly without them
            if isinstance(classified, PermanentError) and (
                "invalid_argument" in str(exc).lower() or getattr(exc, "code", None) == 400
            ):
                compat_retries.append({"error": str(exc), "latency_ms": first_ms, "mode": "speech_metadata+lang_code"})
                t_fb = time.perf_counter()
                try:
                    fb_contents, fb_config = _build_request(use_speech_meta=False, use_lang_code=False)
                    resp = client.models.generate_content(model=model_id, contents=fb_contents, config=fb_config)
                    t0 = t_fb
                except Exception as exc2:
                    raise _classify_gemini_error(exc2) from exc2
            else:
                raise classified from exc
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

        usage = getattr(resp, "usage_metadata", None)
        return {
            "model": model_id,
            "latency_ms": latency_ms,
            "mime_type": mime_type,
            "compat_retries": compat_retries,
            "units": {
                "chars": len(text),
                "input_tokens": getattr(usage, "prompt_token_count", 0) if usage else 0,
                "output_tokens": getattr(usage, "candidates_token_count", 0) if usage else 0,
            },
        }

    return call_with_retry(_attempt, max_attempts=3, on_retry=on_retry)


def transcribe_audio(
    audio_path: Path,
    language_hint: str,
    *,
    model: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Transcribe an audio file using Gemini Flash-Lite (16 kHz mono MP3, temperature=0.0)."""
    import subprocess
    import tempfile

    model_id = (
        model
        or os.environ.get("GEMINI_ASR_MODEL")
        or "gemini-3.5-flash-lite"
    )
    client = _client()
    from google.genai import types

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_mp3 = Path(tf.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "48k",
                str(tmp_mp3),
            ],
            check=True,
        )
        audio_bytes = tmp_mp3.read_bytes()
    finally:
        tmp_mp3.unlink(missing_ok=True)

    contents = [
        f"Transcribe this {language_hint} audio verbatim in its native script. Return ONLY the transcript text.",
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
    ]
    cfg = types.GenerateContentConfig(temperature=0.0)

    def _attempt(_n: int) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model_id, contents=contents, config=cfg)
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(resp, "usage_metadata", None)
        return (resp.text or "").strip(), {
            "model": model_id,
            "latency_ms": latency_ms,
            "units": {
                "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
            },
        }

    return call_with_retry(_attempt, max_attempts=3)
