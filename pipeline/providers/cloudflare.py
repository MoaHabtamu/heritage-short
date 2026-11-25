"""Cloudflare Workers AI image generation adapter (FLUX.2 klein-4B + FLUX.1 schnell)."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pipeline.retry import PermanentError, TransientError, call_with_retry

FLUX2_KLEIN_4B = "@cf/black-forest-labs/flux-2-klein-4b"
FLUX1_SCHNELL = "@cf/black-forest-labs/flux-1-schnell"


def _credentials() -> tuple[str, str]:
    acc = os.environ.get("CF_ACCOUNT_ID", "").strip()
    tok = os.environ.get("CF_API_TOKEN", "").strip()
    if not acc or not tok:
        raise PermanentError("CF_ACCOUNT_ID and CF_API_TOKEN must be set in environment or .env")
    return acc, tok


def _prepare_ref_bytes(ref_path: Path, max_dim: int = 512) -> bytes:
    """Downscale reference image to <= 512x512 JPEG for FLUX.2 klein multipart conditioning."""
    with Image.open(ref_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return buf.getvalue()


def _decode_image_response(resp: httpx.Response) -> bytes:
    ctype = resp.headers.get("content-type", "").lower()
    if ctype.startswith("image/"):
        return resp.content
    payload = resp.json()
    result = payload.get("result", payload)
    b64 = result.get("image") if isinstance(result, dict) else None
    if not b64:
        raise TransientError(f"Unexpected Cloudflare response without image field: {list(payload.keys())}")
    return base64.b64decode(b64)


def _save_verified_jpeg(raw_bytes: bytes, out_path: Path, quality: int = 90) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        rgb.save(tmp, format="JPEG", quality=quality, optimize=True)
    os.replace(tmp, out_path)
    return w, h


def generate_image(
    prompt: str,
    out_path: Path,
    *,
    model: str = FLUX2_KLEIN_4B,
    width: int = 1024,
    height: int = 1024,
    steps: int = 4,
    seed: int | None = None,
    ref_images: list[Path] | None = None,
    negative_prompt: str = "",
) -> dict[str, Any]:
    """Call Cloudflare Workers AI to generate one keyframe and save verified JPEG."""
    account_id, token = _credentials()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    refs = [p for p in (ref_images or []) if p.exists()][:4]

    def _attempt(_n: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=120.0) as client:
                if "flux-2-klein" in model:
                    # FLUX.2 klein accepts multipart/form-data
                    form: dict[str, tuple[None, str] | tuple[str, bytes, str]] = {
                        "prompt": (None, prompt),
                        "width": (None, str(width)),
                        "height": (None, str(height)),
                        "steps": (None, str(min(max(steps, 1), 8))),
                    }
                    if seed is not None:
                        form["seed"] = (None, str(seed))
                    for idx, rp in enumerate(refs):
                        form[f"input_image_{idx}"] = (
                            f"ref_{idx}.jpg",
                            _prepare_ref_bytes(rp, max_dim=512),
                            "image/jpeg",
                        )
                    resp = client.post(url, headers=headers, files=form)
                else:
                    body: dict[str, Any] = {
                        "prompt": prompt,
                        "num_steps": min(max(steps, 1), 8),
                    }
                    if seed is not None:
                        body["seed"] = seed
                    if negative_prompt:
                        body["prompt"] = f"{prompt}. Avoid: {negative_prompt}"
                    resp = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise TransientError(f"Cloudflare timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise TransientError(f"Cloudflare network error: {exc}") from exc

        latency_ms = int((time.perf_counter() - t0) * 1000)

        if resp.status_code in (401, 403):
            raise PermanentError(f"Cloudflare auth error {resp.status_code}: {resp.text[:200]}")
        if resp.status_code == 400:
            raise PermanentError(f"Cloudflare bad request 400: {resp.text[:300]}")
        if resp.status_code == 429:
            ra = resp.headers.get("Retry-After")
            raise TransientError(
                f"Cloudflare rate limit 429: {resp.text[:200]}",
                retry_after_s=float(ra) if (ra and ra.isdigit()) else None,
            )
        if resp.status_code >= 500:
            raise TransientError(f"Cloudflare server error {resp.status_code}: {resp.text[:200]}")

        raw = _decode_image_response(resp)
        w, h = _save_verified_jpeg(raw, out_path, quality=90)
        out_tiles = max(1, (w // 512) * (h // 512))
        return {
            "model": model,
            "latency_ms": latency_ms,
            "width": w,
            "height": h,
            "units": {
                "out_tiles_512": out_tiles,
                "in_tiles_512": len(refs),
            },
        }

    return call_with_retry(_attempt, max_attempts=3)
