"""
generative_hair_tryon.py
========================
Mona Salon Virtual Hairstyle Try-On — Multi-Provider Generative AI Engine (Mode Hybrid)

Mendukung 3 provider AI generatif secara bergantian atau otomatis (`MONA_TRYON_PROVIDER=auto`)
dengan fallback otomatis ke `hairstyle_compositor.py` (MediaPipe lokal):

1. fal.ai (`FAL_KEY`) — Direkomendasikan bagi pengguna kartu debit Visa/Mastercard
   (termasuk Bank Jago) karena memakai Stripe prepaid credits tanpa verifikasi ketat
   Google Cloud Billing. Default model: `fal-ai/nano-banana-2/edit` (menerima multi-image
   Data URI langsung untuk foto wajah + foto referensi `style-*.jpg`).
2. Replicate (`REPLICATE_API_TOKEN`) — Alternatif prepaid credits via Stripe.
   Default model: `google/nano-banana-2` (atau `flux-kontext-apps/multi-image-kontext-pro` /
   `flux-kontext-apps/change-haircut`).
3. Google Gemini API (`GEMINI_API_KEY`) — Tetap didukung penuh via Interactions API
   (`gemini-nano-banana-2.1`, `store=False`).

Setiap panggilan memakai cache RAM LRU per `(sha256_foto, hairstyle_id, provider, model)`
dan mengklasifikasikan error (402/429 saldo/kuota habis, 401 key salah, timeout/offline)
sehingga `mona_api.py` selalu bisa fallback mulus ke MediaPipe compositing lokal.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import requests

try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover
    dotenv_values = None  # type: ignore[assignment]

from hairstyle_compositor import _crop_collage_if_needed


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_RELAYROUTER_MODEL = "gemini-3.1-flash-image"
DEFAULT_RELAYROUTER_BASE_URL = "https://api.relayrouter.app/v1"
DEFAULT_FAL_MODEL = "fal-ai/nano-banana-2/edit"
DEFAULT_REPLICATE_MODEL = "google/nano-banana-2"
DEFAULT_GEMINI_MODEL = "gemini-nano-banana-2.1"

DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1/interactions"
GEMINI_API_REVISION = "2026-05-20"

SUPPORTED_ASPECT_RATIOS: Dict[str, float] = {
    "1:1": 1.0,
    "4:5": 4.0 / 5.0,
    "3:4": 3.0 / 4.0,
    "2:3": 2.0 / 3.0,
    "5:4": 5.0 / 4.0,
    "4:3": 4.0 / 3.0,
    "3:2": 3.0 / 2.0,
    "9:16": 9.0 / 16.0,
    "16:9": 16.0 / 9.0,
}

_GEN_TRYON_CACHE: OrderedDict[Tuple[str, str, str, str], Dict[str, Any]] = OrderedDict()
_MAX_CACHE = 32


HAIRSTYLE_METADATA: Dict[str, Dict[str, Any]] = {
    "layer-cut": {
        "name": "Layer Cut",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Long layered haircut with soft face-framing waves for a feminine, elegant, modern look.",
        "characteristics": [
            "Graduated layers softly framing the face and cheekbones",
            "Soft natural waves below the chin",
            "Natural crown and side volume without heavy bulk",
        ],
    },
    "long-wave": {
        "name": "Long Wave",
        "length": "long",
        "textures": ["wavy", "curly"],
        "tagline": "Long flowing hair with soft, effortless natural waves and airy volume.",
        "characteristics": [
            "Smooth center or soft off-center parting",
            "Long S-shaped waves cascading past the shoulders",
            "Softly frames cheeks and jawline",
        ],
    },
    "hime-cut": {
        "name": "Hime Cut",
        "length": "long",
        "textures": ["straight"],
        "tagline": "Classic Hime cut with distinct cheek-length straight side locks, wispy bangs, and long straight back hair.",
        "characteristics": [
            "Blunt cheek-length princess side locks framing the jaw",
            "Light wispy see-through bangs across the forehead",
            "Long, sleek, straight back hair",
        ],
    },
    "round-curtain-layer": {
        "name": "Curtain Layer",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Long layered cut with feathered curtain bangs sweeping outward along cheekbones to elongate a round face.",
        "characteristics": [
            "Wispy parted curtain bangs sweeping to temples and cheekbones",
            "Vertical elongating layers tapering past shoulders",
            "Light volume at crown, slimming along the cheeks",
        ],
    },
    "round-soft-waves": {
        "name": "Soft Beach Wave",
        "length": "long",
        "textures": ["wavy", "curly"],
        "tagline": "Long textured beach waves starting below ear level to draw visual weight downward.",
        "characteristics": [
            "Loose relaxed waves starting below the ears",
            "Minimal bulk beside upper cheeks",
            "Elongated silhouette down past collarbones",
        ],
    },
    "round-face-framing": {
        "name": "Framing Cut",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Long sleek hair with sharp graduated face-framing layers below the jawline.",
        "characteristics": [
            "Precision tapered front strands curving inward near jawline",
            "Sleek straight length behind shoulders",
            "Creates clean vertical framing lines",
        ],
    },
    "square-soft-waves": {
        "name": "Soft Layer Wave",
        "length": "medium",
        "textures": ["straight", "wavy"],
        "tagline": "Shoulder-length medium cut with soft curling waves around the jawline to soften angular features.",
        "characteristics": [
            "Shoulder-length layered cut",
            "Soft feathered waves wrapping around jawline and neck",
            "Light airy ends with gentle movement",
        ],
    },
    "square-feathered-cut": {
        "name": "Feathered Layer",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Long airy feathered layers with wispy movement softening cheekbones and jawline.",
        "characteristics": [
            "Delicately thinned feathered layer tips",
            "Flexible face-framing motion along cheeks and jaw",
            "Long balanced silhouette",
        ],
    },
    "square-side-swept": {
        "name": "Side Swept Cut",
        "length": "medium",
        "textures": ["straight"],
        "tagline": "Medium-length cut with deep asymmetric side part sweeping gracefully across one brow.",
        "characteristics": [
            "Deep side parting breaking facial symmetry",
            "Smooth diagonal side-swept fringe blending into collarbone-length ends",
            "Polished straight finish",
        ],
    },
    "heart-volume-waves": {
        "name": "Lower Wave Cut",
        "length": "short",
        "textures": ["wavy", "curly"],
        "tagline": "Chin-to-collarbone wavy bob concentrating lush curl volume near the jawline and lower chin.",
        "characteristics": [
            "Closer silhouette at the crown/temples",
            "Full voluminous curls and waves around jawline and neck",
            "Ends just above or touching the shoulders",
        ],
    },
    "heart-curtain-layer": {
        "name": "Wispy Layer Cut",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Long soft layers with airy wispy curtain bangs gently narrowing the upper forehead.",
        "characteristics": [
            "Soft parted curtain fringe across upper temples",
            "Feathered layers around neck and chest",
            "Flowing natural length",
        ],
    },
    "heart-chin-framing": {
        "name": "Chin Framing Cut",
        "length": "short",
        "textures": ["straight"],
        "tagline": "Classic sleek chin-length French bob with full straight bangs and inward-curved ends.",
        "characteristics": [
            "Clean full straight bangs grazing just above the eyebrows",
            "Smooth rounded bob ending right at the chin/jawline",
            "Ends curve softly inward toward the neck",
        ],
    },
    "oblong-volume-waves": {
        "name": "Voluminous Wave",
        "length": "medium",
        "textures": ["wavy", "curly"],
        "tagline": "Medium-length bouncy waves with horizontal side volume around temples and cheekbones.",
        "characteristics": [
            "Outward airy waves expanding side width near ears and cheeks",
            "Balanced collarbone length",
            "Lush, full glamorous bounce",
        ],
    },
    "oblong-curtain-layer": {
        "name": "Fringe Layer Cut",
        "length": "medium",
        "textures": ["straight", "wavy"],
        "tagline": "Medium layered cut with full eyebrow-skimming bangs and cheek-level horizontal layers.",
        "characteristics": [
            "Full soft bangs covering most of the forehead",
            "Horizontal cheek-level layers adding facial width",
            "Medium shoulder-grazing length",
        ],
    },
    "oblong-side-fringe": {
        "name": "Shaggy Framing",
        "length": "long",
        "textures": ["straight", "wavy"],
        "tagline": "Modern long shaggy wolf/layer cut with sculpted cheekbone steps and textured ends.",
        "characteristics": [
            "Distinct textured framing steps beside cheekbones and ears",
            "Piecey tapered side fringe",
            "Feathered textured long ends",
        ],
    },
}


# ---------------------------------------------------------------------------
# Configuration & Provider Resolution
# ---------------------------------------------------------------------------

def _read_config_value(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    env_path = BASE_DIR / ".env"
    if env_path.exists():
        if dotenv_values is not None:
            try:
                vals = dotenv_values(env_path)
                val = vals.get(key)
                if val and str(val).strip():
                    return str(val).strip()
            except Exception:
                pass
        else:
            try:
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    k, v = stripped.split("=", 1)
                    if k.strip() == key:
                        cleaned = v.strip().strip('"').strip("'")
                        if cleaned:
                            return cleaned
            except Exception:
                pass
    return default


def get_relayrouter_api_key() -> str:
    return _read_config_value("RELAYROUTER_API_KEY") or _read_config_value("RELAY_API_KEY")


def get_fal_api_key() -> str:
    return _read_config_value("FAL_KEY") or _read_config_value("FAL_API_KEY")


def get_replicate_api_token() -> str:
    return _read_config_value("REPLICATE_API_TOKEN")


def get_gemini_api_key() -> str:
    return _read_config_value("GEMINI_API_KEY") or _read_config_value("GOOGLE_API_KEY")


def get_tryon_mode() -> str:
    mode = _read_config_value("MONA_TRYON_MODE", "hybrid").lower()
    if mode in ("hybrid", "compositing", "generative"):
        return mode
    return "hybrid"


def get_relayrouter_model_name() -> str:
    return _read_config_value("RELAYROUTER_MODEL", DEFAULT_RELAYROUTER_MODEL) or DEFAULT_RELAYROUTER_MODEL


def get_fal_model_name() -> str:
    return _read_config_value("FAL_TRYON_MODEL", DEFAULT_FAL_MODEL) or DEFAULT_FAL_MODEL


def get_replicate_model_name() -> str:
    return _read_config_value("REPLICATE_TRYON_MODEL", DEFAULT_REPLICATE_MODEL) or DEFAULT_REPLICATE_MODEL


def get_gemini_model_name() -> str:
    model = _read_config_value("GEMINI_TRYON_MODEL", DEFAULT_GEMINI_MODEL)
    if re.match(r"^(gemini-(1\.5|2\.0|2\.5)|imagen-|gemini-3\.1-flash-image-preview)", model):
        return DEFAULT_GEMINI_MODEL
    return model or DEFAULT_GEMINI_MODEL


def get_configured_provider() -> Optional[str]:
    """
    Menentukan provider AI generatif aktif (`relayrouter`, `fal_ai`, `replicate`,
    `google_gemini_api`) atau None bila mode compositing / belum ada API key.
    """
    if get_tryon_mode() == "compositing":
        return None

    choice = _read_config_value("MONA_TRYON_PROVIDER", "auto").lower()
    if choice in ("compositing", "local", "none"):
        return None
    if choice in ("relayrouter", "relay", "relayrouter.app"):
        return "relayrouter" if get_relayrouter_api_key() else None
    if choice in ("fal", "fal_ai", "fal.ai"):
        return "fal_ai" if get_fal_api_key() else None
    if choice == "replicate":
        return "replicate" if get_replicate_api_token() else None
    if choice in ("gemini", "google", "google_gemini_api"):
        return "google_gemini_api" if get_gemini_api_key() else None

    # Auto priority: RelayRouter -> fal.ai -> Replicate -> Gemini
    if get_relayrouter_api_key():
        return "relayrouter"
    if get_fal_api_key():
        return "fal_ai"
    if get_replicate_api_token():
        return "replicate"
    if get_gemini_api_key():
        return "google_gemini_api"
    return None


def get_active_provider_model(provider: Optional[str]) -> Optional[str]:
    if provider == "relayrouter":
        return get_relayrouter_model_name()
    if provider == "fal_ai":
        return get_fal_model_name()
    if provider == "replicate":
        return get_replicate_model_name()
    if provider == "google_gemini_api":
        return get_gemini_model_name()
    return None


def is_generative_configured() -> bool:
    return get_configured_provider() is not None


# Backward-compat helper names
def is_gemini_configured() -> bool:
    return is_generative_configured()


# ---------------------------------------------------------------------------
# Image Prep & Prompt Construction
# ---------------------------------------------------------------------------

def _pick_closest_aspect_ratio(width: int, height: int) -> str:
    ratio = float(width) / max(float(height), 1.0)
    return min(
        SUPPORTED_ASPECT_RATIOS.keys(),
        key=lambda k: abs(SUPPORTED_ASPECT_RATIOS[k] - ratio),
    )


def _encode_jpeg_bytes(rgb: np.ndarray, max_edge: int = 1024, quality: int = 92) -> bytes:
    pil = Image.fromarray(rgb, mode="RGB")
    w, h = pil.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        pil = pil.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _prepare_reference_jpeg(hairstyle_path: Path) -> bytes:
    with Image.open(hairstyle_path) as im:
        ref_raw = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    ref_cropped = _crop_collage_if_needed(ref_raw)
    return _encode_jpeg_bytes(ref_cropped, max_edge=1024, quality=92)


def _to_data_uri(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _build_tryon_prompt(hairstyle_id: str) -> str:
    meta = HAIRSTYLE_METADATA.get(hairstyle_id, {})
    name = meta.get("name", hairstyle_id.replace("-", " ").title())
    length = meta.get("length", "medium")
    textures = ", ".join(meta.get("textures", ["natural"]))
    tagline = meta.get("tagline", "")
    traits = "; ".join(meta.get("characteristics", []))

    return (
        "You are an expert salon virtual hairstyle try-on photo editor.\n"
        f'Image 1 is the customer\'s portrait photo. Image 2 is the salon reference hairstyle "{name}" '
        f"(length: {length}, texture: {textures}).\n"
        + (f"Style summary: {tagline}\n" if tagline else "")
        + (f"Key structural features: {traits}.\n\n" if traits else "\n")
        + "TASK:\n"
        "Edit ONLY the hair in Image 1 so the customer wears the exact hairstyle, parting, bangs/fringe, "
        "layers, length, curl/wave pattern, and volume shown in Image 2.\n"
        "STRICT IDENTITY & SCENE PRESERVATION RULES:\n"
        "1. Preserve the person's exact identity from Image 1: identical face geometry, eyes, eyebrows "
        "(unless naturally softly covered by bangs), nose, lips, skin tone, facial expression, head angle, "
        "neck, shoulders, clothing, glasses/jewelry, lighting, and background.\n"
        "2. Completely replace the original hair from Image 1. If the target hairstyle is shorter than Image 1's "
        "original hair, cleanly remove the old lower hair and realistically reconstruct the exposed neck, "
        "shoulders, clothing, and wall background.\n"
        "3. Match the lighting direction, shadow softness, and camera depth of field of Image 1 so the hairline "
        "and strands look 100% photographic and natural — no cut-out borders, no double-hair ghosts.\n"
        "4. Return only the edited portrait photo preserving Image 1's exact framing and proportions."
    )


def _fit_output_to_user_dimensions(gen_bytes: bytes, target_w: int, target_h: int) -> bytes:
    with Image.open(BytesIO(gen_bytes)) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    gw, gh = im.size
    gen_ratio = gw / max(gh, 1)
    user_ratio = target_w / max(target_h, 1)

    if abs(gen_ratio - user_ratio) > 0.03:
        fitted = ImageOps.fit(
            im,
            (target_w, target_h),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.35),
        )
    elif (gw, gh) != (target_w, target_h):
        fitted = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    else:
        fitted = im

    buf = BytesIO()
    fitted.save(buf, format="JPEG", quality=93, optimize=True)
    return buf.getvalue()


def _download_or_decode_image_url(url_or_data: str, timeout_sec: float) -> bytes:
    if url_or_data.startswith("data:"):
        _, b64_part = url_or_data.split(",", 1)
        return base64.b64decode(b64_part)
    r = requests.get(url_or_data, timeout=min(max(timeout_sec, 10.0), 30.0))
    r.raise_for_status()
    return r.content


def _classify_exception(exc: Exception, status_code: Optional[int] = None) -> str:
    msg = f"{type(exc).__name__} {exc}".lower()
    if status_code in (402, 429) or any(
        k in msg
        for k in (
            "402",
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
            "ratelimit",
            "too many requests",
            "exhausted balance",
            "insufficient credit",
            "insufficient balance",
            "payment required",
            "billing",
        )
    ):
        return "quota_exceeded"
    if status_code in (401, 403) or any(
        k in msg
        for k in (
            "api_key_invalid",
            "invalid api key",
            "invalid token",
            "unauthorized",
            "authentication",
            "forbidden",
            "401",
            "403",
        )
    ):
        return "invalid_api_key"
    if any(
        k in msg
        for k in (
            "timeout",
            "timed out",
            "connection",
            "network",
            "dns",
            "name resolution",
            "ssl",
            "unreachable",
            "offline",
            "proxy",
        )
    ):
        return "network_error"
    return "api_error"


# ---------------------------------------------------------------------------
# Provider 1: fal.ai (`FAL_KEY`)
# ---------------------------------------------------------------------------

def _invoke_fal_tryon(
    api_key: str,
    model_name: str,
    prompt: str,
    user_jpeg: bytes,
    ref_jpeg: bytes,
    aspect_ratio: str,
    timeout_sec: float,
) -> bytes:
    user_uri = _to_data_uri(user_jpeg)
    ref_uri = _to_data_uri(ref_jpeg)

    payload: Dict[str, Any] = {
        "prompt": prompt,
        "image_urls": [user_uri, ref_uri],
        "aspect_ratio": aspect_ratio,
        "output_format": "jpeg",
        "num_images": 1,
        "sync_mode": True,
    }
    if "nano-banana" in model_name:
        payload["resolution"] = "1K"

    base_url = _read_config_value("FAL_BASE_URL", "https://fal.run").rstrip("/")
    url = f"{base_url}/{model_name.lstrip('/')}"
    headers = {
        "Authorization": f"Key {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
    if not resp.ok:
        exc = RuntimeError(f"fal.ai HTTP {resp.status_code}: {resp.text[:400]}")
        setattr(exc, "status_code", resp.status_code)
        raise exc

    data = resp.json()

    # Jika diarahkan ke queue (`queue.fal.run`), tunggu status hingga COMPLETED
    if "images" not in data and data.get("status_url") and data.get("response_url"):
        deadline = time.monotonic() + timeout_sec
        status_url = data["status_url"]
        response_url = data["response_url"]
        while time.monotonic() < deadline:
            st_res = requests.get(status_url, headers=headers, timeout=15)
            if not st_res.ok:
                exc = RuntimeError(f"fal.ai queue HTTP {st_res.status_code}: {st_res.text[:300]}")
                setattr(exc, "status_code", st_res.status_code)
                raise exc
            st_data = st_res.json()
            st = str(st_data.get("status", "")).upper()
            if st == "COMPLETED":
                res_fetch = requests.get(response_url, headers=headers, timeout=20)
                if not res_fetch.ok:
                    exc = RuntimeError(f"fal.ai result HTTP {res_fetch.status_code}")
                    setattr(exc, "status_code", res_fetch.status_code)
                    raise exc
                data = res_fetch.json()
                break
            if st in ("FAILED", "CANCELLED"):
                raise RuntimeError(f"fal.ai generation {st}: {st_data}")
            time.sleep(0.8)
        else:
            raise TimeoutError("fal.ai queue timed out waiting for output")

    images = data.get("images") or (data.get("data") or {}).get("images") or []
    if not images or not isinstance(images, list) or not images[0].get("url"):
        raise ValueError("fal.ai tidak mengembalikan gambar output.")

    return _download_or_decode_image_url(images[0]["url"], timeout_sec=timeout_sec)


# ---------------------------------------------------------------------------
# Provider 2: Replicate (`REPLICATE_API_TOKEN`)
# ---------------------------------------------------------------------------

def _invoke_replicate_tryon(
    api_token: str,
    model_name: str,
    prompt: str,
    hairstyle_id: str,
    user_jpeg: bytes,
    ref_jpeg: bytes,
    timeout_sec: float,
) -> bytes:
    user_uri = _to_data_uri(user_jpeg)
    ref_uri = _to_data_uri(ref_jpeg)
    meta = HAIRSTYLE_METADATA.get(hairstyle_id, {})

    if "change-haircut" in model_name:
        traits = ", ".join(meta.get("characteristics", []))
        haircut_desc = f"{meta.get('name', hairstyle_id)} ({meta.get('tagline', '')} {traits})".strip()
        model_input: Dict[str, Any] = {
            "input_image": user_uri,
            "haircut": haircut_desc[:300],
            "hair_color": "No change",
            "gender": "none",
            "aspect_ratio": "match_input_image",
            "output_format": "jpg",
        }
    elif "multi-image-kontext" in model_name:
        model_input = {
            "prompt": prompt,
            "input_image_1": user_uri,
            "input_image_2": ref_uri,
            "aspect_ratio": "match_input_image",
            "output_format": "jpg",
        }
    else:
        # google/nano-banana-2, bytedance/seedream, dll.
        model_input = {
            "prompt": prompt,
            "image_input": [user_uri, ref_uri],
            "aspect_ratio": "match_input_image",
            "output_format": "jpg",
        }

    base_url = _read_config_value("REPLICATE_BASE_URL", "https://api.replicate.com/v1").rstrip("/")
    url = f"{base_url}/models/{model_name.strip('/')}/predictions"
    wait_sec = min(60, max(5, int(round(timeout_sec))))
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Prefer": f"wait={wait_sec}",
    }

    resp = requests.post(url, headers=headers, json={"input": model_input}, timeout=timeout_sec)
    if not resp.ok:
        exc = RuntimeError(f"Replicate HTTP {resp.status_code}: {resp.text[:400]}")
        setattr(exc, "status_code", resp.status_code)
        raise exc

    pred = resp.json()
    status = str(pred.get("status", "")).lower()

    if status in ("starting", "processing"):
        poll_url = (pred.get("urls") or {}).get("get")
        deadline = time.monotonic() + timeout_sec
        while poll_url and time.monotonic() < deadline and status in ("starting", "processing"):
            time.sleep(0.9)
            p_res = requests.get(poll_url, headers={"Authorization": f"Bearer {api_token}"}, timeout=15)
            if not p_res.ok:
                exc = RuntimeError(f"Replicate poll HTTP {p_res.status_code}")
                setattr(exc, "status_code", p_res.status_code)
                raise exc
            pred = p_res.json()
            status = str(pred.get("status", "")).lower()

    if status != "succeeded":
        raise RuntimeError(f"Replicate status={status}: {pred.get('error') or 'incomplete'}")

    output = pred.get("output")
    out_url = output[0] if isinstance(output, list) and output else output
    if not isinstance(out_url, str) or not out_url:
        raise ValueError("Replicate tidak mengembalikan URL gambar output.")

    return _download_or_decode_image_url(out_url, timeout_sec=timeout_sec)


# ---------------------------------------------------------------------------
# Provider 3: Google Gemini API (`GEMINI_API_KEY`)
# ---------------------------------------------------------------------------

def _extract_image_from_sdk_interaction(interaction: Any) -> Optional[bytes]:
    out_img = getattr(interaction, "output_image", None)
    if out_img is not None:
        data = getattr(out_img, "data", None)
        if isinstance(data, bytes):
            return data
        if isinstance(data, str) and data:
            return base64.b64decode(data)

    for step in reversed(getattr(interaction, "steps", []) or []):
        if getattr(step, "type", None) != "model_output":
            continue
        for item in reversed(getattr(step, "content", []) or []):
            if getattr(item, "type", None) == "image":
                data = getattr(item, "data", None)
                if isinstance(data, bytes):
                    return data
                if isinstance(data, str) and data:
                    return base64.b64decode(data)
    return None


def _extract_image_from_rest_payload(payload: Dict[str, Any]) -> Optional[bytes]:
    out_img = payload.get("output_image")
    if isinstance(out_img, dict) and out_img.get("data"):
        return base64.b64decode(out_img["data"])

    for step in reversed(payload.get("steps") or []):
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        for item in reversed(step.get("content") or []):
            if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
                return base64.b64decode(item["data"])
    return None


def _invoke_gemini_interactions(
    api_key: str,
    model_name: str,
    prompt: str,
    user_jpeg: bytes,
    ref_jpeg: bytes,
    aspect_ratio: str,
    timeout_sec: float,
) -> bytes:
    user_b64 = base64.b64encode(user_jpeg).decode("utf-8")
    ref_b64 = base64.b64encode(ref_jpeg).decode("utf-8")

    input_items = [
        {"type": "text", "text": prompt},
        {"type": "image", "data": user_b64, "mime_type": "image/jpeg"},
        {"type": "image", "data": ref_b64, "mime_type": "image/jpeg"},
    ]
    response_format = {
        "type": "image",
        "mime_type": "image/jpeg",
        "aspect_ratio": aspect_ratio,
        "image_size": "1K",
    }

    try:
        from google import genai  # type: ignore[import-not-found]
    except ImportError:
        genai = None  # type: ignore[assignment]

    if genai is not None:
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": int(max(timeout_sec, 5.0) * 1000)},
        )
        interaction = client.interactions.create(
            model=model_name,
            input=input_items,
            response_format=response_format,
            store=False,
        )
        status = getattr(interaction, "status", None)
        if status in ("failed", "cancelled"):
            err = getattr(interaction, "error", None) or f"Interaction status={status}"
            raise RuntimeError(str(err))
        img_bytes = _extract_image_from_sdk_interaction(interaction)
        if not img_bytes:
            raise ValueError("Gemini tidak mengembalikan output gambar.")
        return img_bytes

    url = _read_config_value("GEMINI_INTERACTIONS_URL", DEFAULT_GEMINI_URL)
    resp = requests.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": GEMINI_API_REVISION,
        },
        json={
            "model": model_name,
            "input": input_items,
            "response_format": response_format,
            "store": False,
        },
        timeout=timeout_sec,
    )
    if not resp.ok:
        exc = RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:400]}")
        setattr(exc, "status_code", resp.status_code)
        raise exc

    payload = resp.json()
    if payload.get("status") in ("failed", "cancelled"):
        raise RuntimeError(str(payload.get("error") or f"Interaction status={payload.get('status')}"))

    img_bytes = _extract_image_from_rest_payload(payload)
    if not img_bytes:
        raise ValueError("Gemini tidak mengembalikan output gambar.")
    return img_bytes


# ---------------------------------------------------------------------------
# Provider 0: RelayRouter (`RELAYROUTER_API_KEY` via api.relayrouter.app)
# ---------------------------------------------------------------------------

def _extract_image_from_openai_or_gateway(payload: Dict[str, Any], timeout_sec: float) -> Optional[bytes]:
    # 1. OpenAI Images API format: {"data": [{"b64_json": ...} | {"url": ...}]}
    data_list = payload.get("data")
    if isinstance(data_list, list) and data_list:
        first = data_list[0]
        if isinstance(first, dict):
            if first.get("b64_json"):
                return base64.b64decode(first["b64_json"])
            if first.get("url"):
                return _download_or_decode_image_url(first["url"], timeout_sec=timeout_sec)

    # 2. Gemini native pass-through: {"candidates": [{"content": {"parts": [...]}}]}
    for cand in payload.get("candidates") or []:
        parts = ((cand or {}).get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])

    # 3. OpenAI / New-API Chat Completions multimodal output
    for choice in payload.get("choices") or []:
        msg = (choice or {}).get("message") or {}

        # 3a. message.images array (OpenRouter / New-API convention)
        for img_item in msg.get("images") or []:
            if not isinstance(img_item, dict):
                continue
            if img_item.get("b64_json"):
                return base64.b64decode(img_item["b64_json"])
            img_url = (img_item.get("image_url") or {}).get("url") or img_item.get("url")
            if isinstance(img_url, str) and img_url:
                return _download_or_decode_image_url(img_url, timeout_sec=timeout_sec)

        content = msg.get("content")
        # 3b. content list of blocks
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("b64_json"):
                    return base64.b64decode(block["b64_json"])
                if block.get("type") == "image" and block.get("data"):
                    return base64.b64decode(block["data"])
                img_url = (block.get("image_url") or {}).get("url") or block.get("url")
                if isinstance(img_url, str) and img_url:
                    return _download_or_decode_image_url(img_url, timeout_sec=timeout_sec)

        # 3c. content string containing data URI or markdown URL
        if isinstance(content, str) and content:
            m_data = re.search(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+", content)
            if m_data:
                return _download_or_decode_image_url(m_data.group(0), timeout_sec=timeout_sec)
            m_md_url = re.search(r"!\[[^\]]*\]\((https?://[^\s)]+)\)", content)
            if m_md_url:
                return _download_or_decode_image_url(m_md_url.group(1), timeout_sec=timeout_sec)
            m_url = re.search(r"https?://[^\s)\"'>]+", content)
            if m_url:
                return _download_or_decode_image_url(m_url.group(0), timeout_sec=timeout_sec)

    return None


def _invoke_relayrouter_tryon(
    api_key: str,
    model_name: str,
    prompt: str,
    user_jpeg: bytes,
    ref_jpeg: bytes,
    aspect_ratio: str,
    timeout_sec: float,
) -> bytes:
    base_url = _read_config_value("RELAYROUTER_BASE_URL", DEFAULT_RELAYROUTER_BASE_URL).rstrip("/")
    endpoint_pref = _read_config_value("RELAYROUTER_ENDPOINT", "auto").lower()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Mode A: Gemini native proxy route (`{root}/v1beta/models/{model}:generateContent`)
    if endpoint_pref == "gemini_native":
        root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
        url = f"{root_url}/v1beta/models/{model_name}:generateContent"
        native_headers = {
            "Authorization": f"Bearer {api_key}",
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        native_payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(user_jpeg).decode("utf-8"),
                            }
                        },
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(ref_jpeg).decode("utf-8"),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }
        resp = requests.post(url, headers=native_headers, json=native_payload, timeout=timeout_sec)
        if not resp.ok:
            exc = RuntimeError(f"RelayRouter HTTP {resp.status_code}: {resp.text[:400]}")
            setattr(exc, "status_code", resp.status_code)
            raise exc
        img_bytes = _extract_image_from_openai_or_gateway(resp.json(), timeout_sec=timeout_sec)
        if not img_bytes:
            raise ValueError("RelayRouter (gemini_native) tidak mengembalikan gambar output.")
        return img_bytes

    # Mode B: OpenAI `/images/edits` multipart (untuk gpt-image-* atau saat diminta)
    if endpoint_pref == "images_edits" or "gpt-image" in model_name.lower():
        resp = requests.post(
            f"{base_url}/images/edits",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"model": model_name, "prompt": prompt},
            files=[
                ("image", ("user.jpg", user_jpeg, "image/jpeg")),
                ("image", ("ref.jpg", ref_jpeg, "image/jpeg")),
            ],
            timeout=timeout_sec,
        )
        if not resp.ok:
            exc = RuntimeError(f"RelayRouter edits HTTP {resp.status_code}: {resp.text[:400]}")
            setattr(exc, "status_code", resp.status_code)
            raise exc
        img_bytes = _extract_image_from_openai_or_gateway(resp.json(), timeout_sec=timeout_sec)
        if not img_bytes:
            raise ValueError("RelayRouter (/images/edits) tidak mengembalikan gambar output.")
        return img_bytes

    # Mode C (Default): OpenAI-compatible `/chat/completions` multi-image
    user_uri = _to_data_uri(user_jpeg)
    ref_uri = _to_data_uri(ref_jpeg)
    chat_payload: Dict[str, Any] = {
        "model": model_name,
        "modalities": ["image", "text"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": user_uri}},
                    {"type": "image_url", "image_url": {"url": ref_uri}},
                ],
            }
        ],
    }

    resp = requests.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=chat_payload,
        timeout=timeout_sec,
    )
    # Sebagian channel gateway menolak field "modalities"; coba ulang sekali tanpa field tersebut
    if resp.status_code == 400 and "modalities" in resp.text.lower():
        chat_payload.pop("modalities", None)
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=chat_payload,
            timeout=timeout_sec,
        )

    if not resp.ok:
        exc = RuntimeError(f"RelayRouter HTTP {resp.status_code}: {resp.text[:400]}")
        setattr(exc, "status_code", resp.status_code)
        raise exc

    img_bytes = _extract_image_from_openai_or_gateway(resp.json(), timeout_sec=timeout_sec)
    if not img_bytes:
        raise ValueError("RelayRouter tidak mengembalikan gambar output pada response.")
    return img_bytes


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------

def _dispatch_provider_call(
    provider: str,
    model_name: str,
    prompt: str,
    hairstyle_id: str,
    user_jpeg: bytes,
    ref_jpeg: bytes,
    aspect_ratio: str,
    timeout_sec: float,
) -> bytes:
    if provider == "relayrouter":
        return _invoke_relayrouter_tryon(
            api_key=get_relayrouter_api_key(),
            model_name=model_name,
            prompt=prompt,
            user_jpeg=user_jpeg,
            ref_jpeg=ref_jpeg,
            aspect_ratio=aspect_ratio,
            timeout_sec=timeout_sec,
        )
    if provider == "fal_ai":
        return _invoke_fal_tryon(
            api_key=get_fal_api_key(),
            model_name=model_name,
            prompt=prompt,
            user_jpeg=user_jpeg,
            ref_jpeg=ref_jpeg,
            aspect_ratio=aspect_ratio,
            timeout_sec=timeout_sec,
        )
    if provider == "replicate":
        return _invoke_replicate_tryon(
            api_token=get_replicate_api_token(),
            model_name=model_name,
            prompt=prompt,
            hairstyle_id=hairstyle_id,
            user_jpeg=user_jpeg,
            ref_jpeg=ref_jpeg,
            timeout_sec=timeout_sec,
        )
    if provider == "google_gemini_api":
        return _invoke_gemini_interactions(
            api_key=get_gemini_api_key(),
            model_name=model_name,
            prompt=prompt,
            user_jpeg=user_jpeg,
            ref_jpeg=ref_jpeg,
            aspect_ratio=aspect_ratio,
            timeout_sec=timeout_sec,
        )
    raise ValueError(f"Provider tidak dikenal: {provider}")


def generate_ai_hairstyle(
    user_rgb: np.ndarray,
    hairstyle_path: Path,
    hairstyle_id: str,
    user_sha256: Optional[str] = None,
    faces_detected: int = 1,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Menghasilkan visualisasi gaya rambut menggunakan provider AI generatif aktif
    (`fal_ai`, `replicate`, atau `google_gemini_api`).
    Jika key kosong atau terjadi error, mengembalikan `fallback_reason` terklasifikasi
    agar `mona_api.py` otomatis beralih ke `hairstyle_compositor.py`.
    """
    if get_tryon_mode() == "compositing":
        return {"success": False, "fallback_reason": "mode_compositing"}

    provider = get_configured_provider()
    if provider is None:
        return {"success": False, "fallback_reason": "no_api_key"}

    model_name = get_active_provider_model(provider) or DEFAULT_FAL_MODEL
    uh, uw = user_rgb.shape[:2]

    if user_sha256 is None:
        user_sha256 = hashlib.sha256(user_rgb.tobytes()).hexdigest()

    cache_key = (user_sha256, hairstyle_id, provider, model_name)
    if cache_key in _GEN_TRYON_CACHE:
        _GEN_TRYON_CACHE.move_to_end(cache_key)
        cached = dict(_GEN_TRYON_CACHE[cache_key])
        cached["warnings"] = list(warnings or [])
        cached["faces_detected"] = faces_detected
        cached["cached"] = True
        return cached

    try:
        timeout_sec = float(_read_config_value("MONA_TRYON_TIMEOUT_SEC", "") or _read_config_value("GEMINI_TRYON_TIMEOUT_SEC", "45"))
    except ValueError:
        timeout_sec = 45.0

    user_jpeg = _encode_jpeg_bytes(user_rgb, max_edge=1280, quality=92)
    ref_jpeg = _prepare_reference_jpeg(hairstyle_path)
    prompt = _build_tryon_prompt(hairstyle_id)
    aspect_ratio = _pick_closest_aspect_ratio(uw, uh)

    try:
        raw_out = _dispatch_provider_call(
            provider=provider,
            model_name=model_name,
            prompt=prompt,
            hairstyle_id=hairstyle_id,
            user_jpeg=user_jpeg,
            ref_jpeg=ref_jpeg,
            aspect_ratio=aspect_ratio,
            timeout_sec=timeout_sec,
        )
        fitted_jpeg = _fit_output_to_user_dimensions(raw_out, uw, uh)
    except Exception as exc:
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        reason = _classify_exception(exc, status_code=status_code if isinstance(status_code, int) else None)
        return {
            "success": False,
            "provider": provider,
            "fallback_reason": reason,
            "error_detail": f"{provider} fallback ({reason})",
        }

    method_slug = f"{provider}_image_editing"
    b64 = base64.b64encode(fitted_jpeg).decode("utf-8")
    result: Dict[str, Any] = {
        "success": True,
        "result_image": f"data:image/jpeg;base64,{b64}",
        "face_detected": True,
        "faces_detected": faces_detected,
        "warnings": list(warnings or []),
        "engine": "generative_ai",
        "provider": provider,
        "method": method_slug,
        "model": model_name,
        "fallback_used": False,
        "fallback_reason": None,
        "engine_info": {
            "engine": "generative_ai",
            "provider": provider,
            "model": model_name,
            "fallback_used": False,
            "fallback_reason": None,
        },
        "overlay_info": {
            "x": 0,
            "y": 0,
            "width": uw,
            "height": uh,
            "method": method_slug,
        },
    }

    _GEN_TRYON_CACHE[cache_key] = result
    if len(_GEN_TRYON_CACHE) > _MAX_CACHE:
        _GEN_TRYON_CACHE.popitem(last=False)

    return dict(result)
