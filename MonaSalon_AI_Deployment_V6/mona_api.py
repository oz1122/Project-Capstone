import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mona_inference import MonaSalonPredictor
from hairstyle_compositor import (
    composite_hairstyle,
    close_hair_segmenter,
    inspect_user_photo,
)
from generative_hair_tryon import (
    generate_ai_hairstyle,
    get_active_provider_model,
    get_configured_provider,
    get_fal_api_key,
    get_gemini_api_key,
    get_relayrouter_api_key,
    get_replicate_api_token,
    get_tryon_mode,
)

BASE_DIR = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env", override=False)
except ImportError:
    pass
predictor = None
inference_executor: ThreadPoolExecutor | None = None

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Mapping hairstyle ID → nama file asset di public/assets/
HAIRSTYLE_ASSET_MAP: dict[str, str] = {
    "layer-cut":             "style-layer-cut.jpg",
    "long-wave":             "style-long-wave.jpg",
    "hime-cut":              "style-hime-cut.jpg",
    "round-curtain-layer":   "style-round-curtain-layer.jpg",
    "round-soft-waves":      "style-round-soft-waves.jpg",
    "round-face-framing":    "style-round-face-framing.jpg",
    "square-soft-waves":     "style-square-soft-waves.jpg",
    "square-feathered-cut":  "style-square-feathered-cut.jpg",
    "square-side-swept":     "style-square-side-swept.jpg",
    "heart-volume-waves":    "style-heart-volume-waves.jpg",
    "heart-curtain-layer":   "style-heart-curtain-layer.jpg",
    "heart-chin-framing":    "style-heart-chin-framing.jpg",
    "oblong-volume-waves":   "style-oblong-volume-waves.jpg",
    "oblong-curtain-layer":  "style-oblong-curtain-layer.jpg",
    "oblong-side-fringe":    "style-oblong-side-fringe.jpg",
}

# Path ke folder public/assets/ frontend (satu level di atas MonaSalon_AI_Deployment_V6/)
FRONTEND_ASSETS_DIR = BASE_DIR.parent / "public" / "assets"


def _init_predictor() -> MonaSalonPredictor:
    return MonaSalonPredictor(
        model_dir=BASE_DIR,
        device=os.getenv("MONA_DEVICE", "auto"),
    )


def _close_predictor():
    global predictor
    close_hair_segmenter()
    if predictor is not None:
        predictor.close()
        predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, inference_executor
    # Single dedicated worker thread ensures MediaPipe LiteRT/XNNPACK is always
    # initialized, invoked, and closed on the exact same thread (thread-safe & non-blocking).
    inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mona-ai")
    loop = asyncio.get_running_loop()
    predictor = await loop.run_in_executor(inference_executor, _init_predictor)
    try:
        yield
    finally:
        await loop.run_in_executor(inference_executor, _close_predictor)
        inference_executor.shutdown(wait=True)
        inference_executor = None


app = FastAPI(
    title="Mona Salon Face Shape API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    cfg = predictor.config if predictor is not None else {}
    active_provider = get_configured_provider()
    active_model = get_active_provider_model(active_provider)
    mode = get_tryon_mode()
    return {
        "status": "ok",
        "model": cfg.get("model_name", "ConvNeXt-Small + GeoLandmarks V7"),
        "device": str(predictor.device) if predictor is not None else "unknown",
        "try_on_engine": {
            "mode": mode,
            "primary": "generative_ai" if active_provider else "compositing",
            "active_provider": active_provider or "local_mediapipe",
            "active_model": active_model or "mediapipe_hair_segmentation",
            "configured_providers": {
                "relayrouter": bool(get_relayrouter_api_key()),
                "fal_ai": bool(get_fal_api_key()),
                "replicate": bool(get_replicate_api_token()),
                "google_gemini_api": bool(get_gemini_api_key()),
            },
            "fallback": "compositing",
        },
        "metrics": {
            "test_accuracy": cfg.get("test_accuracy"),
            "test_macro_precision": cfg.get("test_macro_precision"),
            "test_macro_recall": cfg.get("test_macro_recall"),
            "test_macro_f1": cfg.get("test_macro_f1"),
            "test_ece": cfg.get("test_ece"),
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/avif",
    ]:
        raise HTTPException(
            status_code=415,
            detail="Format gambar tidak didukung",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Ukuran foto maksimal 10 MB",
        )

    if predictor is None or inference_executor is None:
        raise HTTPException(
            status_code=503,
            detail="Model AI sedang dimuat, silakan coba beberapa saat lagi",
        )

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(inference_executor, predictor.predict, data)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Foto tidak dapat diproses: {str(exc)}",
        )

    if not result["success"]:
        error_msg = result.get(
            "error",
            "Wajah tidak terdeteksi jelas, silakan unggah ulang foto Anda",
        )
        if error_msg == "Wajah tidak terdeteksi":
            error_msg = "Wajah tidak terdeteksi jelas, silakan unggah ulang foto Anda"
        raise HTTPException(
            status_code=422,
            detail=error_msg,
        )

    return result


# ---------------------------------------------------------------------------
# POST /try-on — Hybrid Virtual Hairstyle Try-On (Gemini AI + MediaPipe Fallback)
# ---------------------------------------------------------------------------

def _do_validate_user_photo(image_bytes: bytes) -> dict:
    """Runs on the single-worker inference executor thread for thread-safe MediaPipe."""
    return inspect_user_photo(image_bytes, predictor.preprocessor)


def _do_try_on(image_bytes: bytes, hairstyle_id: str) -> dict:
    """
    Runs local MediaPipe hair segmentation + landmark compositing on the single-worker
    inference executor thread (ensuring XNNPACK thread affinity).
    """
    hairstyle_filename = HAIRSTYLE_ASSET_MAP[hairstyle_id]
    hairstyle_path = FRONTEND_ASSETS_DIR / hairstyle_filename

    if not hairstyle_path.exists():
        return {
            "success": False,
            "error": f"Asset hairstyle '{hairstyle_filename}' tidak ditemukan di server.",
        }

    return composite_hairstyle(
        image_bytes,
        hairstyle_path,
        predictor.preprocessor,
        hairstyle_id=hairstyle_id,
    )


@app.post("/try-on")
async def try_on(
    file: UploadFile = File(...),
    hairstyle_id: str = Form(...),
):
    """
    Mode Hybrid Multi-Provider Virtual Hairstyle Try-On:
    1. Validasi wajah & landmark via MediaPipe terlebih dahulu (cepat + hemat kuota).
    2. Jika API key provider aktif tersedia (RELAYROUTER_API_KEY / FAL_KEY /
       REPLICATE_API_TOKEN / GEMINI_API_KEY) dan mode != 'compositing', hasilkan gambar
       via API AI Generatif (foto wajah + referensi style-*.jpg + deskripsi gaya).
    3. Jika API key belum diset, offline/timeout, saldo/kuota habis, atau error API,
       otomatis fallback ke `hairstyle_compositor.py` lokal disertai metadata jujur.
    """
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/avif",
    ]:
        raise HTTPException(
            status_code=415,
            detail="Format gambar tidak didukung. Gunakan JPEG, PNG, WebP, atau AVIF.",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran foto maksimal 10 MB")

    if hairstyle_id not in HAIRSTYLE_ASSET_MAP:
        valid_ids = ", ".join(HAIRSTYLE_ASSET_MAP.keys())
        raise HTTPException(
            status_code=400,
            detail=f"ID hairstyle tidak valid. Pilihan yang tersedia: {valid_ids}",
        )

    if predictor is None or inference_executor is None:
        raise HTTPException(
            status_code=503,
            detail="Model AI sedang dimuat, silakan coba beberapa saat lagi.",
        )

    hairstyle_filename = HAIRSTYLE_ASSET_MAP[hairstyle_id]
    hairstyle_path = FRONTEND_ASSETS_DIR / hairstyle_filename
    if not hairstyle_path.exists():
        raise HTTPException(
            status_code=422,
            detail=f"Asset hairstyle '{hairstyle_filename}' tidak ditemukan di server.",
        )

    loop = asyncio.get_running_loop()

    # Step 1: Validasi wajah pengguna di thread MediaPipe sebelum memanggil generator eksternal
    try:
        user_check = await loop.run_in_executor(
            inference_executor, _do_validate_user_photo, data
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Foto tidak dapat diproses: {str(exc)}",
        )

    if not user_check.get("success"):
        raise HTTPException(
            status_code=422,
            detail=user_check.get(
                "error",
                "Wajah tidak terdeteksi jelas pada foto. Pastikan wajah terlihat penuh dan menghadap kamera.",
            ),
        )

    # Step 2: Coba Provider AI Generatif utama (fal.ai / Replicate / Gemini)
    fallback_reason: str | None = None
    attempted_provider: str | None = get_configured_provider()
    if attempted_provider is not None:
        ai_res = await loop.run_in_executor(
            None,
            generate_ai_hairstyle,
            user_check["user_rgb"],
            hairstyle_path,
            hairstyle_id,
            user_check["sha256"],
            user_check["faces_detected"],
            user_check["warnings"],
        )
        if ai_res.get("success"):
            return ai_res
        fallback_reason = str(ai_res.get("fallback_reason") or "api_error")
    else:
        fallback_reason = (
            "mode_compositing"
            if get_tryon_mode() == "compositing"
            else "no_api_key"
        )

    # Step 3: Fallback otomatis ke MediaPipe Compositing Lokal
    try:
        result = await loop.run_in_executor(
            inference_executor, _do_try_on, data, hairstyle_id
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Compositing gagal: {str(exc)}",
        )

    if not result.get("success"):
        raise HTTPException(
            status_code=422,
            detail=result.get("error", "Visualisasi hairstyle gagal diproses."),
        )

    fallback_used = fallback_reason not in (None, "mode_compositing")
    result["engine"] = "compositing"
    result["provider"] = attempted_provider or "local_mediapipe"
    result["model"] = result.get("model", "mediapipe_hair_segmentation")
    result["fallback_used"] = fallback_used
    result["fallback_reason"] = fallback_reason
    result["engine_info"] = {
        "engine": "compositing",
        "provider": attempted_provider or "local_mediapipe",
        "model": result["model"],
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
    }
    return result
