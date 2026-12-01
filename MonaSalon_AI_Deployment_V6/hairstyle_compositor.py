"""
hairstyle_compositor.py
=======================
Mona Salon Virtual Hairstyle Try-On — Neural Hair Segmentation + Landmark Compositing (V9 Refined)

Perbaikan Kualitas Visual (Neat & Clean Try-On):
1. Menghilangkan inpainting destruktif pada dahi pengguna:
   - Dahi asli pengguna dipertahankan 100% natural tanpa bercak lumpur/diskolorasi Telea.
   - Poni dan belahan rambut baru membaur secara alami di atas dahi pengguna.
2. Menghilangkan distorsi leher dan pakaian:
   - Area leher, kerah baju, dan bahu pengguna tetap 100% utuh dan tajam.
   - Tidak ada inpainting blur yang membuat leher terlihat bengkok atau terpotong.
3. Menghilangkan celah putih / lubang telinga di samping pipi:
   - Overlay rambut referensi mempertahankan helai rambut di pelipis dan pipi secara utuh
     tanpa pemotongan poligon kaku yang membuat lubang telinga/lekukan pipi.
   - Penyelarasan similarity transform (`cv2.estimateAffinePartial2D`) menjaga proporsi rambut
     alami tanpa peregangan/shear diagonal saat kepala miring.
   - Proteksi wajah pengguna fokus pada fitur esensial (mata, hidung, mulut) dengan soft blending
     sepanjang kontur pipi luar sehingga rambut membingkai wajah rapat dan rapi.
4. Komposisi foto bersih & harmonisasi pencahayaan:
   - Peredaman rambut asli hanya dilakukan pada halo luar mahkota di atas leher terhadap latar dinding.
   - Penyesuaian kecerahan lembut (gentle tone harmonization) agar kontras rambut serasi dengan pencahayaan foto pengguna.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parent
OVERLAY_CACHE_DIR = BASE_DIR / "hair_overlays"
HAIR_SEGMENTER_PATH = BASE_DIR / "hair_segmenter.tflite"

# MediaPipe Face Mesh landmark indices
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

LEFT_EYE_CORE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CORE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
NOSE_CORE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
MOUTH_CORE = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

ALIGNMENT_ANCHOR_IDX = [33, 133, 263, 362, 1, 152, 234, 454, 10]

HAIRSTYLE_LENGTHS: Dict[str, str] = {
    "layer-cut": "long",
    "long-wave": "long",
    "hime-cut": "long",
    "round-curtain-layer": "long",
    "round-soft-waves": "long",
    "round-face-framing": "long",
    "square-soft-waves": "medium",
    "square-feathered-cut": "long",
    "square-side-swept": "medium",
    "heart-volume-waves": "short",
    "heart-curtain-layer": "long",
    "heart-chin-framing": "short",
    "oblong-volume-waves": "medium",
    "oblong-curtain-layer": "medium",
    "oblong-side-fringe": "long",
}

_USER_LANDMARK_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_OVERLAY_RAM_CACHE: OrderedDict[str, Tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MAX_USER_CACHE = 16
_HAIR_SEGMENTER = None
OVERLAY_CACHE_VERSION = 9


def _get_hair_segmenter():
    global _HAIR_SEGMENTER
    if _HAIR_SEGMENTER is not None:
        return _HAIR_SEGMENTER
    if not HAIR_SEGMENTER_PATH.exists():
        return None
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(HAIR_SEGMENTER_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    _HAIR_SEGMENTER = mp.tasks.vision.ImageSegmenter.create_from_options(opts)
    return _HAIR_SEGMENTER


def close_hair_segmenter():
    global _HAIR_SEGMENTER
    if _HAIR_SEGMENTER is not None:
        try:
            _HAIR_SEGMENTER.close()
        except Exception:
            pass
        _HAIR_SEGMENTER = None


def _crop_collage_if_needed(rgb: np.ndarray) -> np.ndarray:
    """Crop multi-panel collage (mis. style-round-curtain-layer.jpg) ke potret utama."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x_start, x_end = int(w * 0.50), int(w * 0.78)
    col_bright_frac = np.mean(gray[:, x_start:x_end] > 240, axis=0)
    white_cols = np.where(col_bright_frac > 0.85)[0]
    if len(white_cols) >= 2:
        split_x = x_start + int(white_cols[0])
        if split_x > int(w * 0.45):
            return rgb[:, :split_x].copy()
    return rgb


def _segment_hair_prob(rgb: np.ndarray, segmenter) -> Optional[np.ndarray]:
    """Mengembalikan peta probabilitas rambut [0..1] float32 menggunakan MediaPipe."""
    if segmenter is None:
        return None
    mp_img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb, dtype=np.uint8),
    )
    res = segmenter.segment(mp_img)
    masks = res.confidence_masks
    if not masks:
        return None
    prob = masks[1].numpy_view() if len(masks) > 1 else masks[0].numpy_view()
    if prob.ndim == 3:
        prob = prob[:, :, 0]
    return np.clip(prob.astype(np.float32), 0.0, 1.0)


def _decontaminate_edge_rgb(
    ref_rgb: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Mengganti warna latar studio pada tepi rambut semi-transparan dengan
    warna rambut solid terdekat untuk mencegah halo putih.
    """
    solid = alpha >= 0.80
    fringe = (alpha > 0.04) & (~solid)
    if not np.any(solid) or not np.any(fringe):
        return ref_rgb

    out = ref_rgb.astype(np.float32).copy()
    seed_mask = solid.copy()
    rgb_work = np.where(solid[:, :, None], out, 0.0)

    k3 = np.ones((3, 3), dtype=np.float32)
    for _ in range(8):
        need = fringe & (~seed_mask)
        if not np.any(need):
            break
        sum_rgb = cv2.filter2D(rgb_work, cv2.CV_32F, k3, borderType=cv2.BORDER_REPLICATE)
        cnt = cv2.filter2D(seed_mask.astype(np.float32), cv2.CV_32F, k3, borderType=cv2.BORDER_REPLICATE)
        valid = need & (cnt > 0.5)
        if not np.any(valid):
            break
        avg_rgb = sum_rgb / np.maximum(cnt[:, :, None], 1.0)
        rgb_work[valid] = avg_rgb[valid]
        out[valid] = 0.15 * out[valid] + 0.85 * avg_rgb[valid]
        seed_mask = seed_mask | valid

    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_overlay_neural(
    ref_rgb: np.ndarray,
    pts: np.ndarray,
    prob: np.ndarray,
    hairstyle_id: str,
    hair_length: str,
) -> np.ndarray:
    """
    Mengekstrak RGBA gaya rambut bersih dari probabilitas neural MediaPipe.
    Menghilangkan fitur wajah inti (mata, hidung, mulut) model referensi
    tanpa merusak poni, helai pelipis, atau helai pipi model.
    """
    h, w = ref_rgb.shape[:2]
    oval_pts = pts[FACE_OVAL_IDX].astype(np.int32)
    fw = max(float(oval_pts[:, 0].max() - oval_pts[:, 0].min()), 20.0)
    fh = max(float(oval_pts[:, 1].max() - oval_pts[:, 1].min()), 20.0)
    cx = 0.5 * float(oval_pts[:, 0].min() + oval_pts[:, 0].max())
    chin_y = float(pts[152, 1])
    top_fh_y = float(pts[10, 1])
    eye_y = float(0.5 * (pts[33, 1] + pts[263, 1]))
    yy, xx = np.mgrid[0:h, 0:w]

    has_bangs = hairstyle_id in [
        "hime-cut",
        "heart-chin-framing",
        "square-feathered-cut",
        "oblong-side-fringe",
    ]
    if has_bangs:
        bang_zone = (yy < eye_y) & (yy >= top_fh_y - 0.15 * fh) & (np.abs(xx - cx) < 0.48 * fw)
        alpha_bangs = np.clip((prob - 0.12) / (0.50 - 0.12), 0.0, 1.0)
        alpha_main = np.clip((prob - 0.22) / (0.65 - 0.22), 0.0, 1.0)
        alpha = np.where(bang_zone, np.maximum(alpha_bangs, alpha_main), alpha_main)
    else:
        alpha = np.clip((prob - 0.22) / (0.65 - 0.22), 0.0, 1.0)

    # Proteksi fitur esensial model referensi (mata, hidung, mulut strictly core features)
    ref_features = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(ref_features, [pts[LEFT_EYE_CORE].astype(np.int32)], 255)
    cv2.fillPoly(ref_features, [pts[RIGHT_EYE_CORE].astype(np.int32)], 255)
    cv2.fillPoly(ref_features, [pts[MOUTH_CORE].astype(np.int32)], 255)
    ref_features = cv2.dilate(ref_features, np.ones((7, 7), np.uint8))
    feat_soft = cv2.GaussianBlur(
        ref_features.astype(np.float32) / 255.0,
        (0, 0),
        sigmaX=max(1.2, fw * 0.012),
    )
    alpha *= (1.0 - feat_soft)

    # Hapus kulit leher terbuka di bawah dagu di antara helai rambut panjang
    neck_skin = (
        (yy > chin_y + 0.08 * fh)
        & (np.abs(xx - cx) < 0.35 * fw)
        & (prob < 0.45)
    )
    neck_soft = cv2.GaussianBlur(
        neck_skin.astype(np.float32),
        (0, 0),
        sigmaX=max(1.5, fw * 0.015),
    )
    alpha *= (1.0 - np.clip(neck_soft * 1.5, 0.0, 1.0))

    # Connected component to head/crown to drop isolated corner noise
    bin_m = (alpha > 0.18).astype(np.uint8)
    n_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    head_box = (
        (np.abs(xx - cx) < fw * 0.95)
        & (yy >= max(0, int(top_fh_y - 0.48 * fh)))
        & (yy <= int(chin_y + 0.25 * fh))
    )
    keep = np.zeros_like(bin_m)
    for lbl in range(1, n_l):
        if stats[lbl, cv2.CC_STAT_AREA] < 80:
            continue
        comp = (labels == lbl)
        if np.any(comp & head_box):
            keep[comp] = 1
    keep_soft = cv2.GaussianBlur(
        keep.astype(np.float32),
        (0, 0),
        sigmaX=max(1.0, fw * 0.008),
    )
    alpha *= keep_soft

    alpha[:, :3] = 0.0
    alpha[:, -3:] = 0.0

    clean_rgb = _decontaminate_edge_rgb(ref_rgb, alpha)
    alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return np.dstack([clean_rgb, alpha_u8])


def extract_hair_overlay(
    ref_rgb: np.ndarray,
    face_preprocessor,
    hairstyle_id: str,
    hair_length: str = "long",
    segmenter=None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Ekstraksi RGBA overlay rambut transparan + 478 landmark model referensi."""
    ref_rgb = _crop_collage_if_needed(ref_rgb)
    pts = face_preprocessor._extract_landmarks(Image.fromarray(ref_rgb))
    if pts is None:
        return None, None

    if segmenter is None:
        segmenter = _get_hair_segmenter()

    prob = _segment_hair_prob(ref_rgb, segmenter)
    if prob is not None:
        rgba = _extract_overlay_neural(ref_rgb, pts, prob, hairstyle_id, hair_length)
    else:
        # Fallback sederhana jika tflite tidak ada
        alpha = np.full((ref_rgb.shape[0], ref_rgb.shape[1]), 255, dtype=np.uint8)
        rgba = np.dstack([ref_rgb, alpha])

    return rgba, pts


def _get_hair_overlay(
    hairstyle_id: str,
    hairstyle_path: Path,
    face_preprocessor,
    segmenter=None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if hairstyle_id in _OVERLAY_RAM_CACHE:
        return _OVERLAY_RAM_CACHE[hairstyle_id]

    png_path = OVERLAY_CACHE_DIR / f"{hairstyle_id}.png"
    json_path = OVERLAY_CACHE_DIR / f"{hairstyle_id}.json"

    if png_path.exists() and json_path.exists():
        try:
            with open(json_path, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("version", 1) >= OVERLAY_CACHE_VERSION:
                with Image.open(png_path) as im:
                    rgba = np.array(im.convert("RGBA"))
                pts = np.array(meta["landmarks"], dtype=np.float32)
                _OVERLAY_RAM_CACHE[hairstyle_id] = (rgba, pts)
                return rgba, pts
        except Exception:
            pass

    with Image.open(hairstyle_path) as im:
        ref_raw = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    ref_rgb = _crop_collage_if_needed(ref_raw)

    hlen = HAIRSTYLE_LENGTHS.get(hairstyle_id, "long")
    rgba, pts = extract_hair_overlay(
        ref_rgb,
        face_preprocessor,
        hairstyle_id=hairstyle_id,
        hair_length=hlen,
        segmenter=segmenter,
    )
    if rgba is None or pts is None:
        return None, None

    try:
        OVERLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, mode="RGBA").save(png_path, format="PNG")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": OVERLAY_CACHE_VERSION,
                    "hairstyle_id": hairstyle_id,
                    "landmarks": pts.tolist(),
                },
                f,
            )
    except Exception:
        pass

    _OVERLAY_RAM_CACHE[hairstyle_id] = (rgba, pts)
    return rgba, pts


def _get_user_face_data(
    user_image_bytes: bytes,
    face_preprocessor,
    segmenter=None,
) -> Dict[str, Any]:
    """Membaca foto pengguna, mendeteksi 478 landmark & mask fitur inti (di-cache di RAM)."""
    digest = hashlib.sha256(user_image_bytes).hexdigest()
    if digest in _USER_LANDMARK_CACHE:
        _USER_LANDMARK_CACHE.move_to_end(digest)
        return _USER_LANDMARK_CACHE[digest]

    with Image.open(BytesIO(user_image_bytes)) as raw:
        pil_rgb = ImageOps.exif_transpose(raw).convert("RGB")

    w, h = pil_rgb.size
    max_side = 1280
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        pil_rgb = pil_rgb.resize(
            (int(round(w * scale)), int(round(h * scale))),
            Image.Resampling.LANCZOS,
        )

    user_rgb = np.array(pil_rgb)
    _, num_faces = face_preprocessor._detect_largest(pil_rgb)
    user_pts = face_preprocessor._extract_landmarks(pil_rgb)

    if user_pts is None:
        return {
            "success": False,
            "error": "Wajah tidak terdeteksi jelas pada foto. Pastikan wajah terlihat penuh dan menghadap kamera.",
        }

    le = user_pts[33]
    re = user_pts[263]
    roll_deg = math.degrees(math.atan2(float(re[1] - le[1]), float(re[0] - le[0])))
    d_left = float(np.linalg.norm(user_pts[1] - user_pts[234]))
    d_right = float(np.linalg.norm(user_pts[1] - user_pts[454]))
    yaw_asym = abs(d_left - d_right) / max(d_left + d_right, 1e-5)

    fw = float(user_pts[FACE_OVAL_IDX, 0].max() - user_pts[FACE_OVAL_IDX, 0].min())
    fh = float(user_pts[FACE_OVAL_IDX, 1].max() - user_pts[FACE_OVAL_IDX, 1].min())

    warnings: List[str] = []
    if num_faces > 1:
        warnings.append(
            "Terdeteksi lebih dari satu wajah; virtual try-on diterapkan pada wajah utama."
        )
    if yaw_asym > 0.35:
        warnings.append(
            "Posisi wajah agak menyamping sehingga posisi gaya rambut mungkin kurang presisi."
        )
    if max(fw, fh) < 70:
        warnings.append(
            "Ukuran wajah cukup kecil; gunakan foto close-up agar visualisasi lebih jelas."
        )

    ufw = max(fw, 20.0)
    uh, uw = user_rgb.shape[:2]

    # Mask proteksi fitur inti (mata, hidung, mulut)
    u_protect = np.zeros((uh, uw), dtype=np.uint8)
    cv2.fillPoly(u_protect, [user_pts[LEFT_EYE_CORE].astype(np.int32)], 255)
    cv2.fillPoly(u_protect, [user_pts[RIGHT_EYE_CORE].astype(np.int32)], 255)
    cv2.fillPoly(u_protect, [user_pts[NOSE_CORE].astype(np.int32)], 255)
    cv2.fillPoly(u_protect, [user_pts[MOUTH_CORE].astype(np.int32)], 255)
    u_protect = cv2.dilate(u_protect, np.ones((5, 5), np.uint8))
    u_protect_soft = cv2.GaussianBlur(
        u_protect.astype(np.float32) / 255.0,
        (0, 0),
        sigmaX=max(1.2, ufw * 0.012),
    )

    face_oval_mask = np.zeros((uh, uw), dtype=np.uint8)
    cv2.fillPoly(face_oval_mask, [user_pts[FACE_OVAL_IDX].astype(np.int32)], 255)

    payload = {
        "success": True,
        "sha256": digest,
        "user_rgb": user_rgb,
        "user_pts": user_pts,
        "u_protect_soft": u_protect_soft,
        "face_oval_mask": face_oval_mask,
        "ufw": ufw,
        "faces_detected": max(1, num_faces),
        "roll_deg": round(roll_deg, 2),
        "yaw_asymmetry": round(yaw_asym, 4),
        "warnings": warnings,
    }
    _USER_LANDMARK_CACHE[digest] = payload
    if len(_USER_LANDMARK_CACHE) > _MAX_USER_CACHE:
        _USER_LANDMARK_CACHE.popitem(last=False)
    return payload


def inspect_user_photo(
    user_image_bytes: bytes,
    face_preprocessor,
) -> Dict[str, Any]:
    """
    Validasi foto & deteksi wajah pengguna sebelum memanggil generator Gemini atau compositing.
    Harus dijalankan di thread inferensi MediaPipe yang sama (`inference_executor`).
    """
    try:
        data = _get_user_face_data(user_image_bytes, face_preprocessor)
    except Exception as exc:
        return {"success": False, "error": f"Foto tidak dapat dibaca: {exc}"}

    if not data.get("success"):
        return data

    return {
        "success": True,
        "sha256": data["sha256"],
        "user_rgb": data["user_rgb"],
        "faces_detected": data["faces_detected"],
        "warnings": list(data["warnings"]),
    }


def _compute_hair_warp_matrix(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Menghitung matriks transformasi similarity (skala proporsional, rotasi, translasi)
    dari landmark referensi ke wajah pengguna.
    Menggunakan estimateAffinePartial2D agar bentuk dan tekstur rambut tidak mengalami
    distorsi shear diagonal saat kepala pengguna miring.
    """
    src = src_pts[ALIGNMENT_ANCHOR_IDX].astype(np.float32)
    dst = dst_pts[ALIGNMENT_ANCHOR_IDX].astype(np.float32)
    M_sim, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M_sim is not None:
        return M_sim
    M_aff, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    return M_aff


def composite_hairstyle(
    user_image_bytes: bytes,
    hairstyle_path: Path,
    face_preprocessor,
    hairstyle_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Menerapkan gaya rambut pilihan ke foto wajah pengguna dengan perpaduan halus:
    - Foto asli pengguna (dahi, kulit, leher, pakaian) dipertahankan 100% natural & tajam.
    - Overlay gaya rambut diselaraskan mengikuti rotasi dan skala kepala pengguna.
    - Fitur wajah inti (mata, hidung, mulut) terlindungi bersih.
    - Tepi rambut membaur rapat di samping pipi tanpa celah putih atau garis kasar.
    """
    if hairstyle_id is None:
        hairstyle_id = hairstyle_path.stem.removeprefix("style-")

    segmenter = _get_hair_segmenter()

    try:
        user_data = _get_user_face_data(
            user_image_bytes,
            face_preprocessor,
            segmenter=segmenter,
        )
    except Exception as exc:
        return {"success": False, "error": f"Foto tidak dapat dibaca: {exc}"}

    if not user_data.get("success"):
        return user_data

    user_rgb: np.ndarray = user_data["user_rgb"]
    user_pts: np.ndarray = user_data["user_pts"]
    u_protect_soft: np.ndarray = user_data["u_protect_soft"]
    face_oval_mask: np.ndarray = user_data["face_oval_mask"]
    uh, uw = user_rgb.shape[:2]

    hair_rgba, ref_pts = _get_hair_overlay(
        hairstyle_id,
        hairstyle_path,
        face_preprocessor,
        segmenter=segmenter,
    )
    if hair_rgba is None or ref_pts is None:
        return {
            "success": False,
            "error": "Asset gaya rambut gagal diproses untuk visualisasi.",
        }

    # 1. Penyelarasan similarity transform (rotasi kepala + skala proporsional)
    M = _compute_hair_warp_matrix(ref_pts, user_pts)
    if M is None:
        return {"success": False, "error": "Penyelarasan posisi wajah gagal."}

    warped_hair = cv2.warpAffine(
        hair_rgba,
        M,
        (uw, uh),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    hair_rgb = warped_hair[:, :, :3].astype(np.float32)
    hair_alpha = warped_hair[:, :, 3].astype(np.float32) / 255.0

    # 2. Proteksi fitur inti pengguna (mata, hidung, mulut tetap bersih)
    final_alpha = hair_alpha * (1.0 - u_protect_soft)

    # 3. Harmonisasi pencahayaan lembut (shift 20% ke luminansi wajah pengguna)
    fg_pixels = final_alpha > 0.40
    if np.sum(fg_pixels) > 100 and np.sum(face_oval_mask > 0) > 100:
        user_face_lum = float(np.mean(user_rgb[face_oval_mask > 0]))
        hair_lum = float(np.mean(hair_rgb[fg_pixels]))
        if hair_lum > 10:
            target_scale = np.clip(
                (0.80 * hair_lum + 0.20 * user_face_lum) / hair_lum,
                0.88,
                1.15,
            )
            hair_rgb = np.clip(hair_rgb * target_scale, 0, 255)

    # 4. Komposisi foto: foto asli pengguna adalah dasar murni yang tajam
    alpha_3 = final_alpha[:, :, None]
    composited = user_rgb.astype(np.float32) * (1.0 - alpha_3) + hair_rgb * alpha_3
    result_rgb = np.clip(composited, 0, 255).astype(np.uint8)

    nz = np.argwhere(final_alpha > 0.15)
    if len(nz) > 0:
        y_min, x_min = nz.min(axis=0)
        y_max, x_max = nz.max(axis=0)
        overlay_info = {
            "x": int(x_min),
            "y": int(y_min),
            "width": int(x_max - x_min),
            "height": int(y_max - y_min),
            "method": "mediapipe_hair_segmentation_compositing",
        }
    else:
        overlay_info = {
            "x": 0,
            "y": 0,
            "width": 0,
            "height": 0,
            "method": "mediapipe_hair_segmentation_compositing",
        }

    buf = BytesIO()
    Image.fromarray(result_rgb, mode="RGB").save(
        buf,
        format="JPEG",
        quality=93,
        optimize=True,
    )
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "success": True,
        "result_image": f"data:image/jpeg;base64,{b64}",
        "face_detected": True,
        "faces_detected": user_data["faces_detected"],
        "warnings": user_data["warnings"],
        "engine": "compositing",
        "method": "landmark_hair_segmentation_compositing",
        "model": "mediapipe_hair_segmentation",
        "overlay_info": overlay_info,
    }
