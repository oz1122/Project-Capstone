export const DEFAULT_USER_PHOTO = "/assets/user-photo.jpg";

const PHOTO_KEY = "mona:photo";
const INVALID_KEY = "mona:invalid";
const PREDICTION_KEY = "mona:prediction";
const ERROR_KEY = "mona:error";
const PREFS_KEY = "mona:prefs";

export const PHOTO_CHANGE_EVENT = "mona:photo-changed";

export const ALLOWED_IMAGE_MIME_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/avif",
] as const;

export const ALLOWED_IMAGE_EXTENSIONS = [
  ".jpg",
  ".jpeg",
  ".png",
  ".webp",
  ".avif",
] as const;

export const MAX_PHOTO_BYTES = 10 * 1024 * 1024; // 10 MB (selaras dengan backend MAX_UPLOAD_BYTES)
export const MIN_PHOTO_DIMENSION = 150; // px minimum untuk deteksi wajah yang andal
const STORAGE_MAX_EDGE = 1280; // px maksimum agar aman terhadap kuota sessionStorage (~5 MB)

export interface PredictionItem {
  label: string;
  score: number;
}

export interface PredictionResult {
  success: boolean;
  face_shape: string;
  confidence: number;
  predictions: PredictionItem[];
  needs_review?: boolean;
  faces_detected?: number;
  model_version?: string;
  calibrated?: boolean;
  quality_warnings?: string[];
  geometry_summary?: {
    height_to_width?: number;
    jaw_to_cheek?: number;
    forehead_to_cheek?: number;
    roll_deg?: number;
  };
}

export interface StoredPreferences {
  hairLength: "any" | "short" | "medium" | "long";
  hairTexture: "any" | "straight" | "wavy" | "curly";
}

export type PhotoPreparationResult =
  | {
      ok: true;
      dataUrl: string;
      width: number;
      height: number;
      fileName: string;
    }
  | {
      ok: false;
      error: string;
    };

function notifyPhotoChanged() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event(PHOTO_CHANGE_EVENT));
  }
}

export function storePreferences(prefs: StoredPreferences) {
  try {
    sessionStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function readPreferences(): StoredPreferences {
  try {
    const raw = sessionStorage.getItem(PREFS_KEY);
    if (raw) return JSON.parse(raw) as StoredPreferences;
  } catch {
    /* ignore */
  }
  return { hairLength: "any", hairTexture: "any" };
}

export function storePhoto(dataUrl: string) {
  try {
    sessionStorage.setItem(PHOTO_KEY, dataUrl);
    // Hapus hasil prediksi & error foto sebelumnya agar tidak tertukar
    sessionStorage.removeItem(PREDICTION_KEY);
    sessionStorage.removeItem(ERROR_KEY);
    notifyPhotoChanged();
  } catch {
    /* ignore quota errors */
  }
}

export function hasCustomStoredPhoto(): boolean {
  try {
    const v = sessionStorage.getItem(PHOTO_KEY);
    return Boolean(v && v.length > 0);
  } catch {
    return false;
  }
}

export function clearPhoto() {
  try {
    sessionStorage.removeItem(PHOTO_KEY);
    sessionStorage.removeItem(PREDICTION_KEY);
    sessionStorage.removeItem(ERROR_KEY);
    sessionStorage.removeItem(INVALID_KEY);
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function storeInvalidSimulation(value: boolean) {
  try {
    sessionStorage.setItem(INVALID_KEY, value ? "1" : "0");
  } catch {
    /* ignore */
  }
}

export function readInvalidSimulation(): boolean {
  try {
    return sessionStorage.getItem(INVALID_KEY) === "1";
  } catch {
    return false;
  }
}

export function storePrediction(prediction: PredictionResult) {
  try {
    sessionStorage.setItem(PREDICTION_KEY, JSON.stringify(prediction));
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function readPrediction(): PredictionResult | null {
  try {
    const raw = sessionStorage.getItem(PREDICTION_KEY);
    return raw ? (JSON.parse(raw) as PredictionResult) : null;
  } catch {
    return null;
  }
}

export function clearPrediction() {
  try {
    sessionStorage.removeItem(PREDICTION_KEY);
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function storeError(message: string) {
  try {
    sessionStorage.setItem(ERROR_KEY, message);
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function readError(): string | null {
  try {
    return sessionStorage.getItem(ERROR_KEY);
  } catch {
    return null;
  }
}

export function clearError() {
  try {
    sessionStorage.removeItem(ERROR_KEY);
    notifyPhotoChanged();
  } catch {
    /* ignore */
  }
}

export function readFileAsDataUrl(file: File, onDone: (dataUrl: string) => void) {
  const reader = new FileReader();
  reader.onload = () => onDone(reader.result as string);
  reader.readAsDataURL(file);
}

/**
 * Validasi tipe format dan ukuran file gambar sebelum diproses.
 */
export function validatePhotoFile(file: File): { valid: boolean; error?: string } {
  if (!file) {
    return { valid: false, error: "File tidak ditemukan." };
  }

  const lowerName = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_IMAGE_EXTENSIONS.some((ext) =>
    lowerName.endsWith(ext)
  );
  const hasAllowedMime = (ALLOWED_IMAGE_MIME_TYPES as readonly string[]).includes(
    file.type
  );

  if (!hasAllowedMime && !(file.type === "" && hasAllowedExt)) {
    return {
      valid: false,
      error:
        "Format file tidak didukung. Gunakan foto berformat JPG, PNG, WebP, atau AVIF.",
    };
  }

  if (file.size <= 0) {
    return {
      valid: false,
      error: "File gambar kosong atau rusak. Silakan pilih foto lain.",
    };
  }

  if (file.size > MAX_PHOTO_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return {
      valid: false,
      error: `Ukuran file terlalu besar (${sizeMb} MB). Maksimal ukuran foto adalah 10 MB.`,
    };
  }

  return { valid: true };
}

/**
 * Memvalidasi file gambar, memeriksa resolusi minimum, serta mengoptimasi
 * ukuran gambar (maks. 1280 px) sebelum disimpan di sessionStorage agar aman
 * dari batas kuota browser. Foto tidak disimpan secara permanen di server.
 */
export async function preparePhotoForStorage(
  file: File
): Promise<PhotoPreparationResult> {
  const check = validatePhotoFile(file);
  if (!check.valid) {
    return { ok: false, error: check.error || "File tidak valid." };
  }

  const objectUrl = URL.createObjectURL(file);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () =>
        reject(new Error("File gambar rusak atau tidak dapat didekode."));
      el.src = objectUrl;
    });

    const origW = img.naturalWidth;
    const origH = img.naturalHeight;

    if (origW < MIN_PHOTO_DIMENSION || origH < MIN_PHOTO_DIMENSION) {
      return {
        ok: false,
        error: `Resolusi foto terlalu kecil (${origW}×${origH} px). Gunakan foto minimal ${MIN_PHOTO_DIMENSION}×${MIN_PHOTO_DIMENSION} px agar wajah terbaca jelas.`,
      };
    }

    // Resize proporsional bila melebihi STORAGE_MAX_EDGE atau ukuran file > 1.5 MB
    const maxEdge = Math.max(origW, origH);
    const shouldResize = maxEdge > STORAGE_MAX_EDGE || file.size > 1.5 * 1024 * 1024;

    if (!shouldResize) {
      const rawDataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error("Gagal membaca file foto."));
        reader.readAsDataURL(file);
      });
      return {
        ok: true,
        dataUrl: rawDataUrl,
        width: origW,
        height: origH,
        fileName: file.name,
      };
    }

    const scale = maxEdge > STORAGE_MAX_EDGE ? STORAGE_MAX_EDGE / maxEdge : 1;
    const targetW = Math.max(1, Math.round(origW * scale));
    const targetH = Math.max(1, Math.round(origH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return {
        ok: false,
        error: "Browser gagal menyiapkan kanvas pemrosesan gambar.",
      };
    }

    ctx.drawImage(img, 0, 0, targetW, targetH);
    const compressedUrl = canvas.toDataURL("image/jpeg", 0.9);

    return {
      ok: true,
      dataUrl: compressedUrl,
      width: targetW,
      height: targetH,
      fileName: file.name,
    };
  } catch (err: unknown) {
    return {
      ok: false,
      error:
        err instanceof Error
          ? err.message
          : "File gambar tidak valid atau gagal diproses.",
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
