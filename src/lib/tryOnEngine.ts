export type TryOnEngine = "generative_ai" | "compositing";

export interface TryOnMeta {
  engine: TryOnEngine;
  provider: string | null;
  method: string;
  model: string | null;
  fallbackUsed: boolean;
  fallbackReason: string | null;
}

interface RawTryOnEngineInfo {
  engine?: unknown;
  provider?: unknown;
  model?: unknown;
  fallback_used?: unknown;
  fallback_reason?: unknown;
}

export interface RawTryOnResponse {
  engine?: unknown;
  provider?: unknown;
  method?: unknown;
  model?: unknown;
  fallback_used?: unknown;
  fallback_reason?: unknown;
  engine_info?: RawTryOnEngineInfo | null;
}

const PROVIDER_LABELS: Record<string, string> = {
  relayrouter: "RelayRouter",
  fal_ai: "fal.ai",
  replicate: "Replicate",
  google_gemini_api: "Gemini",
  local_mediapipe: "MediaPipe Lokal",
};

export function getProviderDisplayName(provider: string | null): string {
  if (!provider) return "AI Generatif";
  return PROVIDER_LABELS[provider] || provider;
}

/**
 * Ekstrak metadata metode try-on aktual dari response POST /try-on
 * (`generative_ai` vs `compositing`, provider aktif, serta alasan fallback jika ada).
 */
export function extractTryOnMeta(data: RawTryOnResponse): TryOnMeta {
  const info = data.engine_info ?? {};
  const rawEngine = data.engine ?? info.engine;
  const rawMethod =
    typeof data.method === "string"
      ? data.method
      : "landmark_hair_segmentation_compositing";

  const engine: TryOnEngine =
    rawEngine === "generative_ai" || rawMethod.endsWith("_image_editing")
      ? "generative_ai"
      : "compositing";

  const rawProvider = data.provider ?? info.provider;
  const provider =
    typeof rawProvider === "string" && rawProvider ? rawProvider : null;

  const rawModel = data.model ?? info.model;
  const model = typeof rawModel === "string" && rawModel ? rawModel : null;

  const fallbackUsed = Boolean(data.fallback_used ?? info.fallback_used);
  const rawReason = data.fallback_reason ?? info.fallback_reason;
  const fallbackReason =
    typeof rawReason === "string" && rawReason ? rawReason : null;

  return {
    engine,
    provider,
    method: rawMethod,
    model,
    fallbackUsed,
    fallbackReason,
  };
}

/** Label singkat untuk badge pada viewport foto try-on. */
export function getTryOnBadgeLabel(meta: TryOnMeta | null): string {
  if (!meta) return "Mode Hybrid";
  return meta.engine === "generative_ai" ? "AI Generatif" : "Compositing Lokal";
}

/**
 * Pesan pemberitahuan ramah apabila provider AI generatif aktif namun harus beralih
 * otomatis ke compositing lokal karena kuota/saldo habis, offline, atau API key bermasalah.
 */
export function getTryOnFallbackNotice(meta: TryOnMeta | null): string | null {
  if (!meta || meta.engine !== "compositing" || !meta.fallbackUsed) {
    return null;
  }

  const provName = getProviderDisplayName(
    meta.provider && meta.provider !== "local_mediapipe"
      ? meta.provider
      : "fal_ai"
  );

  switch (meta.fallbackReason) {
    case "quota_exceeded":
      return `Saldo atau kuota API ${provName} sedang penuh/habis. Visualisasi dialihkan otomatis ke compositing lokal MediaPipe.`;
    case "network_error":
      return `Koneksi ke API ${provName} sedang tidak tersedia atau timeout. Visualisasi dialihkan otomatis ke compositing lokal MediaPipe.`;
    case "invalid_api_key":
      return `API key ${provName} belum valid atau ditolak server. Visualisasi dialihkan otomatis ke compositing lokal MediaPipe.`;
    case "api_error":
      return `API ${provName} belum dapat memproses gambar ini saat ini. Visualisasi dialihkan otomatis ke compositing lokal MediaPipe.`;
    default:
      return null;
  }
}

/** Penjelasan teknis jujur di bawah viewport sesuai metode & provider aktual. */
export function getTryOnTechnicalCaption(meta: TryOnMeta | null): string {
  if (!meta) {
    return "Visualisasi try-on berjalan dalam mode hybrid (AI generatif atau compositing lokal MediaPipe).";
  }

  if (meta.engine === "generative_ai") {
    const provName = getProviderDisplayName(meta.provider);
    const modelLabel = meta.model || "image-edit";
    return `Visualisasi dihasilkan oleh AI generatif (${modelLabel} via ${provName}) berdasarkan foto Anda dan referensi gaya salon.`;
  }

  if (meta.fallbackReason === "no_api_key") {
    return "Visualisasi menggunakan image compositing lokal berbasis segmentasi rambut dan facial landmark MediaPipe (API key AI belum dikonfigurasi).";
  }

  if (meta.fallbackUsed) {
    return "Visualisasi menggunakan image compositing lokal berbasis segmentasi rambut dan facial landmark MediaPipe (mode fallback otomatis).";
  }

  return "Visualisasi menggunakan image compositing lokal berbasis segmentasi rambut dan facial landmark MediaPipe.";
}

/** Mengambil base URL backend tanpa trailing slash agar fetch `/predict` & `/try-on` selalu valid. */
export function getApiBaseUrl(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
  return raw.trim().replace(/\/+$/, "");
}
