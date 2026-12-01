"use client";

import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { TopBar } from "@/components/ui/TopBar";
import { BeforeAfterSlider } from "@/components/ui/BeforeAfterSlider";
import {
  useStoredPhoto,
  useStoredPrediction,
  useStoredPreferences,
} from "@/lib/useStoredPhoto";
import { DEFAULT_USER_PHOTO, StoredPreferences } from "@/lib/photo";
import {
  FaceShapeType,
  HAIR_LENGTH_LABELS,
  HAIR_TEXTURE_LABELS,
  HairLength,
  HairTexture,
  RECOMMENDATIONS,
  getRecommendationById,
} from "@/data/recommendations";
import { getFaceShapeLabel } from "@/data/mock-scan";
import {
  ScoredRecommendation,
  rankRecommendations,
} from "@/lib/recommendationEngine";
import {
  TryOnMeta,
  extractTryOnMeta,
  getTryOnBadgeLabel,
  getTryOnFallbackNotice,
  getTryOnTechnicalCaption,
} from "@/lib/tryOnEngine";

type TryOnStatus = "idle" | "loading" | "success" | "error";
type ViewMode = "tryon" | "compare" | "reference";

interface TryOnCacheEntry {
  resultImage: string;
  warnings: string[];
  meta: TryOnMeta;
}

const attributeRows = [
  {
    id: "faceShape",
    label: "Bentuk Wajah",
    icon: (
      <svg
        className="h-5 w-5 text-[#6B4035]"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <path d="M4 8V6a2 2 0 0 1 2-2h2M4 16v2a2 2 0 0 0 2 2h2M16 4h2a2 2 0 0 1 2 2v2M16 20h2a2 2 0 0 0 2-2v-2" />
        <ellipse cx="12" cy="12" rx="4" ry="5" />
      </svg>
    ),
  },
  {
    id: "impression",
    label: "Kesan Utama",
    icon: (
      <svg
        className="h-5 w-5 text-[#6B4035]"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
      >
        <path d="M10 3L12 8.5L17.5 10.5L12 12.5L10 18L8 12.5L2.5 10.5L8 8.5L10 3Z" />
        <path
          d="M18 14L19 16.5L21.5 17.5L19 18.5L18 21L17 18.5L14.5 17.5L17 16.5L18 14Z"
          fill="currentColor"
        />
      </svg>
    ),
  },
  {
    id: "suitableFor",
    label: "Cocok Untuk",
    icon: (
      <svg
        className="h-5 w-5 text-[#6B4035]"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      >
        <path d="M3 18h18M4 15l-1-9 5 4 4-5 4 5 5-4-1 9H4z" />
      </svg>
    ),
  },
] as const;

export default function RecommendationTryOnPage() {
  return (
    <Suspense fallback={<div className="min-h-dvh w-full" />}>
      <TryOnDetailContent />
    </Suspense>
  );
}

function TryOnDetailContent() {
  const params = useParams();
  const router = useRouter();
  const searchParams = useSearchParams();
  const routeId = String(params.id);

  const userPhoto = useStoredPhoto(DEFAULT_USER_PHOTO);
  const prediction = useStoredPrediction();
  const savedPrefs = useStoredPreferences();

  const qLen = searchParams.get("length") as HairLength | "any" | null;
  const qTex = searchParams.get("texture") as HairTexture | "any" | null;
  const prefs: StoredPreferences = useMemo(
    () => ({
      hairLength: qLen || savedPrefs.hairLength,
      hairTexture: qTex || savedPrefs.hairTexture,
    }),
    [qLen, qTex, savedPrefs.hairLength, savedPrefs.hairTexture]
  );

  // Active hairstyle selection (derived cleanly without setState-in-effect)
  const [selectedOverride, setSelectedOverride] = useState<{
    base: string;
    id: string;
  } | null>(null);
  const activeId =
    selectedOverride?.base === routeId ? selectedOverride.id : routeId;
  const [showAllStyles, setShowAllStyles] = useState(false);

  // Virtual try-on state
  const [status, setStatus] = useState<TryOnStatus>("idle");
  const [resultImage, setResultImage] = useState<string | null>(null);
  const [tryOnWarnings, setTryOnWarnings] = useState<string[]>([]);
  const [tryOnMeta, setTryOnMeta] = useState<TryOnMeta | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("tryon");
  const [isPeekingOriginal, setIsPeekingOriginal] = useState(false);
  const [isResetOriginal, setIsResetOriginal] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(false);

  // Cache per-photo agar ganti hairstyle bolak-balik tidak memanggil ulang backend
  const tryOnCacheRef = useRef<{
    photo: string;
    entries: Map<string, TryOnCacheEntry>;
  }>({
    photo: "",
    entries: new Map(),
  });
  const abortRef = useRef<AbortController | null>(null);

  const currentFallback =
    getRecommendationById(activeId) || RECOMMENDATIONS[0];
  const activeFaceShape = (prediction?.face_shape ||
    currentFallback.faceShape) as FaceShapeType;
  const activeConfidence = prediction
    ? prediction.confidence <= 1
      ? prediction.confidence
      : prediction.confidence / 100
    : 0.9;

  // Semua gaya terurut berdasarkan kecocokan AI + filter pengguna
  const rankedAll: ScoredRecommendation[] = useMemo(
    () => rankRecommendations(activeFaceShape, activeConfidence, prefs),
    [activeFaceShape, activeConfidence, prefs]
  );

  // Top-3 utama (selalu sertakan activeId jika user datang dari redirect langsung)
  const topGroup: ScoredRecommendation[] = useMemo(() => {
    const top3 = rankedAll.slice(0, 3);
    if (top3.some((item) => item.id === activeId)) {
      return top3;
    }
    const target = rankedAll.find((item) => item.id === activeId);
    return target ? [target, ...top3.slice(0, 2)] : top3;
  }, [rankedAll, activeId]);

  const carouselItems = showAllStyles ? rankedAll : topGroup;
  const activeIndex = Math.max(
    carouselItems.findIndex((item) => item.id === activeId),
    0
  );
  const rec =
    carouselItems.find((item) => item.id === activeId) ||
    rankedAll.find((item) => item.id === activeId) ||
    rankedAll[0];

  // Eksekusi compositing virtual hairstyle try-on via POST /try-on
  const runTryOn = useCallback(
    async (hairstyleId: string, forceRefresh = false) => {
      // Invalidasi cache jika userPhoto berubah
      if (tryOnCacheRef.current.photo !== userPhoto) {
        tryOnCacheRef.current = { photo: userPhoto, entries: new Map() };
      }

      const cached = tryOnCacheRef.current.entries.get(hairstyleId);
      if (cached && !forceRefresh) {
        setResultImage(cached.resultImage);
        setTryOnWarnings(cached.warnings);
        setTryOnMeta(cached.meta);
        setErrorMsg(null);
        setStatus("success");
        return;
      }

      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      setStatus("loading");
      setErrorMsg(null);
      setTryOnWarnings([]);
      setTryOnMeta(null);

      try {
        const photoRes = await fetch(userPhoto);
        const rawBlob = await photoRes.blob();
        const uploadFile = new File(
          [rawBlob],
          "user-photo.jpg",
          { type: rawBlob.type && rawBlob.type.startsWith("image/") ? rawBlob.type : "image/jpeg" }
        );

        const form = new FormData();
        form.append("file", uploadFile);
        form.append("hairstyle_id", hairstyleId);

        const apiUrl =
          process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

        const res = await fetch(`${apiUrl}/try-on`, {
          method: "POST",
          body: form,
          signal: ctrl.signal,
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => null);
          throw new Error(
            errData?.detail ||
              `Server mengembalikan status ${res.status}. Visualisasi gagal diproses.`
          );
        }

        const data = await res.json();
        if (!data?.success || !data?.result_image) {
          throw new Error(
            data?.error || "Hasil visualisasi tidak valid dari server."
          );
        }

        const warnings: string[] = Array.isArray(data.warnings)
          ? data.warnings
          : [];
        const meta = extractTryOnMeta(data);

        tryOnCacheRef.current.entries.set(hairstyleId, {
          resultImage: data.result_image,
          warnings,
          meta,
        });

        setResultImage(data.result_image);
        setTryOnWarnings(warnings);
        setTryOnMeta(meta);
        setStatus("success");
      } catch (err: unknown) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "Tidak dapat terhubung ke server AI untuk memproses virtual try-on.";
        setErrorMsg(message);
        setStatus("error");
      }
    },
    [userPhoto]
  );

  // Otomatis jalankan try-on saat activeId / userPhoto berubah
  useEffect(() => {
    if (!activeId) return;
    const timer = setTimeout(() => {
      void runTryOn(activeId);
    }, 0);
    return () => {
      clearTimeout(timer);
    };
  }, [activeId, runTryOn]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleSelectStyle = (nextId: string) => {
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    if (viewMode === "reference") {
      setViewMode("tryon");
    }
    setSelectedOverride({ base: routeId, id: nextId });
  };

  const handlePrevStyle = () => {
    if (carouselItems.length <= 1) return;
    const prevIdx =
      (activeIndex - 1 + carouselItems.length) % carouselItems.length;
    handleSelectStyle(carouselItems[prevIdx].id);
  };

  const handleNextStyle = () => {
    if (carouselItems.length <= 1) return;
    const nextIdx = (activeIndex + 1) % carouselItems.length;
    handleSelectStyle(carouselItems[nextIdx].id);
  };

  const handleResetToOriginal = () => {
    setIsResetOriginal(true);
    setIsPeekingOriginal(false);
    setViewMode("tryon");
  };

  const handleReapplyStyle = () => {
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    void runTryOn(activeId);
  };

  const handleDownload = () => {
    if (!resultImage || status !== "success") return;
    const link = document.createElement("a");
    link.href = resultImage;
    link.download = `mona-salon-tryon-${rec.id}.jpg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const displayFaceLabel = getFaceShapeLabel(activeFaceShape);
  const faceCompatPct = Math.round(
    (rec.faceShapeCompatibility[activeFaceShape] ??
      rec.faceShapeCompatibility[rec.faceShape] ??
      0.92) * 100
  );

  const values = {
    faceShape: displayFaceLabel,
    impression: rec.mainImpression,
    suitableFor: rec.suitableFor,
  };

  const canCompare = status === "success" && Boolean(resultImage) && !isResetOriginal;
  const fallbackNotice =
    status === "success" && !isResetOriginal
      ? getTryOnFallbackNotice(tryOnMeta)
      : null;
  const displayNotices = fallbackNotice
    ? [...tryOnWarnings, fallbackNotice]
    : tryOnWarnings;
  const technicalCaption = getTryOnTechnicalCaption(
    status === "success" && !isResetOriginal ? tryOnMeta : null
  );

  return (
    <section className="screen-fade relative min-h-dvh w-full pb-[calc(2.5rem+env(safe-area-inset-bottom))]">
      <img
        src="/assets/botanical-leaves.png"
        alt=""
        className="pointer-events-none absolute right-0 top-0 z-0 h-auto w-[112px] max-w-[30vw]"
      />

      <TopBar
        onBack={() => router.push("/results")}
        label="Kembali ke Hasil Analisis"
      />

      {/* =================================================================== */}
      {/* D. VIRTUAL HAIRSTYLE TRY-ON STAGE                                   */}
      {/* =================================================================== */}
      <div className="relative z-10 mt-4 px-4 text-center">
        <span className="inline-flex items-center rounded-full bg-[#F3D9D6] px-3 py-0.5 font-body text-[11px] font-bold text-[#6B4035]">
          Bentuk Wajah: {displayFaceLabel}
        </span>
        <h2 className="mt-1.5 font-heading text-[24px] font-bold leading-tight text-[#000000]">
          Virtual Hairstyle Try-On
        </h2>
        <p className="mt-0.5 font-body text-[12.5px] text-[#6B4035]">
          Mencoba gaya rambut{" "}
          <span className="font-bold text-[#35231E]">{rec.name}</span> (
          {rec.calculatedScore}% Match)
        </p>
      </div>

      {/* View Mode Tabs: Try-On | Bandingkan (Slider) | Referensi Salon */}
      <div className="relative z-10 mt-3 px-4">
        <div className="grid grid-cols-3 gap-1.5 rounded-full border border-[#D3A39D]/70 bg-[#F6E6E3] p-1">
          <button
            type="button"
            onClick={() => {
              setViewMode("tryon");
              setIsResetOriginal(false);
            }}
            className={`rounded-full py-1.5 font-body text-[11.5px] font-semibold transition ${
              viewMode === "tryon"
                ? "bg-[#6B4035] text-white shadow-xs"
                : "text-[#6B4035] hover:bg-[#F3D9D6]"
            }`}
          >
            Hasil Try-On
          </button>
          <button
            type="button"
            disabled={!canCompare}
            onClick={() => setViewMode("compare")}
            className={`rounded-full py-1.5 font-body text-[11.5px] font-semibold transition disabled:opacity-45 ${
              viewMode === "compare"
                ? "bg-[#6B4035] text-white shadow-xs"
                : "text-[#6B4035] hover:bg-[#F3D9D6]"
            }`}
          >
            Before / After
          </button>
          <button
            type="button"
            onClick={() => setViewMode("reference")}
            className={`rounded-full py-1.5 font-body text-[11.5px] font-semibold transition ${
              viewMode === "reference"
                ? "bg-[#6B4035] text-white shadow-xs"
                : "text-[#6B4035] hover:bg-[#F3D9D6]"
            }`}
          >
            Foto Referensi
          </button>
        </div>
      </div>

      {/* Try-On / Slider / Reference Portrait Frame */}
      <div className="relative z-10 mt-3 px-4">
        {viewMode === "compare" && canCompare && resultImage ? (
          <BeforeAfterSlider
            beforeSrc={userPhoto}
            afterSrc={resultImage}
            beforeLabel="Foto Asli"
            afterLabel={rec.name}
            aspectClassName="aspect-[3/4]"
          />
        ) : (
          <div className="relative aspect-[3/4] w-full overflow-hidden rounded-[20px] bg-[#DFDBD8] shadow-sm">
            {viewMode === "reference" ? (
              <button
                type="button"
                onClick={() => setPreviewOpen(true)}
                aria-label="Perbesar Gambar Referensi"
                className="group relative block h-full w-full focus:outline-none"
              >
                <img
                  src={rec.detailImage}
                  alt={rec.name}
                  className="h-full w-full object-cover transition duration-200 group-hover:scale-[1.02]"
                />
                <span className="absolute left-3 top-3 rounded-full bg-black/55 px-2.5 py-1 font-body text-[10px] font-bold text-white backdrop-blur-xs">
                  Referensi Salon: {rec.name}
                </span>
                <span className="absolute bottom-3 right-3 rounded-full bg-black/55 px-3 py-1 font-body text-[10.5px] font-semibold text-white backdrop-blur-xs">
                  Perbesar Gambar
                </span>
              </button>
            ) : (
              <>
                {/* Foto Asli Pengguna */}
                <img
                  src={userPhoto}
                  alt="Foto Wajah Asli"
                  className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${
                    isResetOriginal ||
                    isPeekingOriginal ||
                    status !== "success"
                      ? "opacity-100"
                      : "opacity-0"
                  }`}
                />

                {/* Foto Hasil Virtual Try-On */}
                {resultImage && !isResetOriginal && (
                  <img
                    src={resultImage}
                    alt={`Visualisasi ${rec.name} pada foto Anda`}
                    className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${
                      !isPeekingOriginal && status === "success"
                        ? "opacity-100"
                        : "opacity-0"
                    }`}
                  />
                )}

                {/* Loading Overlay */}
                {status === "loading" && (
                  <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#35231E]/45 px-6 text-center backdrop-blur-[2px]">
                    <div className="h-11 w-11 animate-spin rounded-full border-4 border-white/85 border-t-transparent" />
                    <p className="mt-3.5 font-body text-[13px] font-bold text-white">
                      Menerapkan {rec.name}...
                    </p>
                    <p className="mt-1 font-body text-[11px] text-white/80">
                      Memproses penyesuaian gaya rambut dengan AI
                    </p>
                  </div>
                )}

                {/* Top Badges */}
                <div className="absolute inset-x-3 top-3 z-10 flex items-center justify-between gap-2">
                  <span
                    className={`inline-flex items-center rounded-full px-2.5 py-1 font-body text-[10px] font-bold text-white backdrop-blur-xs ${
                      isResetOriginal || isPeekingOriginal
                        ? "bg-[#35231E]/75"
                        : "bg-[#6B4035]/85"
                    }`}
                  >
                    {isResetOriginal
                      ? "Foto Asli (Direset)"
                      : isPeekingOriginal
                      ? "Foto Asli"
                      : status === "success"
                      ? `Try-On: ${rec.name}`
                      : "Foto Anda"}
                  </span>

                  {status === "success" &&
                    !isResetOriginal &&
                    !isPeekingOriginal &&
                    tryOnMeta && (
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-1 font-body text-[10px] font-bold text-white backdrop-blur-xs ${
                          tryOnMeta.engine === "generative_ai"
                            ? "bg-[#8B4D3B]/90"
                            : "bg-[#35231E]/75"
                        }`}
                      >
                        {getTryOnBadgeLabel(tryOnMeta)}
                      </span>
                    )}
                </div>

                {/* Quick Peek Original OR Reapply Toggle */}
                {status === "success" && resultImage && (
                  <div className="absolute bottom-3 right-3 z-10 flex gap-2">
                    {isResetOriginal ? (
                      <button
                        type="button"
                        onClick={handleReapplyStyle}
                        className="rounded-full bg-[#6B4035] px-3.5 py-1.5 font-body text-[11px] font-bold text-white shadow-md transition hover:bg-[#583329]"
                      >
                        Terapkan {rec.name}
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setIsPeekingOriginal((v) => !v)}
                        className="rounded-full bg-black/60 px-3 py-1.5 font-body text-[11px] font-bold text-white shadow-md backdrop-blur-xs transition hover:bg-black/75"
                      >
                        {isPeekingOriginal ? "Lihat Hasil Try-On" : "Lihat Foto Asli"}
                      </button>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* Warnings & Fallback Notices */}
        {status === "success" && displayNotices.length > 0 && viewMode !== "reference" && (
          <div className="mt-2.5 space-y-1 rounded-[10px] border border-[#E5B887] bg-[#FFF5E8] px-3 py-2 text-[11px] leading-snug text-[#7A4B16]">
            {displayNotices.map((w, i) => (
              <p key={i}>{w}</p>
            ))}
          </div>
        )}

        {/* Error Handling UI */}
        {status === "error" && errorMsg && (
          <div
            role="alert"
            className="mt-3 rounded-[14px] border border-[#E04C5B]/35 bg-[#FFF0F1] px-4 py-3"
          >
            <p className="font-heading text-[13.5px] font-bold text-[#E04C5B]">
              Visualisasi Virtual Try-On Gagal
            </p>
            <p className="mt-0.5 font-body text-[12px] leading-snug text-[#7A2030]">
              {errorMsg}
            </p>
            <div className="mt-2.5 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => void runTryOn(activeId, true)}
                className="font-body text-[12px] font-bold text-[#6B4035] underline"
              >
                Coba Lagi
              </button>
              <button
                type="button"
                onClick={() => router.push("/upload")}
                className="font-body text-[12px] font-semibold text-[#7A2030] underline"
              >
                Upload Foto Lain
              </button>
            </div>
          </div>
        )}

        {/* Honest Technical Caption */}
        <p className="mt-2 text-center font-body text-[10.5px] leading-snug text-[#8D6B62]">
          {technicalCaption}
        </p>
      </div>

      {/* Compact Action Bar: Previous | Reset | Download | Next */}
      <div className="relative z-10 mt-3 px-4">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handlePrevStyle}
            aria-label="Gaya Rambut Sebelumnya"
            title="Sebelumnya"
            className="btn-secondary flex h-[40px] w-[42px] shrink-0 items-center justify-center rounded-full font-body text-[14px] font-bold"
          >
            ←
          </button>

          <button
            type="button"
            disabled={status === "loading"}
            onClick={
              isResetOriginal ? handleReapplyStyle : handleResetToOriginal
            }
            className="btn-secondary flex h-[40px] flex-1 items-center justify-center rounded-full px-3 font-body text-[12px] font-semibold disabled:opacity-50"
          >
            {isResetOriginal ? "Terapkan Ulang" : "Reset Asli"}
          </button>

          <button
            type="button"
            disabled={!resultImage || status !== "success"}
            onClick={handleDownload}
            className="btn-primary flex h-[40px] flex-1 items-center justify-center gap-1.5 rounded-full px-3 font-body text-[12px] font-semibold shadow-sm disabled:cursor-not-allowed disabled:opacity-45"
          >
            <svg
              className="h-4 w-4 shrink-0"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7 10 12 15 17 10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            <span>Download</span>
          </button>

          <button
            type="button"
            onClick={handleNextStyle}
            aria-label="Gaya Rambut Selanjutnya"
            title="Selanjutnya"
            className="btn-secondary flex h-[40px] w-[42px] shrink-0 items-center justify-center rounded-full font-body text-[14px] font-bold"
          >
            →
          </button>
        </div>
      </div>

      {/* =================================================================== */}
      {/* C. INTERACTIVE HAIRSTYLE SELECTOR CAROUSEL                          */}
      {/* =================================================================== */}
      <div className="relative z-10 mt-5 px-4">
        <div className="flex items-center justify-between">
          <h3 className="font-heading text-[16px] font-bold text-[#000000]">
            Pilih Gaya Rambut untuk Dicoba
          </h3>
          <button
            type="button"
            onClick={() => setShowAllStyles((v) => !v)}
            className="font-body text-[11px] font-semibold text-[#6B4035] underline"
          >
            {showAllStyles ? "Tampilkan Top-3" : `Lihat Semua (${rankedAll.length})`}
          </button>
        </div>

        <div className="mt-2.5 flex gap-2.5 overflow-x-auto pb-2">
          {carouselItems.map((item, idx) => {
            const isActive = item.id === rec.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectStyle(item.id)}
                className={`relative flex w-[84px] shrink-0 flex-col overflow-hidden rounded-[12px] border-2 bg-[#FFFDF9] text-left transition ${
                  isActive
                    ? "border-[#6B4035] shadow-md ring-1 ring-[#6B4035]/30"
                    : "border-[#E9C7C3]/70 opacity-80 hover:opacity-100"
                }`}
              >
                <div className="relative h-[88px] w-full overflow-hidden bg-[#DFDBD8]">
                  <img
                    src={item.previewImage}
                    alt={item.name}
                    className="h-full w-full object-cover"
                    loading="lazy"
                  />
                  {idx < 3 && (
                    <span className="absolute left-1 top-1 rounded-full bg-[#6B4035]/90 px-1.5 py-0.5 font-body text-[8.5px] font-bold text-white">
                      #{idx + 1}
                    </span>
                  )}
                </div>
                <div className="p-1.5 text-center">
                  <p
                    className={`truncate font-heading text-[11px] font-bold leading-tight ${
                      isActive ? "text-[#6B4035]" : "text-[#35231E]"
                    }`}
                  >
                    {item.name}
                  </p>
                  <p className="mt-0.5 font-body text-[9.5px] font-semibold text-[#8D6B62]">
                    {item.calculatedScore}% Match
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* =================================================================== */}
      {/* DETAIL INFORMASI GAYA RAMBUT TERPILIH (DIPERTAHANKAN UTUH)          */}
      {/* =================================================================== */}
      <div className="relative z-10 mt-4 px-4">
        <div className="card-surface p-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-heading text-[22px] font-bold leading-tight text-[#6B4035]">
                {rec.name}
              </h3>
              <p className="mt-1 font-body text-[12px] leading-[1.5] text-[#000000]">
                {rec.tagline}
              </p>
            </div>
            <span className="shrink-0 rounded-full bg-[#F3D9D6] px-2.5 py-0.5 font-body text-[11px] font-bold text-[#6B4035]">
              {rec.calculatedScore}% Match
            </span>
          </div>

          {/* 3 Attribute Rows */}
          <div className="mt-3.5 grid grid-cols-1 gap-2.5 border-t border-[#E9C7C3]/50 pt-3">
            {attributeRows.map((row) => (
              <div key={row.id} className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#F3D9D6]">
                  {row.icon}
                </div>
                <div className="leading-tight">
                  <div className="font-body text-[10.5px] font-bold text-[#35231E]">
                    {row.label}
                  </div>
                  <div className="font-body text-[11px] text-[#6B4035]">
                    {values[row.id]}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Card 1: Karakteristik Gaya */}
      <div className="relative z-10 mt-4 px-4">
        <div className="card-surface p-4">
          <h3 className="font-heading text-[18px] font-bold text-[#000000]">
            Karakteristik Gaya
          </h3>
          <ul className="mt-2.5 list-disc space-y-1.5 pl-5 font-body text-[12px] text-[#000000]">
            {rec.characteristics.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Card 2: Analisis Kesesuaian Multi-Kriteria AI */}
      <div className="relative z-10 mt-4 px-4">
        <div className="card-surface p-4">
          <div className="flex items-center justify-between">
            <h3 className="font-heading text-[17px] font-bold text-[#000000]">
              Analisis Kesesuaian AI
            </h3>
            <span className="rounded-full bg-[#F3D9D6] px-2.5 py-0.5 text-[11px] font-bold text-[#6B4035]">
              {rec.calculatedScore}% Match
            </span>
          </div>
          <div className="mt-3 space-y-2 border-t border-[#E9C7C3]/50 pt-2.5 text-[12px]">
            <div className="flex items-center justify-between text-[#35231E]">
              <span>Kesesuaian Wajah {displayFaceLabel}:</span>
              <span className="font-bold text-[#6B4035]">{faceCompatPct}%</span>
            </div>
            <div className="flex items-center justify-between text-[#35231E]">
              <span>Target Panjang Rambut:</span>
              <span className="font-bold text-[#6B4035]">
                {HAIR_LENGTH_LABELS[rec.hairLength]}
              </span>
            </div>
            <div className="flex items-center justify-between text-[#35231E]">
              <span>Tekstur Rambut:</span>
              <span className="font-bold text-[#6B4035]">
                {rec.hairTextures.map((t) => HAIR_TEXTURE_LABELS[t]).join(", ")}
              </span>
            </div>
            {rec.matchReasons.length > 0 && (
              <div className="pt-1 text-[11.5px] leading-snug text-[#6B4035]">
                {rec.matchReasons.join(" • ")}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Card 3: Tips Styling */}
      <div className="relative z-10 mt-4 px-4">
        <div className="card-surface p-4">
          <h3 className="font-heading text-[18px] font-bold text-[#000000]">
            Tips Styling
          </h3>
          <ul className="mt-2.5 list-disc space-y-1.5 pl-5 font-body text-[12px] text-[#000000]">
            {rec.stylingTips.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* IMAGE PREVIEW MODAL (untuk Foto Referensi) */}
      {previewOpen && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-[#FAF3EC]/65 px-6 backdrop-blur-[5px]">
          <div className="relative aspect-[361/433] w-[361px] max-w-full overflow-hidden rounded-[14px] bg-[#DFDBD8] shadow-2xl">
            <img
              src={rec.detailImage}
              alt={rec.name}
              className="h-full w-full object-cover"
            />
            <button
              type="button"
              onClick={() => setPreviewOpen(false)}
              aria-label="Tutup Preview Gambar"
              className="absolute right-4 top-3.5 flex h-[42px] w-[42px] items-center justify-center rounded-full bg-[#F3D9D6] shadow-md transition hover:bg-[#EBC5C1]"
            >
              <svg
                className="h-6 w-6 text-[#000000]"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              >
                <line x1="6" y1="6" x2="18" y2="18" />
                <line x1="18" y1="6" x2="6" y2="18" />
              </svg>
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
