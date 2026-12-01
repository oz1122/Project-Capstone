"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { TopBar } from "@/components/ui/TopBar";
import { BeforeAfterSlider } from "@/components/ui/BeforeAfterSlider";
import {
  useStoredPhoto,
  useStoredPrediction,
  useStoredPreferences,
} from "@/lib/useStoredPhoto";
import { DEFAULT_USER_PHOTO, storePreferences } from "@/lib/photo";
import { getFaceShapeDescription, getFaceShapeLabel } from "@/data/mock-scan";
import {
  FaceShapeType,
  HAIR_LENGTH_LABELS,
  HAIR_TEXTURE_LABELS,
  HairLength,
  HairTexture,
} from "@/data/recommendations";
import {
  rankRecommendations,
  ScoredRecommendation,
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

function FaceShapeIcon({ shape }: { shape: string }) {
  const s = shape.toLowerCase();

  return (
    <svg
      className="h-12 w-12 shrink-0 text-[#6B4035]"
      viewBox="0 0 100 100"
      fill="none"
      stroke="currentColor"
      strokeWidth="4"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M18 30V23C18 19.5 20.5 17 24 17H31" />
      <path d="M69 17H76C79.5 17 82 19.5 82 23V30" />
      <path d="M18 70V77C18 80.5 20.5 83 24 83H31" />
      <path d="M69 83H76C79.5 83 82 80.5 82 77V70" />

      {s === "round" && <circle cx="50" cy="50" r="23" strokeWidth="3.5" />}
      {s === "square" && (
        <rect x="29" y="27" width="42" height="46" rx="8" strokeWidth="3.5" />
      )}
      {s === "heart" && (
        <path
          d="M32 35 C32 24, 46 24, 50 31 C54 24, 68 24, 68 35 C68 49, 57 63, 50 73 C43 63, 32 49, 32 35 Z"
          strokeWidth="3.2"
        />
      )}
      {s === "oblong" && (
        <rect x="33" y="24" width="34" height="52" rx="15" strokeWidth="3.5" />
      )}
      {s !== "round" && s !== "square" && s !== "heart" && s !== "oblong" && (
        <ellipse cx="50" cy="50" rx="20" ry="26" strokeWidth="3.5" />
      )}

      <ellipse cx="43" cy="46" rx="2" ry="2.8" fill="currentColor" stroke="none" />
      <ellipse cx="57" cy="46" rx="2" ry="2.8" fill="currentColor" stroke="none" />
      <path d="M45 59C48 62 52 62 55 59" strokeWidth="2.8" />
    </svg>
  );
}

export default function ResultsPage() {
  const router = useRouter();
  const userPhoto = useStoredPhoto(DEFAULT_USER_PHOTO);
  const prediction = useStoredPrediction();
  const savedPrefs = useStoredPreferences();

  const [selectedIndex, setSelectedIndex] = useState(0);
  const [status, setStatus] = useState<TryOnStatus>("idle");
  const [resultImage, setResultImage] = useState<string | null>(null);
  const [tryOnWarnings, setTryOnWarnings] = useState<string[]>([]);
  const [tryOnMeta, setTryOnMeta] = useState<TryOnMeta | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("tryon");
  const [isPeekingOriginal, setIsPeekingOriginal] = useState(false);
  const [isResetOriginal, setIsResetOriginal] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(false);

  const tryOnCacheRef = useRef<{
    photo: string;
    entries: Map<string, TryOnCacheEntry>;
  }>({
    photo: "",
    entries: new Map(),
  });
  const abortRef = useRef<AbortController | null>(null);

  const hairLength = savedPrefs.hairLength;
  const hairTexture = savedPrefs.hairTexture;

  const faceShape = (prediction?.face_shape || "Oval") as FaceShapeType;
  const hasRealConfidence = typeof prediction?.confidence === "number";
  const confidencePercent = hasRealConfidence
    ? prediction!.confidence <= 1
      ? Math.round(prediction!.confidence * 100)
      : Math.round(prediction!.confidence)
    : null;

  const shapeLabel = getFaceShapeLabel(faceShape);
  const shapeDesc = getFaceShapeDescription(faceShape);

  const rankedRecommendations: ScoredRecommendation[] = useMemo(
    () =>
      rankRecommendations(
        faceShape,
        confidencePercent !== null ? confidencePercent / 100 : 0.9,
        { hairLength, hairTexture }
      ),
    [faceShape, confidencePercent, hairLength, hairTexture]
  );

  const top3 = useMemo(
    () => rankedRecommendations.slice(0, 3),
    [rankedRecommendations]
  );
  const safeIndex =
    selectedIndex >= 0 && selectedIndex < top3.length ? selectedIndex : 0;
  const selectedRec = top3[safeIndex] || top3[0];
  const activeStyleId = selectedRec?.id || "";

  const analysisWarnings = useMemo(() => {
    const list: string[] = [...(prediction?.quality_warnings || [])];
    if (
      prediction?.faces_detected &&
      prediction.faces_detected > 1 &&
      !list.some((w) => w.toLowerCase().includes("wajah"))
    ) {
      list.push(
        `Terdeteksi ${prediction.faces_detected} wajah pada foto. Analisis difokuskan pada wajah utama.`
      );
    }
    return list;
  }, [prediction]);

  const updateLength = (next: HairLength | "any") => {
    setSelectedIndex(0);
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    storePreferences({ hairLength: next, hairTexture });
  };

  const updateTexture = (next: HairTexture | "any") => {
    setSelectedIndex(0);
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    storePreferences({ hairLength, hairTexture: next });
  };

  const resetFilters = () => {
    setSelectedIndex(0);
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    storePreferences({ hairLength: "any", hairTexture: "any" });
  };

  const runTryOn = useCallback(
    async (hairstyleId: string, forceRefresh = false) => {
      if (!hairstyleId) return;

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
        const uploadFile = new File([rawBlob], "user-photo.jpg", {
          type:
            rawBlob.type && rawBlob.type.startsWith("image/")
              ? rawBlob.type
              : "image/jpeg",
        });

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

        const warns: string[] = Array.isArray(data.warnings)
          ? data.warnings
          : [];
        const meta = extractTryOnMeta(data);

        tryOnCacheRef.current.entries.set(hairstyleId, {
          resultImage: data.result_image,
          warnings: warns,
          meta,
        });

        setResultImage(data.result_image);
        setTryOnWarnings(warns);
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

  // Langsung jalankan virtual try-on saat masuk /results atau berganti gaya rambut
  useEffect(() => {
    if (!activeStyleId) return;
    const timer = setTimeout(() => {
      void runTryOn(activeStyleId);
    }, 0);
    return () => {
      clearTimeout(timer);
    };
  }, [activeStyleId, runTryOn]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleSelectCard = (index: number) => {
    setSelectedIndex(index);
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    if (viewMode === "reference") {
      setViewMode("tryon");
    }
  };

  const handleResetToOriginal = () => {
    setIsResetOriginal(true);
    setIsPeekingOriginal(false);
    setViewMode("tryon");
  };

  const handleReapplyStyle = () => {
    setIsResetOriginal(false);
    setIsPeekingOriginal(false);
    if (activeStyleId) {
      void runTryOn(activeStyleId);
    }
  };

  const handleDownload = () => {
    if (!resultImage || status !== "success" || !selectedRec) return;
    const link = document.createElement("a");
    link.href = resultImage;
    link.download = `mona-salon-tryon-${selectedRec.id}.jpg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const canCompare =
    status === "success" && Boolean(resultImage) && !isResetOriginal;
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

  const faceCompatPct = selectedRec
    ? Math.round(
        (selectedRec.faceShapeCompatibility[faceShape] ??
          selectedRec.faceShapeCompatibility[selectedRec.faceShape] ??
          0.92) * 100
      )
    : 92;

  return (
    <section className="screen-fade relative min-h-dvh w-full pb-[calc(2.5rem+env(safe-area-inset-bottom))]">
      <img
        src="/assets/botanical-leaves.png"
        alt=""
        className="pointer-events-none absolute right-0 top-0 z-0 h-auto w-[108px] max-w-[28vw]"
      />

      <TopBar onBack={() => router.push("/preview")} label="Kembali ke Preview" />

      {/* Title */}
      <div className="relative z-10 mt-3 px-4 text-center">
        <h2 className="font-heading text-[22px] font-bold leading-tight text-[#000000]">
          Hasil Analisis &amp; Virtual Try-On
        </h2>
      </div>

      {/* Ringkasan Bentuk Wajah (Ringkas & Rapi) */}
      <div className="relative z-10 mt-3 px-4">
        <div className="card-surface p-3.5">
          <div className="flex items-start gap-3">
            <FaceShapeIcon shape={faceShape} />
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex items-baseline gap-1.5">
                  <span className="font-body text-[11px] font-semibold text-[#8D6B62]">
                    Bentuk Wajah:
                  </span>
                  <span className="font-heading text-[18px] font-bold text-[#000000]">
                    {shapeLabel}
                  </span>
                </div>
                {confidencePercent !== null && (
                  <span className="rounded-full bg-[#F3D9D6] px-2.5 py-0.5 font-body text-[11px] font-bold text-[#6B4035]">
                    {confidencePercent}% Cocok
                  </span>
                )}
              </div>

              <p className="mt-1 font-body text-[12px] leading-[1.45] text-[#35231E]">
                {shapeDesc}
              </p>
            </div>
          </div>

          {(prediction?.needs_review || analysisWarnings.length > 0) && (
            <div className="mt-2.5 space-y-1 rounded-[10px] border border-[#E5B887] bg-[#FFF5E8] px-3 py-2 text-[11px] leading-snug text-[#7A4B16]">
              {analysisWarnings.length > 0 ? (
                analysisWarnings.map((w, idx) => <p key={idx}>{w}</p>)
              ) : (
                <p>
                  Keyakinan prediksi sedang. Foto menghadap lurus dengan
                  pencahayaan merata dapat meningkatkan akurasi.
                </p>
              )}
            </div>
          )}
        </div>
      </div>

      {/* =================================================================== */}
      {/* HERO: VIRTUAL HAIRSTYLE TRY-ON LANGSUNG PADA FOTO PENGGUNA          */}
      {/* =================================================================== */}
      <div className="relative z-10 mt-4 px-4">
        <div className="mb-2 flex items-center justify-between">
          <div>
            <h3 className="font-heading text-[18px] font-bold leading-tight text-[#000000]">
              Visualisasi Gaya Rambut
            </h3>
            {selectedRec && (
              <p className="font-body text-[11.5px] text-[#6B4035]">
                Sedang dicoba:{" "}
                <span className="font-bold text-[#35231E]">
                  {selectedRec.name}
                </span>{" "}
                ({selectedRec.calculatedScore}% Match)
              </p>
            )}
          </div>
          <span className="rounded-full bg-[#F3D9D6] px-2.5 py-0.5 font-body text-[10.5px] font-bold text-[#6B4035]">
            Rekomendasi #{safeIndex + 1}
          </span>
        </div>

        {/* Mode View Tabs */}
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

        {/* Viewport Try-On */}
        <div className="mt-2.5">
          {viewMode === "compare" && canCompare && resultImage && selectedRec ? (
            <BeforeAfterSlider
              beforeSrc={userPhoto}
              afterSrc={resultImage}
              beforeLabel="Foto Asli"
              afterLabel={selectedRec.name}
              aspectClassName="aspect-[3/4]"
            />
          ) : (
            <div className="relative aspect-[3/4] w-full overflow-hidden rounded-[20px] bg-[#DFDBD8] shadow-sm">
              {viewMode === "reference" && selectedRec ? (
                <button
                  type="button"
                  onClick={() => setPreviewOpen(true)}
                  aria-label="Perbesar Gambar Referensi"
                  className="group relative block h-full w-full focus:outline-none"
                >
                  <img
                    src={selectedRec.detailImage}
                    alt={selectedRec.name}
                    className="h-full w-full object-cover transition duration-200 group-hover:scale-[1.02]"
                  />
                  <span className="absolute left-3 top-3 rounded-full bg-black/55 px-2.5 py-1 font-body text-[10px] font-bold text-white backdrop-blur-xs">
                    Referensi Salon: {selectedRec.name}
                  </span>
                  <span className="absolute bottom-3 right-3 rounded-full bg-black/55 px-3 py-1 font-body text-[10.5px] font-semibold text-white backdrop-blur-xs">
                    Perbesar
                  </span>
                </button>
              ) : (
                <>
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

                  {resultImage && !isResetOriginal && (
                    <img
                      src={resultImage}
                      alt={`Visualisasi ${selectedRec?.name || "gaya rambut"} pada foto Anda`}
                      className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${
                        !isPeekingOriginal && status === "success"
                          ? "opacity-100"
                          : "opacity-0"
                      }`}
                    />
                  )}

                  {status === "loading" && (
                    <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#35231E]/45 px-6 text-center backdrop-blur-[2px]">
                      <div className="h-10 w-10 animate-spin rounded-full border-4 border-white/85 border-t-transparent" />
                      <p className="mt-3 font-body text-[13px] font-bold text-white">
                        Menerapkan {selectedRec?.name}...
                      </p>
                      <p className="mt-0.5 font-body text-[11px] text-white/80">
                        Memproses penyesuaian gaya rambut dengan AI
                      </p>
                    </div>
                  )}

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
                        : status === "success" && selectedRec
                        ? `Try-On: ${selectedRec.name}`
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

                  {status === "success" && resultImage && selectedRec && (
                    <div className="absolute bottom-3 right-3 z-10">
                      {isResetOriginal ? (
                        <button
                          type="button"
                          onClick={handleReapplyStyle}
                          className="rounded-full bg-[#6B4035] px-3.5 py-1.5 font-body text-[11px] font-bold text-white shadow-md transition hover:bg-[#583329]"
                        >
                          Terapkan {selectedRec.name}
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setIsPeekingOriginal((v) => !v)}
                          className="rounded-full bg-black/60 px-3 py-1.5 font-body text-[11px] font-bold text-white shadow-md backdrop-blur-xs transition hover:bg-black/75"
                        >
                          {isPeekingOriginal
                            ? "Lihat Hasil Try-On"
                            : "Lihat Foto Asli"}
                        </button>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </div>

        {/* Try-On Warnings & Fallback Notices */}
        {status === "success" &&
          displayNotices.length > 0 &&
          viewMode !== "reference" && (
            <div className="mt-2.5 space-y-1 rounded-[10px] border border-[#E5B887] bg-[#FFF5E8] px-3 py-2 text-[11px] leading-snug text-[#7A4B16]">
              {displayNotices.map((w, i) => (
                <p key={i}>{w}</p>
              ))}
            </div>
          )}

        {/* Try-On Error Card */}
        {status === "error" && errorMsg && (
          <div
            role="alert"
            className="mt-2.5 rounded-[14px] border border-[#E04C5B]/35 bg-[#FFF0F1] px-4 py-3"
          >
            <p className="font-heading text-[13.5px] font-bold text-[#E04C5B]">
              Visualisasi Virtual Try-On Gagal
            </p>
            <p className="mt-0.5 font-body text-[12px] leading-snug text-[#7A2030]">
              {errorMsg}
            </p>
            <div className="mt-2 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => activeStyleId && void runTryOn(activeStyleId, true)}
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

        {/* Compact Action Row: Reset & Download */}
        <div className="mt-2.5 grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={status === "loading"}
            onClick={
              isResetOriginal ? handleReapplyStyle : handleResetToOriginal
            }
            className="btn-secondary flex h-[40px] items-center justify-center rounded-full font-body text-[12px] font-semibold disabled:opacity-50"
          >
            {isResetOriginal ? "Terapkan Ulang" : "Reset ke Foto Asli"}
          </button>

          <button
            type="button"
            disabled={!resultImage || status !== "success"}
            onClick={handleDownload}
            className="btn-primary flex h-[40px] items-center justify-center gap-1.5 rounded-full font-body text-[12px] font-semibold shadow-sm disabled:cursor-not-allowed disabled:opacity-45"
          >
            <svg
              className="h-4 w-4"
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
            <span>Download Hasil</span>
          </button>
        </div>

        <p className="mt-1.5 text-center font-body text-[10.5px] leading-snug text-[#8D6B62]">
          {technicalCaption}
        </p>
      </div>

      {/* =================================================================== */}
      {/* KARTU REKOMENDASI INTERAKTIF (KLIK = GANTI TRY-ON LANGSUNG)         */}
      {/* =================================================================== */}
      <div className="relative z-10 mt-5 px-4">
        <div className="flex items-baseline justify-between">
          <h3 className="font-heading text-[19px] font-bold text-[#000000]">
            Pilih Rekomendasi Gaya Rambut
          </h3>
          <span className="font-body text-[11px] font-semibold text-[#6B4035]">
            Ketuk untuk ganti
          </span>
        </div>

        {/* 3 Top Ranked Recommendation Cards */}
        <div className="mt-2.5 grid grid-cols-3 gap-2.5">
          {top3.map((rec, index) => {
            const isSelected = safeIndex === index;
            return (
              <button
                key={rec.id}
                type="button"
                onClick={() => handleSelectCard(index)}
                className={`card-surface relative flex flex-col items-center overflow-hidden p-1.5 pb-2.5 text-center transition ${
                  isSelected
                    ? "ring-2 ring-[#6B4035] shadow-md"
                    : "opacity-85 hover:opacity-100"
                }`}
              >
                <div className="relative h-[112px] w-full overflow-hidden rounded-[8px] bg-[#DFDBD8]">
                  <img
                    src={rec.previewImage}
                    alt={rec.name}
                    className="h-full w-full object-cover"
                  />
                  <span className="absolute left-1.5 top-1.5 rounded-full bg-[#6B4035]/90 px-1.5 py-0.5 font-body text-[9px] font-bold text-white">
                    #{index + 1}
                  </span>
                  {isSelected && (
                    <span className="absolute bottom-1.5 right-1.5 rounded-full bg-[#6B4035] px-1.5 py-0.5 font-body text-[8.5px] font-bold text-white shadow-xs">
                      Aktif
                    </span>
                  )}
                </div>
                <span className="mt-1.5 line-clamp-1 font-heading text-[13.5px] font-bold leading-tight text-[#000000]">
                  {rec.name}
                </span>
                <span className="mt-0.5 text-[11px] font-bold text-[#6B4035]">
                  {rec.calculatedScore}% Match
                </span>
              </button>
            );
          })}
        </div>

        {/* Filter Bar Preferensi Rambut */}
        <div className="mt-3 space-y-2 rounded-[14px] border border-[#E9C7C3]/70 bg-[#FAF3EC] p-3 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="font-heading text-[12px] font-bold text-[#6B4035]">
              Filter Preferensi Rambut:
            </span>
            {(hairLength !== "any" || hairTexture !== "any") && (
              <button
                type="button"
                onClick={resetFilters}
                className="text-[11px] font-semibold text-[#E04C5B] underline"
              >
                Reset Filter
              </button>
            )}
          </div>

          <div className="flex items-center gap-1.5 overflow-x-auto text-[11px]">
            <span className="shrink-0 font-medium text-[#8D6B62]">Panjang:</span>
            {[
              { id: "any", label: "Semua" },
              { id: "short", label: "Pendek" },
              { id: "medium", label: "Sebahu" },
              { id: "long", label: "Panjang" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => updateLength(opt.id as HairLength | "any")}
                className={`rounded-full px-2.5 py-0.5 font-medium transition ${
                  hairLength === opt.id
                    ? "bg-[#6B4035] text-white shadow-xs"
                    : "bg-[#F3D9D6] text-[#6B4035] hover:bg-[#EBC5C1]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5 overflow-x-auto text-[11px]">
            <span className="shrink-0 font-medium text-[#8D6B62]">Tekstur:</span>
            {[
              { id: "any", label: "Semua" },
              { id: "straight", label: "Lurus" },
              { id: "wavy", label: "Bergelombang" },
              { id: "curly", label: "Keriting" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => updateTexture(opt.id as HairTexture | "any")}
                className={`rounded-full px-2.5 py-0.5 font-medium transition ${
                  hairTexture === opt.id
                    ? "bg-[#6B4035] text-white shadow-xs"
                    : "bg-[#F3D9D6] text-[#6B4035] hover:bg-[#EBC5C1]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Ringkasan Alasan Kecocokan */}
        {selectedRec && selectedRec.matchReasons.length > 0 && (
          <div className="mt-3 flex items-start gap-2 rounded-[12px] bg-[#F3D9D6]/60 p-3 shadow-xs">
            <svg
              className="mt-0.5 h-4 w-4 shrink-0 text-[#6B4035]"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polyline points="20 6 9 17 4 12" />
            </svg>
            <div className="text-[12px] leading-snug text-[#35231E]">
              <span className="font-bold text-[#6B4035]">
                Kenapa Cocok ({selectedRec.name}):
              </span>{" "}
              {selectedRec.matchReasons.join(" • ")}
            </div>
          </div>
        )}

        {/* Collapsible Detail & Tips Styling Accordion */}
        {selectedRec && (
          <div className="card-surface mt-3 overflow-hidden">
            <button
              type="button"
              aria-expanded={detailsOpen}
              onClick={() => setDetailsOpen((o) => !o)}
              className="flex w-full items-center justify-between px-4 py-3 text-left transition hover:bg-[#F6E6E3]/50"
            >
              <div>
                <span className="font-heading text-[14.5px] font-bold text-[#35231E]">
                  Detail &amp; Tips Styling ({selectedRec.name})
                </span>
                <p className="font-body text-[11px] text-[#8D6B62]">
                  Karakteristik gaya, kesesuaian AI &amp; panduan penataan
                </p>
              </div>
              <svg
                className={`h-5 w-5 shrink-0 text-[#6B4035] transition-transform duration-200 ${
                  detailsOpen ? "rotate-180" : ""
                }`}
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </button>

            {detailsOpen && (
              <div className="space-y-3 border-t border-[#E9C7C3]/60 px-4 pb-4 pt-3 text-[12px] text-[#35231E]">
                <p className="leading-relaxed text-[#000000]">
                  {selectedRec.tagline}
                </p>

                <div className="grid grid-cols-1 gap-1.5 rounded-[10px] bg-[#FAF3EC] p-2.5 text-[11.5px]">
                  <div className="flex justify-between gap-2">
                    <span className="text-[#8D6B62]">Kesan Utama:</span>
                    <span className="font-semibold text-[#6B4035]">
                      {selectedRec.mainImpression}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-[#8D6B62]">Cocok Untuk:</span>
                    <span className="font-semibold text-[#6B4035]">
                      {selectedRec.suitableFor}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-[#8D6B62]">Kesesuaian Wajah:</span>
                    <span className="font-semibold text-[#6B4035]">
                      {faceCompatPct}% ({shapeLabel})
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-[#8D6B62]">Panjang &amp; Tekstur:</span>
                    <span className="font-semibold text-[#6B4035]">
                      {HAIR_LENGTH_LABELS[selectedRec.hairLength]} •{" "}
                      {selectedRec.hairTextures
                        .map((t) => HAIR_TEXTURE_LABELS[t])
                        .join(", ")}
                    </span>
                  </div>
                </div>

                <div>
                  <h4 className="font-heading text-[14px] font-bold text-[#000000]">
                    Karakteristik Gaya
                  </h4>
                  <ul className="mt-1 list-disc space-y-1 pl-4">
                    {selectedRec.characteristics.map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h4 className="font-heading text-[14px] font-bold text-[#000000]">
                    Tips Styling
                  </h4>
                  <ul className="mt-1 list-disc space-y-1 pl-4">
                    {selectedRec.stylingTips.map((tip) => (
                      <li key={tip}>{tip}</li>
                    ))}
                  </ul>
                </div>

                <div className="pt-1 text-right">
                  <button
                    type="button"
                    onClick={() => router.push(`/results/${selectedRec.id}`)}
                    className="font-body text-[11.5px] font-bold text-[#6B4035] underline"
                  >
                    Jelajahi semua 15 katalog gaya rambut →
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Upload Foto Lain */}
        <button
          type="button"
          onClick={() => router.push("/upload")}
          className="btn-secondary mt-4 flex h-[44px] w-full items-center justify-center rounded-full font-body text-[13px] font-semibold"
        >
          Analisis dengan Foto Lain
        </button>
      </div>

      {/* Modal Preview Gambar Referensi */}
      {previewOpen && selectedRec && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-[#FAF3EC]/70 px-6 backdrop-blur-[5px]">
          <div className="relative aspect-[361/433] w-[361px] max-w-full overflow-hidden rounded-[14px] bg-[#DFDBD8] shadow-2xl">
            <img
              src={selectedRec.detailImage}
              alt={selectedRec.name}
              className="h-full w-full object-cover"
            />
            <button
              type="button"
              onClick={() => setPreviewOpen(false)}
              aria-label="Tutup Preview Gambar"
              className="absolute right-4 top-3.5 flex h-[40px] w-[40px] items-center justify-center rounded-full bg-[#F3D9D6] shadow-md transition hover:bg-[#EBC5C1]"
            >
              <svg
                className="h-5 w-5 text-[#000000]"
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
