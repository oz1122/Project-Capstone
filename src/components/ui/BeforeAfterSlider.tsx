"use client";

import { useCallback, useRef, useState } from "react";

interface BeforeAfterSliderProps {
  beforeSrc: string;
  afterSrc: string;
  beforeAlt?: string;
  afterAlt?: string;
  beforeLabel?: string;
  afterLabel?: string;
  aspectClassName?: string;
}

/**
 * Interactive Before / After comparison slider supporting mouse drag, touch
 * gestures, and accessible range input / keyboard control.
 */
export function BeforeAfterSlider({
  beforeSrc,
  afterSrc,
  beforeAlt = "Foto Asli",
  afterAlt = "Hasil Try-On",
  beforeLabel = "Foto Asli",
  afterLabel = "Hasil Try-On",
  aspectClassName = "aspect-[3/4]",
}: BeforeAfterSliderProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState(55);
  const [dragging, setDragging] = useState(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const rawPct = ((clientX - rect.left) / rect.width) * 100;
    const clamped = Math.min(96, Math.max(4, Math.round(rawPct)));
    setPosition(clamped);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragging) {
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
      setDragging(false);
    }
  };

  return (
    <div className="w-full space-y-2">
      <div
        ref={containerRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className={`relative ${aspectClassName} w-full cursor-ew-resize select-none overflow-hidden rounded-[18px] bg-[#DFDBD8] shadow-sm touch-none`}
        role="group"
        aria-label="Perbandingan Foto Asli dan Hasil Virtual Try-On"
      >
        {/* Base Layer: After (Try-On Result) */}
        <img
          src={afterSrc}
          alt={afterAlt}
          draggable={false}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover"
        />

        {/* Clipped Layer: Before (Original Photo) */}
        <img
          src={beforeSrc}
          alt={beforeAlt}
          draggable={false}
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover"
        />

        {/* Divider Line + Handle */}
        <div
          style={{ left: `${position}%` }}
          className="pointer-events-none absolute inset-y-0 z-10 -translate-x-1/2"
        >
          <div className="mx-auto h-full w-[2.5px] bg-white shadow-[0_0_8px_rgba(0,0,0,0.45)]" />
          <div className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-[#6B4035] text-white shadow-lg">
            <svg
              className="h-4 w-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polyline points="15 18 9 12 15 6" />
            </svg>
            <svg
              className="-ml-1.5 h-4 w-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polyline points="9 18 15 12 9 6" />
            </svg>
          </div>
        </div>

        {/* Corner Badges */}
        <span className="pointer-events-none absolute left-3 top-3 z-10 rounded-full bg-[#35231E]/75 px-2.5 py-0.5 font-body text-[10px] font-bold text-white backdrop-blur-xs">
          {beforeLabel}
        </span>
        <span className="pointer-events-none absolute right-3 top-3 z-10 rounded-full bg-[#6B4035]/85 px-2.5 py-0.5 font-body text-[10px] font-bold text-white backdrop-blur-xs">
          {afterLabel}
        </span>
      </div>

      {/* Accessible Range Slider Control */}
      <div className="flex items-center gap-2.5 px-1">
        <span className="font-body text-[10.5px] font-semibold text-[#8D6B62]">
          {beforeLabel}
        </span>
        <input
          type="range"
          min={4}
          max={96}
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
          aria-label="Geser perbandingan foto asli dan hasil try-on"
          className="h-1.5 flex-1 cursor-pointer accent-[#6B4035]"
        />
        <span className="font-body text-[10.5px] font-semibold text-[#6B4035]">
          {afterLabel}
        </span>
      </div>
    </div>
  );
}
