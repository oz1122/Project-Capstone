"use client";

import { useSyncExternalStore } from "react";
import {
  PHOTO_CHANGE_EVENT,
  PredictionResult,
  StoredPreferences,
  hasCustomStoredPhoto,
} from "./photo";

const KEY = "mona:photo";
const PREDICTION_KEY = "mona:prediction";
const PREFS_KEY = "mona:prefs";
const ERROR_KEY = "mona:error";

const DEFAULT_PREFS: StoredPreferences = {
  hairLength: "any",
  hairTexture: "any",
};

function subscribe(callback: () => void) {
  if (typeof window === "undefined") return () => {};
  const handler = () => callback();
  window.addEventListener(PHOTO_CHANGE_EVENT, handler);
  window.addEventListener("storage", handler);
  return () => {
    window.removeEventListener(PHOTO_CHANGE_EVENT, handler);
    window.removeEventListener("storage", handler);
  };
}

function getSnapshot(fallback: string) {
  try {
    return sessionStorage.getItem(KEY) || fallback;
  } catch {
    return fallback;
  }
}

let cachedPredRaw: string | null = null;
let cachedPredVal: PredictionResult | null = null;

function getPredictionSnapshot(): PredictionResult | null {
  try {
    const raw = sessionStorage.getItem(PREDICTION_KEY);
    if (raw === cachedPredRaw) return cachedPredVal;
    cachedPredRaw = raw;
    cachedPredVal = raw ? (JSON.parse(raw) as PredictionResult) : null;
    return cachedPredVal;
  } catch {
    return null;
  }
}

let cachedPrefsRaw: string | null = null;
let cachedPrefsVal: StoredPreferences = DEFAULT_PREFS;

function getPrefsSnapshot(): StoredPreferences {
  try {
    const raw = sessionStorage.getItem(PREFS_KEY);
    if (raw === cachedPrefsRaw) return cachedPrefsVal;
    cachedPrefsRaw = raw;
    cachedPrefsVal = raw ? (JSON.parse(raw) as StoredPreferences) : DEFAULT_PREFS;
    return cachedPrefsVal;
  } catch {
    return DEFAULT_PREFS;
  }
}

function getErrorSnapshot(): string | null {
  try {
    return sessionStorage.getItem(ERROR_KEY);
  } catch {
    return null;
  }
}

/**
 * Reads the user's selected photo from sessionStorage without triggering
 * cascading renders. Falls back to the provided default image on the server
 * and when no photo has been selected yet.
 */
export function useStoredPhoto(fallback: string) {
  return useSyncExternalStore(
    subscribe,
    () => getSnapshot(fallback),
    () => fallback
  );
}

/**
 * Hydration-safe check for whether the user has uploaded/captured a custom photo.
 */
export function useHasCustomPhoto() {
  return useSyncExternalStore(
    subscribe,
    () => hasCustomStoredPhoto(),
    () => false
  );
}

/**
 * Hydration-safe reader for stored AI face-shape prediction.
 */
export function useStoredPrediction(): PredictionResult | null {
  return useSyncExternalStore(
    subscribe,
    getPredictionSnapshot,
    () => null
  );
}

/**
 * Hydration-safe reader for stored hairstyle filter preferences.
 */
export function useStoredPreferences(): StoredPreferences {
  return useSyncExternalStore(
    subscribe,
    getPrefsSnapshot,
    () => DEFAULT_PREFS
  );
}

/**
 * Hydration-safe reader for stored scan/upload error message.
 */
export function useStoredError(): string | null {
  return useSyncExternalStore(
    subscribe,
    getErrorSnapshot,
    () => null
  );
}
