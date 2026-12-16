import type { PrismFetch } from "@prism-infer/sdk";
import type { ThemePreference } from "./types.ts";

const REMOTE_BASE_URL_STORAGE_KEY = "prism.studio.remoteBaseUrl";
const THEME_STORAGE_KEY = "prism.studio.theme";

/** Normalize and validate an optional browser remote daemon URL (empty string = same-origin). */
export function normalizeRemoteBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) {
    return "";
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Remote daemon URL must be a valid http:// or https:// origin.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Remote daemon URL must use http:// or https://.");
  }
  if (parsed.username || parsed.password) {
    throw new Error("Remote daemon URL must not contain embedded credentials.");
  }
  if (parsed.search || parsed.hash) {
    throw new Error("Remote daemon URL must not contain query parameters or fragments.");
  }
  return trimmed;
}

/** Read non-secret remote daemon URL from `localStorage` (defaults to same-origin `""`). */
export function loadBrowserRemoteBaseUrl(): string {
  if (typeof window === "undefined") {
    return "";
  }
  try {
    const raw = window.localStorage.getItem(REMOTE_BASE_URL_STORAGE_KEY);
    return raw ? normalizeRemoteBaseUrl(raw) : "";
  } catch {
    return "";
  }
}

/** Persist non-secret remote daemon URL into `localStorage` (never stores API keys). */
export function saveBrowserRemoteBaseUrl(raw: string): string {
  const normalized = normalizeRemoteBaseUrl(raw);
  if (typeof window === "undefined") {
    return normalized;
  }
  try {
    if (!normalized) {
      window.localStorage.removeItem(REMOTE_BASE_URL_STORAGE_KEY);
    } else {
      window.localStorage.setItem(REMOTE_BASE_URL_STORAGE_KEY, normalized);
    }
  } catch {
    // Ignore storage quota / private-mode restrictions; caller retains in-memory state.
  }
  return normalized;
}

/** Load browser theme preference from `localStorage` (`"system"` fallback). */
export function loadBrowserThemePreference(): ThemePreference {
  if (typeof window === "undefined") {
    return "system";
  }
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "light" || raw === "dark" || raw === "system") {
      return raw;
    }
    return "system";
  } catch {
    return "system";
  }
}

/** Save browser theme preference into `localStorage`. */
export function saveBrowserThemePreference(theme: ThemePreference): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Ignore storage quota / private-mode restrictions.
  }
}

export interface BrowserFetchConfig {
  remoteBaseUrl: string;
  remoteApiKey: string;
}

/**
 * Standard browser `fetch` adapter for embedded `/dashboard` and remote Web sessions.
 * Injects in-memory Bearer API key (never persisted to `localStorage`) and forwards `AbortSignal`.
 */
export function createBrowserFetch(getConfig: () => BrowserFetchConfig): PrismFetch {
  const browserFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const { remoteBaseUrl, remoteApiKey } = getConfig();
    const trimmedKey = remoteApiKey.trim();

    if (input instanceof Request) {
      const headers = new Headers(input.headers);
      if (init?.headers) {
        new Headers(init.headers).forEach((value, key) => {
          headers.set(key, value);
        });
      }
      if (trimmedKey && !headers.has("authorization")) {
        headers.set("Authorization", `Bearer ${trimmedKey}`);
      }
      const nextRequest = new Request(input, {
        ...init,
        headers,
        signal: init?.signal ?? input.signal,
      });
      return globalThis.fetch(nextRequest);
    }

    const base = normalizeRemoteBaseUrl(remoteBaseUrl);
    let target: string | URL = input;
    if (typeof input === "string" && base && input.startsWith("/")) {
      target = `${base}${input}`;
    }
    const headers = new Headers(init?.headers);
    if (trimmedKey && !headers.has("authorization")) {
      headers.set("Authorization", `Bearer ${trimmedKey}`);
    }
    return globalThis.fetch(target, {
      ...init,
      headers,
    });
  };

  return browserFetch as PrismFetch;
}
