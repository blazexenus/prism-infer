import type { PrismFetch } from "@prism-infer/sdk";
import { invoke } from "@tauri-apps/api/core";
import type {
  ConnectionMode,
  DesktopHardwarePreferences,
  DesktopPreferences,
  DesktopRuntimeState,
  LocalHttpBridgeStatus,
  ThemePreference,
} from "./types.ts";

const FALLBACK_ORIGIN = "http://prism.local";

export type SidecarStatusKind = "starting" | "running" | "crashed" | "stopped";

export interface SidecarStatusSnapshot {
  status: SidecarStatusKind;
  pid: number | null;
  baseUrl: string | null;
  udsPath: string | null;
  restartCount: number;
  lastExitCode: number | null;
  lastExitReason: string | null;
  stderrTail: string[];
  hardwareRestartRequired: boolean;
  externalBridgeBearerKey?: string | null;
}

export interface SidecarConnectionInfo {
  baseUrl: string;
  sessionToken: string;
  status: SidecarStatusKind;
  restartCount: number;
  lastExitReason: string | null;
  externalBridgeBearerKey?: string | null;
  udsPath?: string | null;
  connectionMode?: ConnectionMode;
  remoteProxyBaseUrl?: string | null;
}

export interface TauriSidecarFetchOptions {
  getConnection?: () => Promise<SidecarConnectionInfo>;
  invalidateConnection?: () => void;
  fetchImpl?: typeof globalThis.fetch;
  recordScanDir?: (dir: string) => void;
}

let cachedConnection: SidecarConnectionInfo | null = null;
let inFlightConnection: Promise<SidecarConnectionInfo> | null = null;

/** Detect whether the frontend is executing inside the Tauri 2 desktop shell. */
export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function createAbortError(reason?: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  if (typeof DOMException !== "undefined") {
    return new DOMException("The operation was aborted.", "AbortError");
  }
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function toRelativePath(rawUrl: string): string {
  const baseOrigin =
    typeof window !== "undefined" && window.location?.origin
      ? window.location.origin
      : FALLBACK_ORIGIN;
  const parsed = new URL(rawUrl, baseOrigin);
  const relative = `${parsed.pathname}${parsed.search}`;
  return relative.startsWith("/") ? relative : `/${relative}`;
}

function buildMergedHeaders(
  baseHeaders: Headers | undefined,
  overrideHeaders: HeadersInit | undefined,
  sessionToken: string,
): Headers {
  const merged = new Headers(baseHeaders);
  if (overrideHeaders) {
    new Headers(overrideHeaders).forEach((value, key) => {
      merged.set(key, value);
    });
  }
  if (sessionToken && !merged.has("authorization")) {
    merged.set("Authorization", `Bearer ${sessionToken}`);
  }
  return merged;
}

function resolveTargetBase(conn: SidecarConnectionInfo): string {
  if (conn.connectionMode === "remote_daemon") {
    const proxyBase = conn.remoteProxyBaseUrl?.trim().replace(/\/+$/, "");
    if (!proxyBase) {
      throw new Error("Remote daemon loopback proxy URL is unavailable.");
    }
    return proxyBase;
  }

  const base = conn.baseUrl.trim().replace(/\/+$/, "");
  if (conn.status !== "running" || !base) {
    const reason = conn.lastExitReason ? `: ${conn.lastExitReason}` : "";
    throw new Error(`Prism sidecar is ${conn.status}${reason}`);
  }
  return base;
}

function isReadableStreamBody(body: BodyInit | null | undefined): boolean {
  return typeof ReadableStream !== "undefined" && body instanceof ReadableStream;
}

function tryExtractScanDirFromBody(body: BodyInit | null | undefined): string | null {
  if (typeof body === "string") {
    try {
      const parsed = JSON.parse(body) as { dir?: unknown };
      return typeof parsed.dir === "string" && parsed.dir.trim() ? parsed.dir.trim() : null;
    } catch {
      return null;
    }
  }
  if (body instanceof ArrayBuffer || ArrayBuffer.isView(body)) {
    try {
      const bytes =
        body instanceof ArrayBuffer
          ? new Uint8Array(body)
          : new Uint8Array(body.buffer, body.byteOffset, body.byteLength);
      const parsed = JSON.parse(new TextDecoder().decode(bytes)) as { dir?: unknown };
      return typeof parsed.dir === "string" && parsed.dir.trim() ? parsed.dir.trim() : null;
    } catch {
      return null;
    }
  }
  return null;
}

/** Clear the in-memory sidecar connection cache (tokens are never stored in web storage). */
export function invalidateSidecarConnectionCache(): void {
  cachedConnection = null;
}

/** Fetch read-only loopback connection metadata & ephemeral 256-bit session token from Tauri. */
export async function getSidecarConnection(forceRefresh = false): Promise<SidecarConnectionInfo> {
  if (!isTauriRuntime()) {
    throw new Error("Sidecar connection requested outside Tauri desktop runtime.");
  }
  if (!forceRefresh && cachedConnection && cachedConnection.status === "running") {
    return cachedConnection;
  }
  if (!forceRefresh && inFlightConnection) {
    return inFlightConnection;
  }
  const pending = invoke<SidecarConnectionInfo>("prism_get_sidecar_connection")
    .then((info) => {
      cachedConnection = info.status === "running" ? info : null;
      return info;
    })
    .finally(() => {
      if (inFlightConnection === pending) {
        inFlightConnection = null;
      }
    });
  inFlightConnection = pending;
  return pending;
}

/**
 * Direct WebView-to-Sidecar native `fetch` transport.
 *
 * Streams `FormData`, `Blob`, `Uint8Array`, and `ReadableStream` SSE directly over loopback
 * HTTP with in-memory `Authorization: Bearer <sessionToken>` (zero JSON `number[]` serialization).
 */
export function createTauriIpcFetch(options: TauriSidecarFetchOptions = {}): PrismFetch {
  const readConn = options.getConnection ?? (() => getSidecarConnection(false));
  const refreshConn = options.invalidateConnection ?? (() => invalidateSidecarConnectionCache());
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const recordScanDir =
    options.recordScanDir ??
    ((dir: string) => {
      if (isTauriRuntime()) {
        void invoke<void>("prism_record_scan_dir", { dir }).catch(() => undefined);
      }
    });

  const tauriDirectFetch = async (
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> => {
    if (!options.getConnection && !isTauriRuntime()) {
      throw new Error("Tauri desktop transport invoked outside Tauri desktop runtime.");
    }

    const reqObj = input instanceof Request ? input : null;
    const rawUrl = input instanceof Request ? input.url : input instanceof URL ? input.href : input;
    const method = (init?.method ?? reqObj?.method ?? "GET").toUpperCase();
    const relativePath = toRelativePath(rawUrl);
    const signal = init?.signal ?? reqObj?.signal;

    if (signal?.aborted) {
      throw createAbortError(signal.reason);
    }

    let bodyInit: BodyInit | null | undefined = init?.body;
    if (
      bodyInit === undefined &&
      reqObj &&
      reqObj.body !== null &&
      method !== "GET" &&
      method !== "HEAD"
    ) {
      bodyInit = await reqObj.clone().arrayBuffer();
      if (signal?.aborted) {
        throw createAbortError(signal.reason);
      }
    }

    const canRetryBody = !isReadableStreamBody(bodyInit);

    const executeWithConnection = async (conn: SidecarConnectionInfo): Promise<Response> => {
      const targetBase = resolveTargetBase(conn);
      const headers = buildMergedHeaders(reqObj?.headers, init?.headers, conn.sessionToken);
      const fetchInit: RequestInit = {
        ...init,
        method,
        headers,
        signal,
      };
      if (method !== "GET" && method !== "HEAD" && bodyInit !== undefined) {
        fetchInit.body = bodyInit;
      }
      return fetchImpl(`${targetBase}${relativePath}`, fetchInit);
    };

    let conn = await readConn();
    if (conn.connectionMode !== "remote_daemon" && conn.status !== "running") {
      refreshConn();
      conn = await readConn();
    }

    let response: Response;
    try {
      response = await executeWithConnection(conn);
    } catch (err) {
      if (signal?.aborted || !canRetryBody) {
        throw err;
      }
      refreshConn();
      const nextConn = await readConn();
      response = await executeWithConnection(nextConn);
    }

    if (response.status === 401 && canRetryBody && !signal?.aborted) {
      refreshConn();
      const nextConn = await readConn();
      if (
        nextConn.sessionToken !== conn.sessionToken ||
        nextConn.baseUrl !== conn.baseUrl ||
        nextConn.remoteProxyBaseUrl !== conn.remoteProxyBaseUrl
      ) {
        response = await executeWithConnection(nextConn);
      }
    }

    if (
      response.ok &&
      method === "POST" &&
      relativePath.split("?")[0] === "/admin/v1/studio/scan-models"
    ) {
      const scanDir = tryExtractScanDirFromBody(bodyInit);
      if (scanDir) {
        recordScanDir(scanDir);
      }
    }

    return response;
  };

  return tauriDirectFetch as PrismFetch;
}

/** Alias for [`createTauriIpcFetch`] emphasizing direct loopback Sidecar transport. */
export const createDesktopSidecarFetch = createTauriIpcFetch;

/** Query current desktop runtime snapshot via `prism_desktop_state`. */
export async function getDesktopState(): Promise<DesktopRuntimeState> {
  return invoke<DesktopRuntimeState>("prism_desktop_state");
}

/** Query supervised `prism serve` sidecar health, exit status, and stderr tail. */
export async function getSidecarStatus(): Promise<SidecarStatusSnapshot> {
  return invoke<SidecarStatusSnapshot>("prism_sidecar_status");
}

/** Restart the supervised `prism serve` sidecar in-app (applies saved hardware config). */
export async function restartSidecar(): Promise<SidecarStatusSnapshot> {
  invalidateSidecarConnectionCache();
  return invoke<SidecarStatusSnapshot>("prism_restart_sidecar");
}

/** Switch desktop connection mode (`local_engine` vs `remote_daemon`), keeping any API key in memory. */
export async function setConnectionMode(params: {
  mode: ConnectionMode;
  remoteBaseUrl?: string | null;
  remoteApiKey?: string | null;
}): Promise<DesktopRuntimeState> {
  invalidateSidecarConnectionCache();
  return invoke<DesktopRuntimeState>("prism_set_connection_mode", {
    mode: params.mode,
    remote_base_url: params.remoteBaseUrl ?? null,
    remote_api_key: params.remoteApiKey ?? null,
  });
}

/** Start or stop the optional local OpenAI-compatible TCP HTTP bridge. */
export async function toggleLocalHttp(params: {
  enable: boolean;
  listenAddr?: string | null;
}): Promise<LocalHttpBridgeStatus> {
  invalidateSidecarConnectionCache();
  return invoke<LocalHttpBridgeStatus>("prism_toggle_local_http", {
    enable: params.enable,
    listen_addr: params.listenAddr ?? null,
  });
}

/** Persist UI monochrome theme preference into `studio.toml`. */
export async function setDesktopTheme(theme: ThemePreference): Promise<DesktopPreferences> {
  return invoke<DesktopPreferences>("prism_set_theme", { theme });
}

/** Open native OS directory picker dialog via Tauri `prism_pick_directory`. */
export async function pickDirectory(title?: string | null): Promise<string | null> {
  return invoke<string | null>("prism_pick_directory", { title: title ?? null });
}

/** Open native OS file picker dialog via Tauri `prism_pick_file`. */
export async function pickFile(params?: {
  title?: string | null;
  extensions?: string[] | null;
}): Promise<string | null> {
  return invoke<string | null>("prism_pick_file", {
    title: params?.title ?? null,
    extensions: params?.extensions ?? null,
  });
}

/** Open native OS file or directory picker dialog. */
export async function openDialog(params?: {
  directory?: boolean;
  title?: string | null;
  extensions?: string[] | null;
}): Promise<string | null> {
  if (params?.directory) {
    return pickDirectory(params.title ?? null);
  }
  return pickFile({
    title: params?.title ?? null,
    extensions: params?.extensions ?? null,
  });
}

/** Open native OS save-file dialog via Tauri `prism_save_file` (`dialog:allow-save`). */
export async function saveDialog(params?: {
  title?: string | null;
  defaultPath?: string | null;
  extensions?: string[] | null;
}): Promise<string | null> {
  return invoke<string | null>("prism_save_file", {
    title: params?.title ?? null,
    default_name: params?.defaultPath ?? null,
    extensions: params?.extensions ?? null,
  });
}

/** Export sanitized desktop diagnostics JSON via `prism_export_diagnostics`. */
export async function exportDiagnostics(): Promise<string> {
  return invoke<string>("prism_export_diagnostics");
}

/** Persist local hardware & cache preferences via `prism_set_hardware_config`. */
export async function setHardwareConfig(
  hardware: DesktopHardwarePreferences,
): Promise<DesktopRuntimeState> {
  invalidateSidecarConnectionCache();
  return invoke<DesktopRuntimeState>("prism_set_hardware_config", { hardware });
}

/** Persist whether the local TCP HTTP bridge auto-starts on desktop launch. */
export async function setAutoStartHttp(enabled: boolean): Promise<DesktopRuntimeState> {
  return invoke<DesktopRuntimeState>("prism_set_auto_start_http", { enabled });
}
