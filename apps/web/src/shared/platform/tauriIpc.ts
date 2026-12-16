import type { PrismFetch } from "@prism-infer/sdk";
import { Channel, invoke } from "@tauri-apps/api/core";
import type {
  ConnectionMode,
  DesktopHardwarePreferences,
  DesktopPreferences,
  DesktopRuntimeState,
  HttpIpcFrame,
  HttpIpcRequest,
  LocalHttpBridgeStatus,
  ThemePreference,
} from "./types.ts";

const FALLBACK_ORIGIN = "http://prism.local";
const NULL_BODY_STATUSES = new Set([101, 204, 205, 304]);

let requestSequence = 0;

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

function nextRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  requestSequence += 1;
  return `ipc-${Date.now()}-${requestSequence}`;
}

function toRelativeIpcUri(rawUrl: string): string {
  const baseOrigin =
    typeof window !== "undefined" && window.location?.origin
      ? window.location.origin
      : FALLBACK_ORIGIN;
  const parsed = new URL(rawUrl, baseOrigin);
  const relative = `${parsed.pathname}${parsed.search}`;
  return relative.startsWith("/") ? relative : `/${relative}`;
}

function collectHeaderPairs(
  baseHeaders: Headers | undefined,
  overrideHeaders: HeadersInit | undefined,
): [string, string][] {
  const merged = new Headers(baseHeaders);
  if (overrideHeaders) {
    const incoming = new Headers(overrideHeaders);
    incoming.forEach((value, key) => {
      merged.set(key, value);
    });
  }
  const pairs: [string, string][] = [];
  merged.forEach((value, key) => {
    pairs.push([key, value]);
  });
  return pairs;
}

async function readBodyBytes(
  method: string,
  input: Request | URL | string,
  init?: RequestInit,
): Promise<number[]> {
  if (init?.body !== undefined && init.body !== null) {
    const buf = await new Response(init.body).arrayBuffer();
    return Array.from(new Uint8Array(buf));
  }
  if (input instanceof Request && input.body !== null && method !== "GET" && method !== "HEAD") {
    const buf = await input.clone().arrayBuffer();
    return Array.from(new Uint8Array(buf));
  }
  return [];
}

/**
 * Adapts standard Web `fetch` calls to Tauri 2 streaming `prism_http_ipc` + `Channel<HttpIpcFrame>`,
 * forwarding `AbortSignal` cancellations immediately to `prism_http_abort`.
 */
export function createTauriIpcFetch(): PrismFetch {
  const tauriFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    if (!isTauriRuntime()) {
      throw new Error("Tauri IPC transport invoked outside Tauri desktop runtime.");
    }

    const reqObj = input instanceof Request ? input : null;
    const rawUrl = input instanceof Request ? input.url : input instanceof URL ? input.href : input;
    const method = (init?.method ?? reqObj?.method ?? "GET").toUpperCase();
    const uri = toRelativeIpcUri(rawUrl);
    const headers = collectHeaderPairs(reqObj?.headers, init?.headers);
    const signal = init?.signal ?? reqObj?.signal;

    if (signal?.aborted) {
      throw createAbortError(signal.reason);
    }

    const body = await readBodyBytes(method, input, init);
    if (signal?.aborted) {
      throw createAbortError(signal.reason);
    }

    const requestId = nextRequestId();

    return new Promise<Response>((resolve, reject) => {
      let settledHead = false;
      let streamClosed = false;
      let abortRequested = false;
      let streamController: ReadableStreamDefaultController<Uint8Array> | null = null;

      const cleanupAbort = () => {
        if (signal) {
          signal.removeEventListener("abort", handleAbort);
        }
      };

      const triggerRemoteAbort = () => {
        if (abortRequested) {
          return;
        }
        abortRequested = true;
        void invoke<boolean>("prism_http_abort", { request_id: requestId }).catch(() => false);
      };

      const closeStream = () => {
        if (!streamClosed && streamController) {
          streamClosed = true;
          try {
            streamController.close();
          } catch {
            // Stream already closed or cancelled by consumer.
          }
        }
      };

      const failStream = (err: Error) => {
        if (!streamClosed && streamController) {
          streamClosed = true;
          try {
            streamController.error(err);
          } catch {
            // Stream already errored or cancelled by consumer.
          }
        }
      };

      const handleAbort = () => {
        cleanupAbort();
        triggerRemoteAbort();
        const abortErr = createAbortError(signal?.reason);
        if (!settledHead) {
          settledHead = true;
          reject(abortErr);
          return;
        }
        failStream(abortErr);
      };

      if (signal) {
        signal.addEventListener("abort", handleAbort, { once: true });
      }

      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamController = controller;
        },
        cancel() {
          streamClosed = true;
          cleanupAbort();
          triggerRemoteAbort();
        },
      });

      const onFrame = new Channel<HttpIpcFrame>((frame) => {
        switch (frame.kind) {
          case "head": {
            if (settledHead) {
              return;
            }
            settledHead = true;
            const responseHeaders = new Headers(frame.headers);
            const hasNullBody = NULL_BODY_STATUSES.has(frame.status);
            if (hasNullBody) {
              closeStream();
              cleanupAbort();
            }
            resolve(
              new Response(hasNullBody ? null : stream, {
                status: frame.status,
                headers: responseHeaders,
              }),
            );
            return;
          }
          case "chunk": {
            if (!streamClosed && streamController && frame.data.length > 0) {
              streamController.enqueue(new Uint8Array(frame.data));
            }
            return;
          }
          case "end": {
            cleanupAbort();
            if (!settledHead) {
              settledHead = true;
              reject(
                abortRequested
                  ? createAbortError(signal?.reason)
                  : new Error("HTTP IPC stream ended before receiving response headers."),
              );
              return;
            }
            closeStream();
            return;
          }
          case "error": {
            cleanupAbort();
            const ipcErr = new Error(`[${frame.code}] ${frame.message}`);
            if (!settledHead) {
              settledHead = true;
              reject(ipcErr);
              return;
            }
            failStream(ipcErr);
          }
        }
      });

      const payload: HttpIpcRequest = {
        request_id: requestId,
        method,
        uri,
        headers,
        body,
      };

      void invoke<void>("prism_http_ipc", { req: payload, on_frame: onFrame }).catch((err) => {
        cleanupAbort();
        const invokeErr = err instanceof Error ? err : new Error(String(err));
        if (!settledHead) {
          settledHead = true;
          reject(invokeErr);
          return;
        }
        failStream(invokeErr);
      });
    });
  };

  return tauriFetch as PrismFetch;
}

/** Query current desktop runtime snapshot via `prism_desktop_state`. */
export async function getDesktopState(): Promise<DesktopRuntimeState> {
  return invoke<DesktopRuntimeState>("prism_desktop_state");
}

/** Switch desktop connection mode (`local_engine` vs `remote_daemon`), keeping any API key in memory. */
export async function setConnectionMode(params: {
  mode: ConnectionMode;
  remoteBaseUrl?: string | null;
  remoteApiKey?: string | null;
}): Promise<DesktopRuntimeState> {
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

/** Export sanitized desktop diagnostics JSON via `prism_export_diagnostics`. */
export async function exportDiagnostics(): Promise<string> {
  return invoke<string>("prism_export_diagnostics");
}

/** Persist local hardware & cache preferences via `prism_set_hardware_config`. */
export async function setHardwareConfig(
  hardware: DesktopHardwarePreferences,
): Promise<DesktopRuntimeState> {
  return invoke<DesktopRuntimeState>("prism_set_hardware_config", { hardware });
}

/** Persist whether the local TCP HTTP bridge auto-starts on desktop launch. */
export async function setAutoStartHttp(enabled: boolean): Promise<DesktopRuntimeState> {
  return invoke<DesktopRuntimeState>("prism_set_auto_start_http", { enabled });
}
