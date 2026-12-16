import type { PrismFetch } from "@prism-infer/sdk";

/** Connection target for the Prism Studio frontend. */
export type ConnectionMode = "local_engine" | "remote_daemon";

/** Monochrome UI theme preference persisted by desktop/browser settings. */
export type ThemePreference = "system" | "light" | "dark";

/** Concrete resolved monochrome theme applied to the document root. */
export type ResolvedTheme = "light" | "dark";

/** Hardware accelerator backend override stored in desktop preferences. */
export type HardwareAccelBackend = "auto" | "metal" | "cuda" | "rocm" | "cann" | "vulkan" | "cpu";

/** Local hardware and cache configuration persisted by the Tauri desktop shell. */
export interface DesktopHardwarePreferences {
  accel_backend: HardwareAccelBackend;
  vram_utilization_cap: number;
  radix_l2_pinned_gb: number;
  prism_cache_dir: string;
  hal_plugin_dir: string;
}

/** Minimal persisted preferences stored by the Tauri desktop shell in `studio.toml`. */
export interface DesktopPreferences {
  connection_mode: ConnectionMode;
  remote_base_url: string | null;
  local_http_listen: string;
  auto_start_http: boolean;
  theme: ThemePreference;
  recent_scan_dirs: string[];
  hardware?: DesktopHardwarePreferences;
}

/** Live runtime status of the optional local OpenAI-compatible TCP HTTP bridge. */
export interface LocalHttpBridgeStatus {
  running: boolean;
  listen_addr: string | null;
  last_error: string | null;
}

/** Snapshot returned by `prism_desktop_state` and `prism_set_connection_mode`. */
export interface DesktopRuntimeState {
  connection_mode: ConnectionMode;
  local_http_bridge: LocalHttpBridgeStatus;
  preferences: DesktopPreferences;
  remote_api_key_configured: boolean;
  engine_version: string;
  format_version: number;
  hardware_restart_required?: boolean;
}

/** Streaming HTTP-over-IPC request payload sent to `prism_http_ipc`. */
export interface HttpIpcRequest {
  request_id: string;
  method: string;
  uri: string;
  headers: [string, string][];
  body: number[];
}

/** Streaming HTTP-over-IPC response frame emitted over Tauri `Channel<HttpIpcFrame>`. */
export type HttpIpcFrame =
  | { kind: "head"; status: number; headers: [string, string][] }
  | { kind: "chunk"; data: number[] }
  | { kind: "end" }
  | { kind: "error"; code: string; message: string };

/** Platform runtime capability matrix exposed to UI layers. */
export interface PlatformCapabilities {
  readonly isDesktop: boolean;
  readonly supportsLocalEngine: boolean;
  readonly supportsFilePicker: boolean;
  readonly supportsLocalHttpBridge: boolean;
  readonly supportsDiagnosticsExport: boolean;
}

/** Active connection configuration held in Studio context (API key stays strictly in memory). */
export interface StudioConnectionConfig {
  connectionMode: ConnectionMode;
  remoteBaseUrl: string;
  remoteApiKey: string;
}

/** Unified platform transport descriptor for Web and Tauri desktop runtimes. */
export interface PlatformTransport {
  readonly kind: "desktop" | "browser";
  readonly capabilities: PlatformCapabilities;
  readonly fetch: PrismFetch;
}
