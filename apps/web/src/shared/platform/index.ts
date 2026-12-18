export {
  type BrowserFetchConfig,
  createBrowserFetch,
  loadBrowserRemoteBaseUrl,
  loadBrowserThemePreference,
  normalizeRemoteBaseUrl,
  saveBrowserRemoteBaseUrl,
  saveBrowserThemePreference,
} from "./browserTransport.ts";
export { streamSseEvents } from "./sse.ts";
export {
  createStudioSdkClient,
  getPlatformTransport,
  type SetStudioConnectionInput,
  type StudioContextValue,
  StudioProvider,
  type StudioProviderProps,
  useStudio,
} from "./studioContext.tsx";
export {
  createDesktopSidecarFetch,
  createTauriIpcFetch,
  exportDiagnostics,
  getDesktopState,
  getSidecarConnection,
  getSidecarStatus,
  invalidateSidecarConnectionCache,
  isTauriRuntime,
  openDialog,
  pickDirectory,
  pickFile,
  restartSidecar,
  type SidecarConnectionInfo,
  type SidecarStatusKind,
  type SidecarStatusSnapshot,
  saveDialog,
  setAutoStartHttp,
  setConnectionMode,
  setDesktopTheme,
  setHardwareConfig,
  type TauriSidecarFetchOptions,
  toggleLocalHttp,
} from "./tauriIpc.ts";
export type {
  ConnectionMode,
  DesktopHardwarePreferences,
  DesktopPreferences,
  DesktopRuntimeState,
  HardwareAccelBackend,
  HttpIpcFrame,
  HttpIpcRequest,
  LocalHttpBridgeStatus,
  PlatformCapabilities,
  PlatformTransport,
  ResolvedTheme,
  StudioConnectionConfig,
  ThemePreference,
} from "./types.ts";

export interface PlatformRuntime {
  readonly isDesktop: boolean;
}

/** Detect current runtime environment (Web browser vs. Tauri desktop shell). */
export function detectPlatform(): PlatformRuntime {
  return {
    isDesktop: typeof window !== "undefined" && "__TAURI_INTERNALS__" in window,
  };
}
