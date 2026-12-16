import { createPrismClient, type PrismClient } from "@prism-infer/sdk";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  createBrowserFetch,
  loadBrowserRemoteBaseUrl,
  loadBrowserThemePreference,
  normalizeRemoteBaseUrl,
  saveBrowserRemoteBaseUrl,
  saveBrowserThemePreference,
} from "./browserTransport.ts";
import {
  createTauriIpcFetch,
  getDesktopState,
  isTauriRuntime,
  setAutoStartHttp as setDesktopAutoStartHttp,
  setConnectionMode as setDesktopConnectionMode,
  setHardwareConfig as setDesktopHardwareConfig,
  setDesktopTheme,
  toggleLocalHttp as toggleDesktopLocalHttp,
} from "./tauriIpc.ts";
import type {
  ConnectionMode,
  DesktopHardwarePreferences,
  DesktopRuntimeState,
  LocalHttpBridgeStatus,
  PlatformCapabilities,
  PlatformTransport,
  ResolvedTheme,
  StudioConnectionConfig,
  ThemePreference,
} from "./types.ts";

const DESKTOP_CAPABILITIES: PlatformCapabilities = {
  isDesktop: true,
  supportsLocalEngine: true,
  supportsFilePicker: true,
  supportsLocalHttpBridge: true,
  supportsDiagnosticsExport: true,
};

const BROWSER_CAPABILITIES: PlatformCapabilities = {
  isDesktop: false,
  supportsLocalEngine: false,
  supportsFilePicker: false,
  supportsLocalHttpBridge: false,
  supportsDiagnosticsExport: false,
};

const TauriLocalSentinelBaseUrl = "http://prism.local";

/** Build the platform transport (`desktop` Tauri IPC vs `browser` HTTP). */
export function getPlatformTransport(
  getConfig?: () => Pick<StudioConnectionConfig, "remoteBaseUrl" | "remoteApiKey">,
): PlatformTransport {
  if (isTauriRuntime()) {
    return {
      kind: "desktop",
      capabilities: DESKTOP_CAPABILITIES,
      fetch: createTauriIpcFetch(),
    };
  }
  const readConfig =
    getConfig ??
    (() => ({
      remoteBaseUrl: loadBrowserRemoteBaseUrl(),
      remoteApiKey: "",
    }));
  return {
    kind: "browser",
    capabilities: BROWSER_CAPABILITIES,
    fetch: createBrowserFetch(readConfig),
  };
}

/** Construct a typed `@prism-infer/sdk` client bound to the active platform transport. */
export function createStudioSdkClient(
  config?: Partial<StudioConnectionConfig>,
  existingTransport?: PlatformTransport,
): PrismClient {
  const remoteBaseUrl =
    config?.remoteBaseUrl !== undefined
      ? normalizeRemoteBaseUrl(config.remoteBaseUrl)
      : loadBrowserRemoteBaseUrl();
  const remoteApiKey = config?.remoteApiKey ?? "";
  const transport =
    existingTransport ?? getPlatformTransport(() => ({ remoteBaseUrl, remoteApiKey }));

  if (transport.kind === "desktop") {
    return createPrismClient({
      baseUrl: TauriLocalSentinelBaseUrl,
      fetch: transport.fetch,
    });
  }

  return createPrismClient({
    baseUrl: remoteBaseUrl,
    apiKey: remoteApiKey || undefined,
    fetch: transport.fetch,
  });
}

function getSystemResolvedTheme(): ResolvedTheme {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return "light";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyDocumentTheme(theme: ThemePreference): ResolvedTheme {
  const resolved = theme === "system" ? getSystemResolvedTheme() : theme;
  if (typeof document !== "undefined") {
    const root = document.documentElement;
    if (theme === "system") {
      delete root.dataset.theme;
    } else {
      root.dataset.theme = theme;
    }
  }
  return resolved;
}

export interface SetStudioConnectionInput {
  mode: ConnectionMode;
  remoteBaseUrl?: string | null;
  remoteApiKey?: string | null;
}

export interface StudioContextValue {
  readonly isDesktop: boolean;
  readonly capabilities: PlatformCapabilities;
  readonly theme: ThemePreference;
  readonly resolvedTheme: ResolvedTheme;
  readonly setTheme: (theme: ThemePreference) => Promise<void>;
  readonly connectionMode: ConnectionMode;
  readonly remoteBaseUrl: string;
  readonly hasRemoteApiKey: boolean;
  readonly setConnection: (input: SetStudioConnectionInput) => Promise<void>;
  readonly desktopState: DesktopRuntimeState | null;
  readonly desktopStateError: string | null;
  readonly isDesktopLoading: boolean;
  readonly refreshDesktopState: () => Promise<DesktopRuntimeState | null>;
  readonly toggleLocalHttp: (
    enable: boolean,
    listenAddr?: string | null,
  ) => Promise<LocalHttpBridgeStatus>;
  readonly setAutoStartHttp: (enabled: boolean) => Promise<DesktopRuntimeState>;
  readonly setHardwareConfig: (
    hardware: DesktopHardwarePreferences,
  ) => Promise<DesktopRuntimeState>;
  readonly sdkClient: PrismClient;
  readonly transport: PlatformTransport;
}

const StudioContext = createContext<StudioContextValue | null>(null);

export interface StudioProviderProps {
  children: ReactNode;
}

/** Provides monochrome theme synchronization, dual-mode transport, and typed SDK client to the app. */
export function StudioProvider({ children }: StudioProviderProps) {
  const isDesktop = isTauriRuntime();
  const [theme, setThemeState] = useState<ThemePreference>(() =>
    isDesktop ? "system" : loadBrowserThemePreference(),
  );
  const [resolvedTheme, setResolvedTheme] = useState<ResolvedTheme>(() =>
    applyDocumentTheme(isDesktop ? "system" : loadBrowserThemePreference()),
  );

  const [connectionMode, setConnectionModeState] = useState<ConnectionMode>(() =>
    isDesktop ? "local_engine" : "remote_daemon",
  );
  const [remoteBaseUrl, setRemoteBaseUrlState] = useState<string>(() =>
    isDesktop ? "" : loadBrowserRemoteBaseUrl(),
  );
  const [browserApiKey, setBrowserApiKey] = useState<string>("");
  const [desktopState, setDesktopState] = useState<DesktopRuntimeState | null>(null);
  const [desktopStateError, setDesktopStateError] = useState<string | null>(null);
  const [isDesktopLoading, setIsDesktopLoading] = useState<boolean>(isDesktop);

  const connectionRef = useRef({ remoteBaseUrl, remoteApiKey: browserApiKey });
  connectionRef.current = { remoteBaseUrl, remoteApiKey: browserApiKey };

  const transport = useMemo(
    () =>
      getPlatformTransport(() => ({
        remoteBaseUrl: connectionRef.current.remoteBaseUrl,
        remoteApiKey: connectionRef.current.remoteApiKey,
      })),
    [],
  );

  useEffect(() => {
    setResolvedTheme(applyDocumentTheme(theme));
    if (
      theme !== "system" ||
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      setResolvedTheme(applyDocumentTheme("system"));
    };
    media.addEventListener("change", onChange);
    return () => {
      media.removeEventListener("change", onChange);
    };
  }, [theme]);

  const applyDesktopSnapshot = useCallback((snapshot: DesktopRuntimeState) => {
    setDesktopState(snapshot);
    setDesktopStateError(null);
    setConnectionModeState(snapshot.connection_mode);
    setRemoteBaseUrlState(snapshot.preferences.remote_base_url ?? "");
    setThemeState(snapshot.preferences.theme);
    setResolvedTheme(applyDocumentTheme(snapshot.preferences.theme));
  }, []);

  const refreshDesktopState = useCallback(async (): Promise<DesktopRuntimeState | null> => {
    if (!isDesktop) {
      return null;
    }
    setIsDesktopLoading(true);
    try {
      const snapshot = await getDesktopState();
      applyDesktopSnapshot(snapshot);
      return snapshot;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setDesktopStateError(message);
      return null;
    } finally {
      setIsDesktopLoading(false);
    }
  }, [applyDesktopSnapshot, isDesktop]);

  useEffect(() => {
    if (!isDesktop) {
      return;
    }
    void refreshDesktopState();
  }, [isDesktop, refreshDesktopState]);

  const setTheme = useCallback(
    async (nextTheme: ThemePreference) => {
      setThemeState(nextTheme);
      setResolvedTheme(applyDocumentTheme(nextTheme));
      if (isDesktop) {
        const updatedPrefs = await setDesktopTheme(nextTheme);
        setDesktopState((prev) =>
          prev
            ? {
                ...prev,
                preferences: updatedPrefs,
              }
            : prev,
        );
        return;
      }
      saveBrowserThemePreference(nextTheme);
    },
    [isDesktop],
  );

  const setConnection = useCallback(
    async (input: SetStudioConnectionInput) => {
      if (isDesktop) {
        const snapshot = await setDesktopConnectionMode({
          mode: input.mode,
          remoteBaseUrl: input.remoteBaseUrl,
          remoteApiKey: input.remoteApiKey,
        });
        applyDesktopSnapshot(snapshot);
        return;
      }

      const nextUrl =
        input.remoteBaseUrl !== undefined
          ? saveBrowserRemoteBaseUrl(input.remoteBaseUrl ?? "")
          : remoteBaseUrl;
      setRemoteBaseUrlState(nextUrl);
      setConnectionModeState(input.mode);
      if (input.remoteApiKey !== undefined) {
        setBrowserApiKey(input.remoteApiKey ?? "");
      }
    },
    [applyDesktopSnapshot, isDesktop, remoteBaseUrl],
  );

  const toggleLocalHttp = useCallback(
    async (enable: boolean, listenAddr?: string | null): Promise<LocalHttpBridgeStatus> => {
      if (!isDesktop) {
        throw new Error("Local HTTP bridge is only available in the Tauri desktop shell.");
      }
      const status = await toggleDesktopLocalHttp({ enable, listenAddr });
      setDesktopState((prev) =>
        prev
          ? {
              ...prev,
              local_http_bridge: status,
            }
          : prev,
      );
      return status;
    },
    [isDesktop],
  );

  const setHardwareConfig = useCallback(
    async (hardware: DesktopHardwarePreferences): Promise<DesktopRuntimeState> => {
      if (!isDesktop) {
        throw new Error("Hardware configuration is only available in the Tauri desktop shell.");
      }
      const snapshot = await setDesktopHardwareConfig(hardware);
      applyDesktopSnapshot(snapshot);
      return snapshot;
    },
    [applyDesktopSnapshot, isDesktop],
  );

  const setAutoStartHttp = useCallback(
    async (enabled: boolean): Promise<DesktopRuntimeState> => {
      if (!isDesktop) {
        throw new Error("Local HTTP bridge is only available in the Tauri desktop shell.");
      }
      const snapshot = await setDesktopAutoStartHttp(enabled);
      applyDesktopSnapshot(snapshot);
      return snapshot;
    },
    [applyDesktopSnapshot, isDesktop],
  );

  const hasRemoteApiKey = isDesktop
    ? Boolean(desktopState?.remote_api_key_configured)
    : browserApiKey.trim().length > 0;

  const sdkClient = useMemo(
    () =>
      createStudioSdkClient(
        {
          connectionMode,
          remoteBaseUrl,
          remoteApiKey: browserApiKey,
        },
        transport,
      ),
    [browserApiKey, connectionMode, remoteBaseUrl, transport],
  );

  const value = useMemo<StudioContextValue>(
    () => ({
      isDesktop,
      capabilities: transport.capabilities,
      theme,
      resolvedTheme,
      setTheme,
      connectionMode,
      remoteBaseUrl,
      hasRemoteApiKey,
      setConnection,
      desktopState,
      desktopStateError,
      isDesktopLoading,
      refreshDesktopState,
      toggleLocalHttp,
      setAutoStartHttp,
      setHardwareConfig,
      sdkClient,
      transport,
    }),
    [
      connectionMode,
      desktopState,
      desktopStateError,
      hasRemoteApiKey,
      isDesktop,
      isDesktopLoading,
      refreshDesktopState,
      remoteBaseUrl,
      resolvedTheme,
      sdkClient,
      setAutoStartHttp,
      setConnection,
      setHardwareConfig,
      setTheme,
      theme,
      toggleLocalHttp,
      transport,
    ],
  );

  return <StudioContext.Provider value={value}>{children}</StudioContext.Provider>;
}

/** Consume the Studio platform, theme, connection, and SDK client context. */
export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) {
    throw new Error("useStudio must be used inside <StudioProvider> / <StudioProviders>.");
  }
  return ctx;
}
