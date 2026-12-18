import type { HealthzResponse } from "@prism-infer/sdk";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Box,
  Layers,
  Menu,
  Moon,
  SearchCode,
  Settings2,
  SquareTerminal,
  Sun,
  X,
} from "lucide-react";
import { type ReactNode, useState } from "react";
import { cn } from "@/shared/lib/cn";
import { useStudio } from "@/shared/platform";
import { Badge, Button } from "@/shared/ui";
import { PrismLogo } from "./PrismLogo.tsx";

export type StudioRouteId = "chat" | "models" | "batches" | "telemetry" | "retrieval" | "deploy";

export interface StudioNavItem {
  readonly id: StudioRouteId;
  readonly label: string;
  readonly subtitle: string;
}

export interface StudioShellProps {
  activeRoute: StudioRouteId;
  onSelectRoute: (route: StudioRouteId) => void;
  navItems: readonly StudioNavItem[];
  children: ReactNode;
}

const ROUTE_ICONS: Record<StudioRouteId, typeof SquareTerminal> = {
  chat: SquareTerminal,
  models: Box,
  batches: Layers,
  telemetry: Activity,
  retrieval: SearchCode,
  deploy: Settings2,
};

const APP_FALLBACK_VERSION =
  typeof __PRISM_VERSION__ !== "undefined" ? __PRISM_VERSION__ : "0.1.0-alpha2";

/** End-cloud isomorphic pure monochrome workspace shell with top probe bar, left rail, and status footer. */
export function StudioShell({ activeRoute, onSelectRoute, navItems, children }: StudioShellProps) {
  const {
    sdkClient,
    connectionMode,
    remoteBaseUrl,
    resolvedTheme,
    setTheme,
    isDesktop,
    desktopState,
  } = useStudio();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["studio-healthz", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, response } = await sdkClient.GET("/healthz");
      if (data) {
        return { ok: response.ok, health: data };
      }
      if (response?.status === 503) {
        const body = (await response
          .clone()
          .json()
          .catch(() => null)) as HealthzResponse | null;
        if (body) {
          return { ok: false, health: body };
        }
      }
      throw new Error(`Health probe failed (${response?.status ?? "network"})`);
    },
    refetchInterval: 8_000,
    retry: 0,
  });

  const handleToggleTheme = () => {
    const next = resolvedTheme === "dark" ? "light" : "dark";
    void setTheme(next);
  };

  const handleSelectNav = (id: StudioRouteId) => {
    onSelectRoute(id);
    setMobileMenuOpen(false);
  };

  const healthData = healthQuery.data?.health;
  const isHealthy = Boolean(healthQuery.data?.ok);
  const isDegraded = healthQuery.data !== undefined && !healthQuery.data.ok;

  const probeBadge = healthQuery.isPending ? (
    <Badge variant="dashed" dot="ring">
      Probing
    </Badge>
  ) : isHealthy ? (
    <Badge variant="solid" dot="solid">
      Engine Ready
    </Badge>
  ) : isDegraded ? (
    <Badge variant="double">Engine Degraded</Badge>
  ) : (
    <Badge variant="muted">Unreachable</Badge>
  );

  const versionLabel = healthData?.version || desktopState?.engine_version || APP_FALLBACK_VERSION;
  const halLabel = healthData
    ? `${healthData.backend.toUpperCase()} · ${healthData.device_name}`
    : "HAL probe pending";
  const bridgeStatusLabel = isDesktop
    ? desktopState?.local_http_bridge.running
      ? `HTTP BRIDGE ON · ${desktopState.local_http_bridge.listen_addr ?? ""}`
      : "HTTP BRIDGE OFF (IPC ONLY)"
    : remoteBaseUrl
      ? `REMOTE · ${remoteBaseUrl}`
      : "WEB ORIGIN TRANSPORT";

  return (
    <div className="flex h-screen min-h-0 flex-col bg-[var(--surface-canvas)] text-[var(--fg-primary)]">
      <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-default)] bg-[var(--surface-canvas)] px-3 sm:px-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            aria-label={mobileMenuOpen ? "Close navigation" : "Open navigation"}
            aria-expanded={mobileMenuOpen}
            className="lg:hidden px-1.5"
          >
            {mobileMenuOpen ? (
              <X className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Menu className="h-4 w-4" aria-hidden="true" />
            )}
          </Button>
          <div className="flex items-center gap-2 text-[var(--fg-primary)]">
            <PrismLogo className="h-5 w-5 shrink-0" />
            <span className="font-mono text-xs font-semibold tracking-[0.16em] uppercase whitespace-nowrap">
              PRISM INFER
            </span>
          </div>
          <Badge variant="outline" className="hidden sm:inline-flex">
            {connectionMode === "local_engine" ? "LOCAL IPC" : "REMOTE"}
          </Badge>
        </div>

        <div className="flex items-center gap-2">
          {probeBadge}
          <Button
            variant="secondary"
            size="sm"
            onClick={handleToggleTheme}
            aria-label={`Switch to ${resolvedTheme === "dark" ? "light" : "dark"} monochrome theme`}
            leftIcon={
              resolvedTheme === "dark" ? (
                <Sun className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
          >
            <span className="hidden sm:inline">{resolvedTheme === "dark" ? "Light" : "Dark"}</span>
          </Button>
        </div>
      </header>

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <nav
          aria-label="Studio Workspace Navigation"
          className={cn(
            "w-56 shrink-0 flex-col border-r border-[var(--border-default)] bg-[var(--surface-subtle)] p-2.5",
            mobileMenuOpen
              ? "fixed inset-x-0 top-12 bottom-8 z-30 flex w-full border-r-0 border-b lg:static lg:w-56 lg:border-b-0 lg:border-r"
              : "hidden lg:flex",
          )}
        >
          <div className="space-y-1">
            {navItems.map((item) => {
              const Icon = ROUTE_ICONS[item.id];
              const isActive = item.id === activeRoute;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => handleSelectNav(item.id)}
                  className={cn(
                    "flex w-full items-center gap-2.5 rounded-[var(--radius-sm)] border px-3 py-2 text-left transition-colors cursor-pointer",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)]",
                    isActive
                      ? "border-[var(--border-strong)] bg-[var(--surface-inverse)] text-[var(--fg-inverse)]"
                      : "border-transparent text-[var(--fg-secondary)] hover:border-[var(--border-default)] hover:bg-[var(--surface-elevated)] hover:text-[var(--fg-primary)]",
                  )}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold leading-tight truncate">{item.label}</div>
                    <div
                      className={cn(
                        "text-[11px] leading-tight truncate",
                        isActive ? "opacity-80" : "text-[var(--fg-muted)]",
                      )}
                    >
                      {item.subtitle}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="mt-auto border-t border-[var(--border-subtle)] pt-3 px-2 font-mono text-[11px] text-[var(--fg-muted)] space-y-1">
            <p className="uppercase tracking-wider text-[var(--fg-secondary)]">
              Monochrome B&amp;W
            </p>
            <p className="tabular-nums">Loaded models: {healthData?.models.length ?? 0}</p>
          </div>
        </nav>

        <main className="min-w-0 flex-1 overflow-y-auto bg-[var(--surface-canvas)]">
          {children}
        </main>
      </div>

      <footer className="flex h-8 shrink-0 items-center justify-between gap-3 border-t border-[var(--border-default)] bg-[var(--surface-subtle)] px-3 sm:px-4 font-mono text-[11px] text-[var(--fg-muted)] tabular-nums overflow-hidden">
        <div className="flex items-center gap-3 min-w-0">
          <span className="font-semibold text-[var(--fg-primary)] shrink-0">
            v{versionLabel.replace(/^v/, "")}
          </span>
          <span className="truncate">{halLabel}</span>
        </div>
        <span className="hidden sm:inline truncate">{bridgeStatusLabel}</span>
      </footer>
    </div>
  );
}
