import { useCallback, useEffect, useState } from "react";
import { BatchesPanel } from "@/features/batches";
import { ChatPlayground } from "@/features/chat-playground";
import { DeploySettings } from "@/features/deploy-settings";
import { ModelManager } from "@/features/model-manager";
import { RetrievalLab } from "@/features/retrieval-lab";
import { TelemetryMonitor } from "@/features/telemetry-monitor";
import { type StudioRouteId, StudioShell } from "@/widgets/studio-shell";
import { formatHashForRoute, parseRouteFromHash, ROUTES } from "./types.ts";

/** Hash-synchronized workspace router compatible with Tauri local protocol and `/dashboard`. */
export function StudioRoutes() {
  const [activeRoute, setActiveRoute] = useState<StudioRouteId>(() => {
    if (typeof window === "undefined") {
      return "chat";
    }
    if (window.location.hash) {
      return parseRouteFromHash(window.location.hash);
    }
    const lastSegment =
      window.location.pathname
        .replace(/^\/+|\/+$/g, "")
        .split("/")
        .pop() ?? "";
    return parseRouteFromHash(lastSegment);
  });

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }
    if (!window.location.hash) {
      window.location.replace(formatHashForRoute(activeRoute));
    }
    const onHashChange = () => {
      setActiveRoute(parseRouteFromHash(window.location.hash));
    };
    window.addEventListener("hashchange", onHashChange);
    return () => {
      window.removeEventListener("hashchange", onHashChange);
    };
  }, [activeRoute]);

  const navigate = useCallback((route: StudioRouteId) => {
    setActiveRoute(route);
    if (typeof window !== "undefined") {
      const targetHash = formatHashForRoute(route);
      if (window.location.hash !== targetHash) {
        window.location.hash = targetHash;
      }
    }
  }, []);

  const renderPage = () => {
    switch (activeRoute) {
      case "chat":
        return <ChatPlayground onNavigateModels={() => navigate("models")} />;
      case "models":
        return <ModelManager onNavigateChat={() => navigate("chat")} />;
      case "batches":
        return <BatchesPanel />;
      case "telemetry":
        return <TelemetryMonitor />;
      case "retrieval":
        return <RetrievalLab onNavigateModels={() => navigate("models")} />;
      case "deploy":
        return <DeploySettings />;
    }
  };

  return (
    <StudioShell activeRoute={activeRoute} onSelectRoute={navigate} navItems={ROUTES}>
      {renderPage()}
    </StudioShell>
  );
}
