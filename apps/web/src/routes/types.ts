import type { StudioNavItem, StudioRouteId } from "@/widgets/studio-shell";

export interface RouteDescriptor extends StudioNavItem {
  readonly path: string;
}

export const ROUTES: readonly RouteDescriptor[] = [
  {
    id: "chat",
    path: "#/chat",
    label: "Chat Playground",
    subtitle: "Persistent SSE & tool workbench",
  },
  {
    id: "models",
    path: "#/models",
    label: "Model Deployment",
    subtitle: "Scan, reconcile & jobs",
  },
  {
    id: "batches",
    path: "#/batches",
    label: "Batch Jobs",
    subtitle: "JSONL files & offline queue",
  },
  {
    id: "telemetry",
    path: "#/telemetry",
    label: "Hardware Telemetry",
    subtitle: "Latency, VRAM & HAL",
  },
  {
    id: "retrieval",
    path: "#/retrieval",
    label: "Retrieval Lab",
    subtitle: "Embeddings & rerank",
  },
  {
    id: "deploy",
    path: "#/deploy",
    label: "Deploy & Settings",
    subtitle: "IPC, bridge & snippets",
  },
];

const ROUTE_IDS = new Set<StudioRouteId>(ROUTES.map((r) => r.id));

/** Parse current URL hash into a valid `StudioRouteId` (defaults to `"chat"`). */
export function parseRouteFromHash(hash: string): StudioRouteId {
  const cleaned = hash.replace(/^#\/?/, "").split("?")[0]?.trim().toLowerCase() ?? "";
  if (ROUTE_IDS.has(cleaned as StudioRouteId)) {
    return cleaned as StudioRouteId;
  }
  return "chat";
}

export function formatHashForRoute(route: StudioRouteId): string {
  return `#/${route}`;
}
