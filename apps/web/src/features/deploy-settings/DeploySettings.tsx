import { useQuery } from "@tanstack/react-query";
import { useStudio } from "@/shared/platform";
import { ErrorRetryBanner, ForbiddenNotice } from "@/shared/ui";
import { ConnectionCard } from "./ConnectionCard.tsx";
import { HardwareConfigCard } from "./HardwareConfigCard.tsx";
import { LocalBridgeCard } from "./LocalBridgeCard.tsx";
import { SnippetsCard } from "./SnippetsCard.tsx";
import { ThemeDiagnosticsCard } from "./ThemeDiagnosticsCard.tsx";

export type DeploySettingsProps = Record<string, never>;

interface RuntimeFetchError extends Error {
  status?: number;
  code?: string;
}

function makeRuntimeError(error: unknown, response?: Response): RuntimeFetchError {
  const status = response?.status ?? 500;
  let message = `Failed to load studio runtime (${status})`;
  let code = `HTTP_${status}`;
  if (
    typeof error === "object" &&
    error !== null &&
    "error" in error &&
    typeof error.error === "object" &&
    error.error !== null
  ) {
    const body = error.error as { message?: unknown; code?: unknown };
    if (typeof body.message === "string" && body.message.trim()) {
      message = body.message;
    }
    if (typeof body.code === "string" && body.code.trim()) {
      code = body.code;
    }
  }
  return Object.assign(new Error(message), { status, code });
}

/** Connection mode, local HTTP bridge toggle, client integration snippets, theme & diagnostics. */
export function DeploySettings(_props: DeploySettingsProps) {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();

  const runtimeQuery = useQuery({
    queryKey: ["studio-runtime", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/runtime");
      if (error || !data) {
        throw makeRuntimeError(error, response);
      }
      return data;
    },
    retry: 0,
  });

  const runtimeErr = runtimeQuery.error as RuntimeFetchError | null;
  const firstReadyModel =
    runtimeQuery.data?.models.find((m) => m.runtime_status === "ready")?.model_id ??
    runtimeQuery.data?.models[0]?.model_id ??
    "";

  return (
    <section aria-label="Deploy and Settings" className="space-y-6 p-4 sm:p-6">
      <header>
        <h1 className="text-lg font-semibold tracking-tight text-[var(--fg-primary)]">
          Deploy &amp; Studio Settings
        </h1>
        <p className="text-xs text-[var(--fg-muted)]">
          Configure local IPC vs remote daemon endpoints, toggle local HTTP serving, copy SDK
          snippets, and manage monochrome appearance.
        </p>
      </header>

      {runtimeErr ? (
        runtimeErr.status === 401 || runtimeErr.status === 403 ? (
          <ForbiddenNotice
            title="Runtime Overview Restricted"
            reason={
              runtimeErr.message ||
              "Configure a valid Bearer API key below to inspect `/admin/v1/studio/runtime`."
            }
          />
        ) : (
          <ErrorRetryBanner
            title="Studio Runtime Unavailable"
            errorCode={runtimeErr.code}
            message={runtimeErr.message}
            onRetry={() => void runtimeQuery.refetch()}
            retrying={runtimeQuery.isFetching}
          />
        )
      ) : null}

      <ConnectionCard />
      <HardwareConfigCard />
      <LocalBridgeCard />
      <SnippetsCard defaultModelId={firstReadyModel} />
      <ThemeDiagnosticsCard />
    </section>
  );
}
