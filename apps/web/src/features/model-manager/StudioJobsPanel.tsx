import type { ModelPullSource, QuantizationMode, StudioJobRecord } from "@prism-infer/sdk";
import { useQuery } from "@tanstack/react-query";
import { Download, FolderOpen, Package, RefreshCw, X } from "lucide-react";
import { useId, useState } from "react";
import { formatBytes } from "@/entities/device";
import { JobStatusBadge } from "@/entities/job";
import { pickDirectory, useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  ErrorRetryBanner,
  ForbiddenNotice,
  Input,
  Label,
  Select,
  SkeletonBlock,
} from "@/shared/ui";
import { extractSdkError, PULL_SOURCE_OPTIONS, QUANT_OPTIONS } from "./types.ts";

function formatTimestamp(unixMs: number): string {
  if (!Number.isFinite(unixMs) || unixMs <= 0) {
    return "--";
  }
  return new Date(unixMs).toLocaleTimeString();
}

/** Pull / `.prism` Pack background job launcher and live status poller. */
export function StudioJobsPanel() {
  const { sdkClient, capabilities, connectionMode, remoteBaseUrl } = useStudio();
  const baseId = useId();
  const [activeTab, setActiveTab] = useState<"pull" | "pack">("pull");

  // Pull form state
  const [pullSource, setPullSource] = useState<ModelPullSource>("model_scope");
  const [pullRepo, setPullRepo] = useState("");
  const [pullFile, setPullFile] = useState("");
  const [pullOutDir, setPullOutDir] = useState("");
  const [pullRevision, setPullRevision] = useState("");
  const [pullSha256, setPullSha256] = useState("");

  // Pack form state
  const [packModelDir, setPackModelDir] = useState("");
  const [packOutputPath, setPackOutputPath] = useState("");
  const [packQuant, setPackQuant] = useState<QuantizationMode>("w8_hadamard_auto");

  const [submitting, setSubmitting] = useState(false);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const jobsQuery = useQuery({
    queryKey: ["studio-jobs", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/jobs");
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data.jobs;
    },
    refetchInterval: (query) => {
      const jobs = query.state.data;
      const hasActive = jobs?.some((j) => j.status === "queued" || j.status === "running");
      return hasActive ? 2_500 : 12_000;
    },
  });

  const handleStartPull = async () => {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const { data, error, response } = await sdkClient.POST("/admin/v1/studio/jobs/pull", {
        body: {
          source: pullSource,
          repo: pullRepo.trim(),
          file: pullFile.trim(),
          out_dir: pullOutDir.trim(),
          revision: pullRevision.trim() || null,
          sha256: pullSha256.trim() || null,
        },
      });
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        setSubmitError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await jobsQuery.refetch();
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartPack = async () => {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const { data, error, response } = await sdkClient.POST("/admin/v1/studio/jobs/pack", {
        body: {
          model_dir: packModelDir.trim(),
          output_path: packOutputPath.trim(),
          quantization: packQuant,
        },
      });
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        setSubmitError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await jobsQuery.refetch();
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleBrowse = async (target: "pullOutDir" | "packModelDir") => {
    try {
      const dir = await pickDirectory(
        target === "pullOutDir"
          ? "Select Pull Destination Directory"
          : "Select Source Model Directory",
      );
      if (!dir) {
        return;
      }
      if (target === "pullOutDir") {
        setPullOutDir(dir);
      } else {
        setPackModelDir(dir);
      }
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCancelJob = async (jobId: string) => {
    setCancellingJobId(jobId);
    setSubmitError(null);
    try {
      const { data, error, response } = await sdkClient.POST(
        "/admin/v1/studio/jobs/{job_id}/cancel",
        {
          params: { path: { job_id: jobId } },
        },
      );
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        setSubmitError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await jobsQuery.refetch();
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      setCancellingJobId(null);
    }
  };

  const jobsErr = jobsQuery.error as (Error & { status?: number; code?: string }) | null;
  const jobs: readonly StudioJobRecord[] = jobsQuery.data ?? [];

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Asset Jobs (Pull &amp; .prism Pack)</CardTitle>
          <CardDescription>
            Download weights from ModelScope/HF Mirror/HuggingFace/Offline Bundle or quantize into
            .prism.
          </CardDescription>
        </div>
        <div className="flex items-center gap-2" role="tablist" aria-label="Job Type">
          <Button
            role="tab"
            aria-selected={activeTab === "pull"}
            variant={activeTab === "pull" ? "primary" : "secondary"}
            size="sm"
            onClick={() => setActiveTab("pull")}
            leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            Pull Weights
          </Button>
          <Button
            role="tab"
            aria-selected={activeTab === "pack"}
            variant={activeTab === "pack" ? "primary" : "secondary"}
            size="sm"
            onClick={() => setActiveTab("pack")}
            leftIcon={<Package className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            Pack .prism
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-5">
        {submitError ? <ErrorRetryBanner title="Job Rejected" message={submitError} /> : null}

        {activeTab === "pull" ? (
          <div className="space-y-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pull-source`}>Source</Label>
                <Select
                  id={`${baseId}-pull-source`}
                  value={pullSource}
                  onChange={(e) => setPullSource(e.target.value as ModelPullSource)}
                  className="text-xs"
                >
                  {PULL_SOURCE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pull-repo`}>Repository / Bundle</Label>
                <Input
                  id={`${baseId}-pull-repo`}
                  value={pullRepo}
                  onChange={(e) => setPullRepo(e.target.value)}
                  placeholder="Qwen/Qwen3-8B-GGUF"
                  className="font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pull-file`}>Target File</Label>
                <Input
                  id={`${baseId}-pull-file`}
                  value={pullFile}
                  onChange={(e) => setPullFile(e.target.value)}
                  placeholder="qwen3-8b-q4_k_m.gguf"
                  className="font-mono text-xs"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="flex items-end gap-2">
                <div className="flex-1 space-y-1.5">
                  <Label htmlFor={`${baseId}-pull-outdir`}>Output Directory</Label>
                  <Input
                    id={`${baseId}-pull-outdir`}
                    value={pullOutDir}
                    onChange={(e) => setPullOutDir(e.target.value)}
                    placeholder="/models/qwen3-8b"
                    className="font-mono text-xs"
                  />
                </div>
                {capabilities.supportsFilePicker ? (
                  <Button
                    variant="secondary"
                    size="md"
                    onClick={() => void handleBrowse("pullOutDir")}
                    aria-label="Browse output directory"
                    leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Dir
                  </Button>
                ) : null}
              </div>

              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pull-rev`}>Revision (Optional)</Label>
                <Input
                  id={`${baseId}-pull-rev`}
                  value={pullRevision}
                  onChange={(e) => setPullRevision(e.target.value)}
                  placeholder="main"
                  className="font-mono text-xs"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pull-sha`}>SHA256 (Optional)</Label>
                <Input
                  id={`${baseId}-pull-sha`}
                  value={pullSha256}
                  onChange={(e) => setPullSha256(e.target.value)}
                  placeholder="Hex digest verification"
                  className="font-mono text-xs"
                />
              </div>
            </div>

            <div className="flex justify-end pt-1">
              <Button
                variant="primary"
                size="sm"
                loading={submitting}
                disabled={!pullRepo.trim() || !pullFile.trim() || !pullOutDir.trim()}
                onClick={() => void handleStartPull()}
                leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Start Pull Job
              </Button>
            </div>
          </div>
        ) : (
          <div className="space-y-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="flex items-end gap-2">
                <div className="flex-1 space-y-1.5">
                  <Label htmlFor={`${baseId}-pack-dir`}>Source Model Directory</Label>
                  <Input
                    id={`${baseId}-pack-dir`}
                    value={packModelDir}
                    onChange={(e) => setPackModelDir(e.target.value)}
                    placeholder="/models/qwen3-8b-hf"
                    className="font-mono text-xs"
                  />
                </div>
                {capabilities.supportsFilePicker ? (
                  <Button
                    variant="secondary"
                    size="md"
                    onClick={() => void handleBrowse("packModelDir")}
                    aria-label="Browse source directory"
                    leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Dir
                  </Button>
                ) : null}
              </div>

              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pack-out`}>Output .prism Path</Label>
                <Input
                  id={`${baseId}-pack-out`}
                  value={packOutputPath}
                  onChange={(e) => setPackOutputPath(e.target.value)}
                  placeholder="/models/qwen3-8b.prism"
                  className="font-mono text-xs"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor={`${baseId}-pack-quant`}>Target Quantization</Label>
                <Select
                  id={`${baseId}-pack-quant`}
                  value={packQuant}
                  onChange={(e) => setPackQuant(e.target.value as QuantizationMode)}
                  className="text-xs"
                >
                  {QUANT_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </Select>
              </div>
            </div>

            <div className="flex justify-end pt-1">
              <Button
                variant="primary"
                size="sm"
                loading={submitting}
                disabled={!packModelDir.trim() || !packOutputPath.trim()}
                onClick={() => void handleStartPack()}
                leftIcon={<Package className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Start Pack Job
              </Button>
            </div>
          </div>
        )}

        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[var(--fg-secondary)]">
              Recent Background Jobs
            </span>
            <Button
              variant="ghost"
              size="sm"
              loading={jobsQuery.isFetching}
              onClick={() => void jobsQuery.refetch()}
              leftIcon={<RefreshCw className="h-3 w-3" aria-hidden="true" />}
            >
              Refresh
            </Button>
          </div>

          {jobsQuery.isPending ? (
            <SkeletonBlock lines={3} />
          ) : jobsErr ? (
            jobsErr.status === 401 || jobsErr.status === 403 ? (
              <ForbiddenNotice title="Authentication Required" reason={jobsErr.message} />
            ) : (
              <ErrorRetryBanner
                title="Failed to Load Jobs"
                errorCode={jobsErr.code}
                message={jobsErr.message}
                onRetry={() => void jobsQuery.refetch()}
                retrying={jobsQuery.isFetching}
              />
            )
          ) : jobs.length === 0 ? (
            <EmptyState
              title="No Pull / Pack Jobs Recorded"
              description="Submitted weight downloads and .prism quantization tasks will appear here."
            />
          ) : (
            <div className="space-y-2">
              {jobs.map((job) => {
                const isCancellable = job.status === "queued" || job.status === "running";
                const progressPct =
                  typeof job.progress_pct === "number" && Number.isFinite(job.progress_pct)
                    ? Math.max(0, Math.min(100, job.progress_pct))
                    : null;
                const hasBytes =
                  typeof job.bytes_processed === "number" && Number.isFinite(job.bytes_processed);
                const hasTotalBytes =
                  typeof job.total_bytes === "number" &&
                  Number.isFinite(job.total_bytes) &&
                  job.total_bytes > 0;

                return (
                  <div
                    key={job.id}
                    className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-elevated)] p-3 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <JobStatusBadge status={job.status} kind={job.kind} />
                        <span className="text-xs font-medium text-[var(--fg-primary)]">
                          {job.summary}
                        </span>
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--fg-muted)] tabular-nums">
                        <Badge variant="muted">{job.id}</Badge>
                        <span>{formatTimestamp(job.updated_at_unix_ms)}</span>
                        {isCancellable ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            loading={cancellingJobId === job.id}
                            disabled={cancellingJobId !== null && cancellingJobId !== job.id}
                            onClick={() => void handleCancelJob(job.id)}
                            leftIcon={<X className="h-3 w-3" aria-hidden="true" />}
                          >
                            Cancel
                          </Button>
                        ) : null}
                      </div>
                    </div>

                    {progressPct !== null ? (
                      <div className="space-y-1">
                        <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                          <span className="text-[var(--fg-secondary)]">
                            {hasBytes
                              ? hasTotalBytes && job.total_bytes
                                ? `${formatBytes(job.bytes_processed ?? 0)} / ${formatBytes(job.total_bytes)}`
                                : formatBytes(job.bytes_processed ?? 0)
                              : "Progress"}
                          </span>
                          <span className="font-semibold text-[var(--fg-primary)]">
                            {progressPct.toFixed(0)}%
                          </span>
                        </div>
                        <div
                          role="progressbar"
                          aria-label={`${job.summary} progress`}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={Math.round(progressPct)}
                          className="h-2 w-full overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-default)] bg-[var(--surface-subtle)]"
                        >
                          <div
                            className="h-full bg-[var(--fg-primary)] transition-[width] duration-200"
                            style={{ width: `${progressPct}%` }}
                          />
                        </div>
                      </div>
                    ) : null}

                    {job.output_path ? (
                      <p className="font-mono text-[11px] text-[var(--fg-secondary)] break-all">
                        Output: {job.output_path}
                      </p>
                    ) : null}
                    {job.error ? (
                      <p
                        role="alert"
                        className="rounded-[var(--radius-xs)] border border-[var(--status-error-border)] bg-[var(--status-error-bg)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--status-error-fg)] break-words"
                      >
                        {job.error}
                      </p>
                    ) : null}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
