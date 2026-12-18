import type { BatchObject } from "@prism-infer/sdk";
import { useQuery } from "@tanstack/react-query";
import { Download, Eye, RefreshCw, XCircle } from "lucide-react";
import { parseSdkError, triggerTextFileDownload } from "@/shared/api";
import { useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorRetryBanner,
  PendingSpinner,
  SkeletonBlock,
} from "@/shared/ui";
import {
  computeBatchProgressPercent,
  formatUnixSeconds,
  getBatchStatusBadgeStyle,
  isActiveBatchStatus,
  isCancellableBatchStatus,
} from "./types.ts";

export interface BatchDetailCardProps {
  batchId: string;
  cancellingBatchId: string | null;
  downloadingFileId: string | null;
  onCancelBatch: (batchId: string) => void;
  onPreviewFile: (fileId: string, filename: string) => void;
  onDownloadFile: (fileId: string, filename: string) => void;
  onClose: () => void;
}

/** Live detail inspector (`GET /v1/batches/{id}`) with progress, cancellation, and JSONL downloads. */
export function BatchDetailCard({
  batchId,
  cancellingBatchId,
  downloadingFileId,
  onCancelBatch,
  onPreviewFile,
  onDownloadFile,
  onClose,
}: BatchDetailCardProps) {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();

  const detailQuery = useQuery({
    queryKey: ["batch-detail", batchId, connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/batches/{id}", {
        params: { path: { id: batchId } },
      });
      if (error || !data) {
        const parsed = parseSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data;
    },
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status && isActiveBatchStatus(status) ? 2_000 : false;
    },
  });

  const batch: BatchObject | undefined = detailQuery.data;
  const err = detailQuery.error as (Error & { status?: number; code?: string }) | null;

  const handleExportMetadata = () => {
    if (!batch) {
      return;
    }
    triggerTextFileDownload(
      `${batch.id}.meta.json`,
      JSON.stringify(batch, null, 2),
      "application/json;charset=utf-8",
    );
  };

  return (
    <Card selected>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <CardTitle className="flex flex-wrap items-center gap-2 font-mono text-sm">
            <span className="truncate">{batchId}</span>
            {batch ? (
              <Badge
                variant={getBatchStatusBadgeStyle(batch.status).variant}
                dot={getBatchStatusBadgeStyle(batch.status).dot}
              >
                {getBatchStatusBadgeStyle(batch.status).label}
              </Badge>
            ) : null}
          </CardTitle>
          <CardDescription>Live metadata via GET /v1/batches/&#123;id&#125;</CardDescription>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void detailQuery.refetch()}
            disabled={detailQuery.isFetching}
            leftIcon={
              <RefreshCw
                className={detailQuery.isFetching ? "h-3 w-3 animate-spin" : "h-3 w-3"}
                aria-hidden="true"
              />
            }
          >
            Refresh
          </Button>
          {batch ? (
            <Button variant="secondary" size="sm" onClick={handleExportMetadata}>
              Save Meta
            </Button>
          ) : null}
          <Button variant="ghost" size="sm" onClick={onClose}>
            Close
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {detailQuery.isPending ? (
          <SkeletonBlock lines={4} />
        ) : err ? (
          <ErrorRetryBanner
            title="Failed to Load Batch Details"
            errorCode={err.code}
            message={err.message}
            onRetry={() => void detailQuery.refetch()}
            retrying={detailQuery.isFetching}
          />
        ) : batch ? (
          <>
            {isActiveBatchStatus(batch.status) ? (
              <PendingSpinner
                label={`Batch ${batch.status}`}
                detail={`${batch.request_counts.completed} completed · ${batch.request_counts.failed} failed · ${batch.request_counts.total} total`}
                progressPercent={computeBatchProgressPercent(batch)}
                onCancel={
                  isCancellableBatchStatus(batch.status) && cancellingBatchId !== batch.id
                    ? () => onCancelBatch(batch.id)
                    : undefined
                }
                cancelLabel={cancellingBatchId === batch.id ? "Cancelling..." : "Cancel Batch"}
              />
            ) : null}

            <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-2.5">
                <dt className="font-mono text-[11px] uppercase text-[var(--fg-muted)]">Endpoint</dt>
                <dd className="mt-1 font-mono text-xs font-medium text-[var(--fg-primary)]">
                  {batch.endpoint}
                </dd>
              </div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-2.5">
                <dt className="font-mono text-[11px] uppercase text-[var(--fg-muted)]">
                  Progress (Done / Total)
                </dt>
                <dd className="mt-1 font-mono text-xs font-semibold tabular-nums text-[var(--fg-primary)]">
                  {`${batch.request_counts.completed} / ${batch.request_counts.total} (${computeBatchProgressPercent(batch)}%) · Failed: ${batch.request_counts.failed}`}
                </dd>
              </div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-2.5">
                <dt className="font-mono text-[11px] uppercase text-[var(--fg-muted)]">Created</dt>
                <dd className="mt-1 font-mono text-xs tabular-nums text-[var(--fg-secondary)]">
                  {formatUnixSeconds(batch.created_at)}
                </dd>
              </div>
              <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-2.5">
                <dt className="font-mono text-[11px] uppercase text-[var(--fg-muted)]">
                  Finished / Window
                </dt>
                <dd className="mt-1 font-mono text-xs tabular-nums text-[var(--fg-secondary)]">
                  {batch.completed_at
                    ? formatUnixSeconds(batch.completed_at)
                    : batch.cancelled_at
                      ? `Cancelled ${formatUnixSeconds(batch.cancelled_at)}`
                      : batch.completion_window}
                </dd>
              </div>
            </dl>

            <div className="flex flex-wrap items-center gap-2 border-t border-[var(--border-subtle)] pt-3">
              <Button
                variant="secondary"
                size="sm"
                loading={downloadingFileId === batch.input_file_id}
                onClick={() => onPreviewFile(batch.input_file_id, `${batch.input_file_id}.jsonl`)}
                leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Inspect Input
              </Button>
              <Button
                variant="secondary"
                size="sm"
                loading={downloadingFileId === batch.input_file_id}
                onClick={() => onDownloadFile(batch.input_file_id, `${batch.id}-input.jsonl`)}
                leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Download Input
              </Button>

              {batch.output_file_id ? (
                <>
                  <Button
                    variant="primary"
                    size="sm"
                    loading={downloadingFileId === batch.output_file_id}
                    onClick={() =>
                      onPreviewFile(batch.output_file_id ?? "", `${batch.id}-output.jsonl`)
                    }
                    leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Inspect Output
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    loading={downloadingFileId === batch.output_file_id}
                    onClick={() =>
                      onDownloadFile(batch.output_file_id ?? "", `${batch.id}-output.jsonl`)
                    }
                    leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Download Output JSONL
                  </Button>
                </>
              ) : null}

              {batch.error_file_id ? (
                <>
                  <Button
                    variant="secondary"
                    size="sm"
                    loading={downloadingFileId === batch.error_file_id}
                    onClick={() =>
                      onPreviewFile(batch.error_file_id ?? "", `${batch.id}-errors.jsonl`)
                    }
                    leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Inspect Errors
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    loading={downloadingFileId === batch.error_file_id}
                    onClick={() =>
                      onDownloadFile(batch.error_file_id ?? "", `${batch.id}-errors.jsonl`)
                    }
                    leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Download Error JSONL
                  </Button>
                </>
              ) : null}

              {isCancellableBatchStatus(batch.status) ? (
                <Button
                  variant="danger"
                  size="sm"
                  loading={cancellingBatchId === batch.id}
                  onClick={() => onCancelBatch(batch.id)}
                  leftIcon={<XCircle className="h-3.5 w-3.5" aria-hidden="true" />}
                >
                  Cancel Batch
                </Button>
              ) : null}
            </div>
          </>
        ) : null}
      </CardContent>
    </Card>
  );
}
