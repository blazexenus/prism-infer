import type { BatchObject } from "@prism-infer/sdk";
import { AlertTriangle, Download, Eye, Layers, RefreshCw, XCircle } from "lucide-react";
import { cn } from "@/shared/lib/cn";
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
  SkeletonBlock,
} from "@/shared/ui";
import {
  computeBatchProgressPercent,
  formatUnixSeconds,
  getBatchStatusBadgeStyle,
  isCancellableBatchStatus,
} from "./types.ts";

export interface BatchListTableProps {
  batches: readonly BatchObject[];
  selectedBatchId: string | null;
  cancellingBatchId: string | null;
  downloadingFileId: string | null;
  isPending: boolean;
  isFetching: boolean;
  error: (Error & { status?: number; code?: string }) | null;
  onRefresh: () => void;
  onToggleSelect: (batchId: string) => void;
  onDownloadFile: (fileId: string, filename: string) => void;
  onCancelBatch: (batchId: string) => void;
}

/** Batch queue table card displaying progress bars, status badges, and row actions. */
export function BatchListTable({
  batches,
  selectedBatchId,
  cancellingBatchId,
  downloadingFileId,
  isPending,
  isFetching,
  error,
  onRefresh,
  onToggleSelect,
  onDownloadFile,
  onCancelBatch,
}: BatchListTableProps) {
  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle className="flex items-center gap-2">
            <Layers className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>Batch Queue</span>
          </CardTitle>
          <CardDescription>
            Select any batch row to inspect live details, progress counts, and output JSONL.
          </CardDescription>
        </div>
        <Button
          variant="secondary"
          size="sm"
          onClick={onRefresh}
          disabled={isFetching}
          leftIcon={
            <RefreshCw
              className={isFetching ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"}
              aria-hidden="true"
            />
          }
        >
          Refresh
        </Button>
      </CardHeader>

      <CardContent>
        {isPending ? (
          <div className="space-y-2">
            <SkeletonBlock className="h-10" />
            <SkeletonBlock className="h-10" />
            <SkeletonBlock className="h-10" />
          </div>
        ) : error ? (
          <ErrorRetryBanner
            title="Unable to List Batches"
            errorCode={error.code}
            message={error.message}
            onRetry={onRefresh}
            retrying={isFetching}
          />
        ) : batches.length === 0 ? (
          <EmptyState
            icon={<Layers className="h-6 w-6 stroke-[1.5]" />}
            title="No Batch Jobs Yet"
            description="Upload a JSONL file above and submit a batch job to run offline completions, embeddings, or reranking."
          />
        ) : (
          <div className="overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-default)] bg-[var(--surface-subtle)] font-mono text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
                  <th className="px-3 py-2 font-medium">Batch ID</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 font-medium">Endpoint</th>
                  <th className="px-3 py-2 font-medium">Progress</th>
                  <th className="px-3 py-2 font-medium">Created</th>
                  <th className="px-3 py-2 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {batches.map((batch) => {
                  const isSelected = selectedBatchId === batch.id;
                  const statusStyle = getBatchStatusBadgeStyle(batch.status);
                  const pct = computeBatchProgressPercent(batch);
                  const cancellable = isCancellableBatchStatus(batch.status);

                  return (
                    <tr
                      key={batch.id}
                      className={cn(
                        "transition-colors",
                        isSelected
                          ? "bg-[var(--surface-subtle)] outline outline-1 -outline-offset-1 outline-[var(--border-strong)]"
                          : "hover:bg-[var(--surface-subtle)]",
                      )}
                    >
                      <td className="px-3 py-2.5 font-mono text-xs font-medium text-[var(--fg-primary)] whitespace-nowrap">
                        {batch.id}
                      </td>
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <Badge variant={statusStyle.variant} dot={statusStyle.dot}>
                          {batch.status === "failed" ? (
                            <span className="inline-flex items-center gap-1">
                              <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
                              <span>{statusStyle.label}</span>
                            </span>
                          ) : (
                            statusStyle.label
                          )}
                        </Badge>
                      </td>
                      <td className="px-3 py-2.5 font-mono text-xs text-[var(--fg-secondary)] whitespace-nowrap">
                        {batch.endpoint}
                      </td>
                      <td className="px-3 py-2.5 min-w-[170px]">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                            <span className="text-[var(--fg-primary)]">
                              {`${batch.request_counts.completed}/${batch.request_counts.total}`}
                            </span>
                            <span className="text-[var(--fg-muted)]">
                              {`${pct}%${batch.request_counts.failed > 0 ? ` · ${batch.request_counts.failed} err` : ""}`}
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-canvas)]">
                            <div
                              className="h-full bg-[var(--fg-primary)] transition-[width]"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 font-mono tabular-nums text-[var(--fg-muted)] whitespace-nowrap">
                        {formatUnixSeconds(batch.created_at)}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center justify-end gap-1.5">
                          <Button
                            variant={isSelected ? "primary" : "secondary"}
                            size="sm"
                            className="h-7 px-2"
                            onClick={() => onToggleSelect(batch.id)}
                            leftIcon={<Eye className="h-3 w-3" aria-hidden="true" />}
                          >
                            Details
                          </Button>
                          {batch.output_file_id && batch.status === "completed" ? (
                            <Button
                              variant="secondary"
                              size="sm"
                              className="h-7 px-2"
                              loading={downloadingFileId === batch.output_file_id}
                              onClick={() =>
                                onDownloadFile(
                                  batch.output_file_id ?? "",
                                  `${batch.id}-output.jsonl`,
                                )
                              }
                              leftIcon={<Download className="h-3 w-3" aria-hidden="true" />}
                            >
                              Output
                            </Button>
                          ) : null}
                          {batch.error_file_id ? (
                            <Button
                              variant="secondary"
                              size="sm"
                              className="h-7 px-2"
                              loading={downloadingFileId === batch.error_file_id}
                              onClick={() =>
                                onDownloadFile(
                                  batch.error_file_id ?? "",
                                  `${batch.id}-errors.jsonl`,
                                )
                              }
                              leftIcon={<Download className="h-3 w-3" aria-hidden="true" />}
                            >
                              Errors
                            </Button>
                          ) : null}
                          {cancellable ? (
                            <Button
                              variant="danger"
                              size="sm"
                              className="h-7 px-2"
                              loading={cancellingBatchId === batch.id}
                              onClick={() => onCancelBatch(batch.id)}
                              leftIcon={<XCircle className="h-3 w-3" aria-hidden="true" />}
                            >
                              Cancel
                            </Button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
