import type { BatchObject } from "@prism-infer/sdk";
import { useQuery } from "@tanstack/react-query";
import { Download, RefreshCw, X } from "lucide-react";
import { useState } from "react";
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
  ForbiddenNotice,
  PendingSpinner,
} from "@/shared/ui";
import { BatchCreateCard } from "./BatchCreateCard.tsx";
import { BatchDetailCard } from "./BatchDetailCard.tsx";
import { BatchListTable } from "./BatchListTable.tsx";
import { FilesManagerPanel } from "./FilesManagerPanel.tsx";
import { isActiveBatchStatus } from "./types.ts";

/** Pure monochrome `/v1/batches` & `/v1/files` management workbench covering all 6 UI states. */
export function BatchesPanel() {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null);
  const [preferredFileId, setPreferredFileId] = useState<string | undefined>(undefined);
  const [cancellingBatchId, setCancellingBatchId] = useState<string | null>(null);
  const [downloadingFileId, setDownloadingFileId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<{
    status: number;
    code?: string;
    message: string;
  } | null>(null);
  const [filePreview, setFilePreview] = useState<{
    fileId: string;
    filename: string;
    content: string;
  } | null>(null);

  const batchesQuery = useQuery({
    queryKey: ["v1-batches", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/batches");
      if (error || !data) {
        const parsed = parseSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data.data;
    },
    refetchInterval: (query) => {
      const rows = query.state.data;
      const hasActive = rows?.some((b) => isActiveBatchStatus(b.status));
      return hasActive ? 2_500 : 12_000;
    },
  });

  const filesQuery = useQuery({
    queryKey: ["v1-files", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/files");
      if (error || !data) {
        const parsed = parseSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data.data;
    },
    refetchInterval: 15_000,
  });

  const fetchFileContentText = async (fileId: string): Promise<string | null> => {
    setActionError(null);
    setDownloadingFileId(fileId);
    try {
      const { data, error, response } = await sdkClient.GET("/v1/files/{id}/content", {
        params: { path: { id: fileId } },
        parseAs: "text",
      });
      if (error || data === undefined) {
        setActionError(parseSdkError(error, response));
        return null;
      }
      return data;
    } catch (err) {
      setActionError({
        status: 500,
        code: "FILE_CONTENT_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
      return null;
    } finally {
      setDownloadingFileId(null);
    }
  };

  const handlePreviewFile = async (fileId: string, filename: string) => {
    const text = await fetchFileContentText(fileId);
    if (text !== null) {
      setFilePreview({ fileId, filename, content: text });
    }
  };

  const handleDownloadFile = async (fileId: string, filename: string) => {
    const text = await fetchFileContentText(fileId);
    if (text !== null) {
      triggerTextFileDownload(filename, text, "application/x-ndjson;charset=utf-8");
    }
  };

  const handleCancelBatch = async (batchId: string) => {
    setActionError(null);
    setCancellingBatchId(batchId);
    try {
      const { data, error, response } = await sdkClient.POST("/v1/batches/{id}/cancel", {
        params: { path: { id: batchId } },
      });
      if (error || !data) {
        setActionError(parseSdkError(error, response));
        return;
      }
      await batchesQuery.refetch();
    } catch (err) {
      setActionError({
        status: 500,
        code: "CANCEL_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setCancellingBatchId(null);
    }
  };

  const batchesErr = batchesQuery.error as (Error & { status?: number; code?: string }) | null;
  const filesErr = filesQuery.error as (Error & { status?: number; code?: string }) | null;
  const batches: readonly BatchObject[] = batchesQuery.data ?? [];
  const files = filesQuery.data ?? [];
  const activeBatches = batches.filter((b) => isActiveBatchStatus(b.status));
  const isBatchDirMissing = batchesErr?.status === 501;

  return (
    <section aria-label="Batch Jobs" className="space-y-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--fg-primary)]">
            Batch Jobs (/v1/batches)
          </h1>
          <p className="text-xs text-[var(--fg-muted)]">
            Schedule local JSONL offline inference queues, track line progress, cancel running jobs,
            and inspect/download output files.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="outline">{`${batches.length} Batch(es)`}</Badge>
          <Badge variant="muted">{`${files.length} File(s)`}</Badge>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              void batchesQuery.refetch();
              void filesQuery.refetch();
            }}
            disabled={batchesQuery.isFetching || filesQuery.isFetching}
            leftIcon={
              <RefreshCw
                className={
                  batchesQuery.isFetching || filesQuery.isFetching
                    ? "h-3.5 w-3.5 animate-spin"
                    : "h-3.5 w-3.5"
                }
                aria-hidden="true"
              />
            }
          >
            Refresh All
          </Button>
        </div>
      </header>

      {actionError ? (
        actionError.status === 401 || actionError.status === 403 ? (
          <ForbiddenNotice title="Batch Action Restricted" reason={actionError.message} />
        ) : (
          <ErrorRetryBanner
            title="Batch Operation Failed"
            errorCode={actionError.code}
            message={actionError.message}
            onRetry={() => {
              setActionError(null);
              void batchesQuery.refetch();
            }}
          />
        )
      ) : null}

      {activeBatches.length > 0 ? (
        <PendingSpinner
          label={`${activeBatches.length} active batch job(s) running`}
          detail={activeBatches
            .map((b) => `${b.id} (${b.request_counts.completed}/${b.request_counts.total})`)
            .join(" · ")}
        />
      ) : null}

      {isBatchDirMissing ? (
        <ErrorRetryBanner
          title="Batch Directory Not Configured (HTTP 501)"
          errorCode={batchesErr.code}
          message={`${batchesErr.message} — Configure [enterprise].batch_dir in engine.toml or pass --batch-dir when starting prism serve.`}
          onRetry={() => {
            void batchesQuery.refetch();
            void filesQuery.refetch();
          }}
          retrying={batchesQuery.isFetching}
        />
      ) : batchesErr && (batchesErr.status === 401 || batchesErr.status === 403) ? (
        <ForbiddenNotice title="Batch Access Restricted" reason={batchesErr.message} />
      ) : (
        <>
          <BatchCreateCard
            files={files}
            preferredFileId={preferredFileId}
            onBatchCreated={(created) => {
              setSelectedBatchId(created.id);
              void batchesQuery.refetch();
              void filesQuery.refetch();
            }}
            onFilesUpdated={() => void filesQuery.refetch()}
          />

          <BatchListTable
            batches={batches}
            selectedBatchId={selectedBatchId}
            cancellingBatchId={cancellingBatchId}
            downloadingFileId={downloadingFileId}
            isPending={batchesQuery.isPending}
            isFetching={batchesQuery.isFetching}
            error={batchesErr}
            onRefresh={() => void batchesQuery.refetch()}
            onToggleSelect={(batchId) =>
              setSelectedBatchId((prev) => (prev === batchId ? null : batchId))
            }
            onDownloadFile={(fileId, filename) => void handleDownloadFile(fileId, filename)}
            onCancelBatch={(batchId) => void handleCancelBatch(batchId)}
          />

          {selectedBatchId ? (
            <BatchDetailCard
              batchId={selectedBatchId}
              cancellingBatchId={cancellingBatchId}
              downloadingFileId={downloadingFileId}
              onCancelBatch={(id) => void handleCancelBatch(id)}
              onPreviewFile={(fileId, filename) => void handlePreviewFile(fileId, filename)}
              onDownloadFile={(fileId, filename) => void handleDownloadFile(fileId, filename)}
              onClose={() => setSelectedBatchId(null)}
            />
          ) : null}

          {filePreview ? (
            <Card selected>
              <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <CardTitle className="font-mono text-sm truncate">
                    {`JSONL Inspector · ${filePreview.filename}`}
                  </CardTitle>
                  <CardDescription className="font-mono text-[11px]">
                    {filePreview.fileId}
                  </CardDescription>
                </div>
                <div className="flex items-center gap-1.5">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() =>
                      triggerTextFileDownload(
                        filePreview.filename,
                        filePreview.content,
                        "application/x-ndjson;charset=utf-8",
                      )
                    }
                    leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Download
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    aria-label="Close JSONL preview"
                    onClick={() => setFilePreview(null)}
                    leftIcon={<X className="h-3.5 w-3.5" aria-hidden="true" />}
                  >
                    Close
                  </Button>
                </div>
              </CardHeader>
              <CardContent>
                <pre className="max-h-80 overflow-auto rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 font-mono text-xs leading-relaxed text-[var(--fg-primary)] whitespace-pre-wrap break-words">
                  {filePreview.content || "(empty file)"}
                </pre>
              </CardContent>
            </Card>
          ) : null}

          <FilesManagerPanel
            files={files}
            isLoading={filesQuery.isPending}
            isFetching={filesQuery.isFetching}
            error={filesErr}
            downloadingFileId={downloadingFileId}
            onRefetch={() => void filesQuery.refetch()}
            onSelectForBatch={(fileId) => setPreferredFileId(fileId)}
            onPreviewFile={(fileId, filename) => void handlePreviewFile(fileId, filename)}
            onDownloadFile={(fileId, filename) => void handleDownloadFile(fileId, filename)}
          />
        </>
      )}
    </section>
  );
}
