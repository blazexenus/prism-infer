import type { FileObject } from "@prism-infer/sdk";
import { Download, Eye, FileText, FolderUp, RefreshCw, Trash2 } from "lucide-react";
import { type ChangeEvent, useRef, useState } from "react";
import { formatBytes } from "@/entities/device";
import { parseSdkError } from "@/shared/api";
import { useStudio } from "@/shared/platform";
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
  SkeletonBlock,
} from "@/shared/ui";
import { formatUnixSeconds, validateJsonlLines } from "./types.ts";

export interface FilesManagerPanelProps {
  files: readonly FileObject[];
  isLoading: boolean;
  isFetching: boolean;
  error: (Error & { status?: number; code?: string }) | null;
  downloadingFileId: string | null;
  onRefetch: () => void;
  onSelectForBatch: (fileId: string) => void;
  onPreviewFile: (fileId: string, filename: string) => void;
  onDownloadFile: (fileId: string, filename: string) => void;
}

/** Uploaded & batch output files table (`GET /v1/files`, `POST /v1/files`, `DELETE /v1/files/{id}`). */
export function FilesManagerPanel({
  files,
  isLoading,
  isFetching,
  error,
  downloadingFileId,
  onRefetch,
  onSelectForBatch,
  onPreviewFile,
  onDownloadFile,
}: FilesManagerPanelProps) {
  const { sdkClient } = useStudio();
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [deletingFileId, setDeletingFileId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<{
    status: number;
    code?: string;
    message: string;
  } | null>(null);

  const handleUploadLocalFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    setActionError(null);
    setUploading(true);
    try {
      const content = await file.text();
      const validation = validateJsonlLines(content);
      if (!validation.ok) {
        setActionError({
          status: 400,
          code: "INVALID_JSONL",
          message: validation.error,
        });
        return;
      }
      const {
        data,
        error: apiErr,
        response,
      } = await sdkClient.POST("/v1/files", {
        body: {
          filename: file.name,
          purpose: "batch",
          content,
        },
      });
      if (apiErr || !data) {
        setActionError(parseSdkError(apiErr, response));
        return;
      }
      onRefetch();
    } catch (err) {
      setActionError({
        status: 500,
        code: "UPLOAD_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  };

  const handleDeleteFile = async (fileId: string) => {
    setActionError(null);
    setDeletingFileId(fileId);
    try {
      const {
        data,
        error: apiErr,
        response,
      } = await sdkClient.DELETE("/v1/files/{id}", {
        params: { path: { id: fileId } },
      });
      if (apiErr || !data) {
        setActionError(parseSdkError(apiErr, response));
        return;
      }
      onRefetch();
    } catch (err) {
      setActionError({
        status: 500,
        code: "DELETE_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setDeletingFileId(null);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle className="flex items-center gap-2">
            <FileText className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>Files Storage (/v1/files)</span>
          </CardTitle>
          <CardDescription>
            Inspect, download, reuse, or delete uploaded JSONL inputs and generated batch outputs.
          </CardDescription>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={uploadInputRef}
            type="file"
            accept=".jsonl,.ndjson,.txt,application/json"
            onChange={(e) => void handleUploadLocalFile(e)}
            className="hidden"
            aria-label="Upload JSONL file"
          />
          <Button
            variant="secondary"
            size="sm"
            loading={uploading}
            onClick={() => uploadInputRef.current?.click()}
            leftIcon={<FolderUp className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            Upload JSONL
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={onRefetch}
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
        </div>
      </CardHeader>

      <CardContent className="space-y-3">
        {actionError ? (
          actionError.status === 401 || actionError.status === 403 ? (
            <ForbiddenNotice title="File Operation Blocked" reason={actionError.message} />
          ) : (
            <ErrorRetryBanner
              title="File Operation Failed"
              errorCode={actionError.code}
              message={actionError.message}
              onRetry={onRefetch}
            />
          )
        ) : null}

        {isLoading ? (
          <SkeletonBlock lines={4} />
        ) : error ? (
          error.status === 401 || error.status === 403 ? (
            <ForbiddenNotice title="Files Access Restricted" reason={error.message} />
          ) : (
            <ErrorRetryBanner
              title="Unable to List Files"
              errorCode={error.code}
              message={error.message}
              onRetry={onRefetch}
              retrying={isFetching}
            />
          )
        ) : files.length === 0 ? (
          <EmptyState
            icon={<FileText className="h-6 w-6 stroke-[1.5]" />}
            title="No Batch Files Found"
            description="Upload a JSONL input file above or create a batch job to inspect files here."
            actionLabel="Upload JSONL File"
            onAction={() => uploadInputRef.current?.click()}
          />
        ) : (
          <div className="overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-default)] bg-[var(--surface-subtle)] font-mono text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
                  <th className="px-3 py-2 font-medium">File ID</th>
                  <th className="px-3 py-2 font-medium">Filename</th>
                  <th className="px-3 py-2 font-medium">Purpose</th>
                  <th className="px-3 py-2 font-medium">Size</th>
                  <th className="px-3 py-2 font-medium">Created</th>
                  <th className="px-3 py-2 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {files.map((file) => (
                  <tr key={file.id} className="hover:bg-[var(--surface-subtle)]">
                    <td className="px-3 py-2 font-mono text-[11px] text-[var(--fg-primary)] whitespace-nowrap">
                      {file.id}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs text-[var(--fg-primary)] max-w-[200px] truncate">
                      {file.filename}
                    </td>
                    <td className="px-3 py-2">
                      <Badge variant="outline">{file.purpose}</Badge>
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums text-[var(--fg-secondary)] whitespace-nowrap">
                      {formatBytes(file.bytes)}
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums text-[var(--fg-muted)] whitespace-nowrap">
                      {formatUnixSeconds(file.created_at)}
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex items-center justify-end gap-1.5">
                        {file.purpose === "batch" ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => onSelectForBatch(file.id)}
                            className="h-7 px-2 text-[11px]"
                          >
                            Use Input
                          </Button>
                        ) : null}
                        <Button
                          variant="secondary"
                          size="sm"
                          loading={downloadingFileId === file.id}
                          onClick={() => onPreviewFile(file.id, file.filename)}
                          aria-label={`Inspect ${file.filename}`}
                          className="h-7 px-2"
                          leftIcon={<Eye className="h-3 w-3" aria-hidden="true" />}
                        >
                          View
                        </Button>
                        <Button
                          variant="secondary"
                          size="sm"
                          loading={downloadingFileId === file.id}
                          onClick={() => onDownloadFile(file.id, file.filename)}
                          aria-label={`Download ${file.filename}`}
                          className="h-7 px-2"
                          leftIcon={<Download className="h-3 w-3" aria-hidden="true" />}
                        >
                          JSONL
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          loading={deletingFileId === file.id}
                          onClick={() => void handleDeleteFile(file.id)}
                          aria-label={`Delete ${file.filename}`}
                          className="h-7 px-2"
                          leftIcon={<Trash2 className="h-3 w-3" aria-hidden="true" />}
                        >
                          Delete
                        </Button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
