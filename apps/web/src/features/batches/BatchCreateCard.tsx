import type { BatchObject, FileObject } from "@prism-infer/sdk";
import { FilePlus2, Play, Sparkles, Upload } from "lucide-react";
import { type ChangeEvent, useEffect, useId, useRef, useState } from "react";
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
  ErrorRetryBanner,
  ForbiddenNotice,
  Input,
  Label,
  PendingSpinner,
  Select,
  Textarea,
} from "@/shared/ui";
import {
  BATCH_ENDPOINT_OPTIONS,
  type BatchEndpointOption,
  buildSampleBatchJsonl,
  validateJsonlLines,
} from "./types.ts";

export interface BatchCreateCardProps {
  files: readonly FileObject[];
  preferredFileId?: string;
  onBatchCreated: (batch: BatchObject) => void;
  onFilesUpdated: () => void;
}

/** Upload JSONL to `/v1/files` or pick an existing file and submit `POST /v1/batches`. */
export function BatchCreateCard({
  files,
  preferredFileId,
  onBatchCreated,
  onFilesUpdated,
}: BatchCreateCardProps) {
  const { sdkClient } = useStudio();
  const baseId = useId();
  const filePickerRef = useRef<HTMLInputElement | null>(null);

  const [sourceMode, setSourceMode] = useState<"upload" | "existing">("upload");
  const [endpoint, setEndpoint] = useState<BatchEndpointOption>("/v1/chat/completions");
  const [completionWindow, setCompletionWindow] = useState("24h");
  const [filename, setFilename] = useState("batch_input.jsonl");
  const [jsonlContent, setJsonlContent] = useState(() =>
    buildSampleBatchJsonl("/v1/chat/completions"),
  );
  const [selectedFileId, setSelectedFileId] = useState("");
  const [sampleModelId, setSampleModelId] = useState("qwen3");

  const [submitting, setSubmitting] = useState(false);
  const [pendingStep, setPendingStep] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<{
    status: number;
    code?: string;
    message: string;
  } | null>(null);

  const batchInputFiles = files.filter(
    (f) => f.purpose === "batch" || !f.id.startsWith("file_out_"),
  );

  useEffect(() => {
    if (preferredFileId && batchInputFiles.some((f) => f.id === preferredFileId)) {
      setSelectedFileId(preferredFileId);
      setSourceMode("existing");
    }
  }, [batchInputFiles, preferredFileId]);

  useEffect(() => {
    if (batchInputFiles.length === 0) {
      if (selectedFileId !== "") {
        setSelectedFileId("");
      }
      return;
    }
    if (!batchInputFiles.some((f) => f.id === selectedFileId)) {
      setSelectedFileId(batchInputFiles[0]?.id ?? "");
    }
  }, [batchInputFiles, selectedFileId]);

  const handleLoadLocalFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    setErrorState(null);
    try {
      const text = await file.text();
      setFilename(file.name);
      setJsonlContent(text);
      setSourceMode("upload");
    } catch (err) {
      setErrorState({
        status: 400,
        code: "FILE_READ_FAILED",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      event.target.value = "";
    }
  };

  const handleCreateBatch = async () => {
    setErrorState(null);
    setSubmitting(true);
    try {
      let inputFileId = selectedFileId;

      if (sourceMode === "upload") {
        const validation = validateJsonlLines(jsonlContent);
        if (!validation.ok) {
          setErrorState({
            status: 400,
            code: "INVALID_JSONL",
            message: validation.error,
          });
          return;
        }
        setPendingStep(
          `Uploading ${filename.trim() || "batch_input.jsonl"} (${validation.lineCount} lines)...`,
        );
        const uploadRes = await sdkClient.POST("/v1/files", {
          body: {
            filename: filename.trim() || "batch_input.jsonl",
            purpose: "batch",
            content: jsonlContent,
          },
        });
        if (uploadRes.error || !uploadRes.data) {
          setErrorState(parseSdkError(uploadRes.error, uploadRes.response));
          return;
        }
        inputFileId = uploadRes.data.id;
        onFilesUpdated();
      } else if (!inputFileId) {
        setErrorState({
          status: 400,
          code: "MISSING_INPUT_FILE",
          message: "Select an existing uploaded JSONL file before creating a batch.",
        });
        return;
      }

      setPendingStep(`Scheduling batch on ${endpoint}...`);
      const batchRes = await sdkClient.POST("/v1/batches", {
        body: {
          endpoint,
          input_file_id: inputFileId,
          completion_window: completionWindow.trim() || "24h",
        },
      });
      if (batchRes.error || !batchRes.data) {
        setErrorState(parseSdkError(batchRes.error, batchRes.response));
        return;
      }
      onBatchCreated(batchRes.data);
    } catch (err) {
      setErrorState({
        status: 500,
        code: "NETWORK_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSubmitting(false);
      setPendingStep(null);
    }
  };

  const jsonlCheck = sourceMode === "upload" ? validateJsonlLines(jsonlContent) : null;

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle className="flex items-center gap-2">
            <FilePlus2 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>Create Batch Job</span>
          </CardTitle>
          <CardDescription>
            Upload JSONL request lines via POST /v1/files and queue offline execution via POST
            /v1/batches.
          </CardDescription>
        </div>

        <div className="flex items-center gap-1" role="tablist" aria-label="Input File Source">
          <Button
            role="tab"
            aria-selected={sourceMode === "upload"}
            variant={sourceMode === "upload" ? "primary" : "secondary"}
            size="sm"
            disabled={submitting}
            onClick={() => setSourceMode("upload")}
          >
            Upload JSONL
          </Button>
          <Button
            role="tab"
            aria-selected={sourceMode === "existing"}
            variant={sourceMode === "existing" ? "primary" : "secondary"}
            size="sm"
            disabled={submitting || batchInputFiles.length === 0}
            onClick={() => setSourceMode("existing")}
          >
            {`Use Uploaded (${batchInputFiles.length})`}
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {errorState ? (
          errorState.status === 401 || errorState.status === 403 ? (
            <ForbiddenNotice title="Batch Write Blocked" reason={errorState.message} />
          ) : (
            <ErrorRetryBanner
              title="Batch Submission Failed"
              errorCode={errorState.code}
              message={errorState.message}
              onRetry={() => void handleCreateBatch()}
              retrying={submitting}
            />
          )
        ) : null}

        {submitting && pendingStep ? <PendingSpinner label={pendingStep} /> : null}

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-endpoint`}>Target Endpoint</Label>
            <Select
              id={`${baseId}-endpoint`}
              value={endpoint}
              disabled={submitting}
              onChange={(e) => setEndpoint(e.target.value as BatchEndpointOption)}
              className="font-mono text-xs"
            >
              {BATCH_ENDPOINT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </Select>
          </div>

          <div className="space-y-1">
            <Label htmlFor={`${baseId}-window`}>Completion Window</Label>
            <Input
              id={`${baseId}-window`}
              value={completionWindow}
              disabled={submitting}
              onChange={(e) => setCompletionWindow(e.target.value)}
              placeholder="24h"
              className="font-mono text-xs"
            />
          </div>

          {sourceMode === "upload" ? (
            <div className="space-y-1">
              <Label htmlFor={`${baseId}-filename`}>Input Filename</Label>
              <Input
                id={`${baseId}-filename`}
                value={filename}
                disabled={submitting}
                onChange={(e) => setFilename(e.target.value)}
                placeholder="batch_input.jsonl"
                className="font-mono text-xs"
              />
            </div>
          ) : (
            <div className="space-y-1">
              <Label htmlFor={`${baseId}-existing-file`}>Existing Input File</Label>
              <Select
                id={`${baseId}-existing-file`}
                value={selectedFileId}
                disabled={submitting || batchInputFiles.length === 0}
                onChange={(e) => setSelectedFileId(e.target.value)}
                className="font-mono text-xs"
              >
                {batchInputFiles.map((file) => (
                  <option key={file.id} value={file.id}>
                    {`${file.filename} (${formatBytes(file.bytes)})`}
                  </option>
                ))}
              </Select>
            </div>
          )}
        </div>

        {sourceMode === "upload" ? (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Label htmlFor={`${baseId}-jsonl`}>JSONL Lines</Label>
                {jsonlCheck?.ok ? (
                  <Badge variant="solid">{`${jsonlCheck.lineCount} valid line(s)`}</Badge>
                ) : jsonlCheck ? (
                  <Badge variant="double">Invalid JSONL</Badge>
                ) : null}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <Label htmlFor={`${baseId}-sample-model`} className="sr-only">
                  Sample Model ID
                </Label>
                <Input
                  id={`${baseId}-sample-model`}
                  value={sampleModelId}
                  onChange={(e) => setSampleModelId(e.target.value)}
                  placeholder="Model ID for sample"
                  className="h-7 w-32 font-mono text-xs"
                />
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={submitting}
                  onClick={() => setJsonlContent(buildSampleBatchJsonl(endpoint, sampleModelId))}
                  leftIcon={<Sparkles className="h-3 w-3" aria-hidden="true" />}
                >
                  Load Sample
                </Button>
                <input
                  ref={filePickerRef}
                  type="file"
                  accept=".jsonl,.ndjson,.txt,application/json"
                  onChange={(e) => void handleLoadLocalFile(e)}
                  className="hidden"
                  aria-label="Choose local JSONL file"
                />
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={submitting}
                  onClick={() => filePickerRef.current?.click()}
                  leftIcon={<Upload className="h-3 w-3" aria-hidden="true" />}
                >
                  Choose File
                </Button>
              </div>
            </div>

            <Textarea
              id={`${baseId}-jsonl`}
              rows={6}
              disabled={submitting}
              value={jsonlContent}
              onChange={(e) => setJsonlContent(e.target.value)}
              className="font-mono text-xs"
              placeholder='{"custom_id":"req-1","method":"POST","url":"/v1/chat/completions","body":{"model":"qwen3","messages":[{"role":"user","content":"Hello"}]}}'
            />
            {jsonlCheck && !jsonlCheck.ok ? (
              <p className="font-mono text-xs text-[var(--fg-secondary)]">{jsonlCheck.error}</p>
            ) : null}
          </div>
        ) : null}

        <div className="flex justify-end">
          <Button
            variant="primary"
            size="md"
            loading={submitting}
            disabled={
              submitting ||
              (sourceMode === "upload" ? Boolean(jsonlCheck && !jsonlCheck.ok) : !selectedFileId)
            }
            onClick={() => void handleCreateBatch()}
            leftIcon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            {sourceMode === "upload" ? "Upload & Create Batch" : "Create Batch"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
