import type {
  ModelTaskKind,
  QuantizationMode,
  ResidencyMode,
  ScannedModelEntry,
} from "@prism-infer/sdk";
import { ArrowDownToLine, FolderOpen, Play, Search } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { formatBytes } from "@/entities/device";
import { formatModelTaskKind } from "@/entities/model";
import { pickDirectory, pickFile, useStudio } from "@/shared/platform";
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
  Input,
  Label,
  Select,
} from "@/shared/ui";
import {
  type DeployFormState,
  extractSdkError,
  KV_DTYPE_OPTIONS,
  type KvCacheDtype,
  QUANT_OPTIONS,
  RESIDENCY_OPTIONS,
  TASK_OPTIONS,
  validateMaxContextInput,
} from "./types.ts";

export interface ScanDeployPanelProps {
  form: DeployFormState;
  onFormChange: (next: DeployFormState) => void;
  activeModelIds: readonly string[];
  isDeploying: boolean;
  deployError: string | null;
  onDeploySubmit: () => void;
}

/** Local directory artifact scanner and incremental model deployment form. */
export function ScanDeployPanel({
  form,
  onFormChange,
  activeModelIds,
  isDeploying,
  deployError,
  onDeploySubmit,
}: ScanDeployPanelProps) {
  const { sdkClient, capabilities } = useStudio();
  const baseId = useId();
  const [scanDir, setScanDir] = useState("");
  const [isScanning, setIsScanning] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [scannedEntries, setScannedEntries] = useState<ScannedModelEntry[] | null>(null);
  const [scannedRoot, setScannedRoot] = useState<string | null>(null);
  const [maxContextInput, setMaxContextInput] = useState<string>(String(form.maxContextLen));
  const [maxContextError, setMaxContextError] = useState<string | null>(null);
  const prevContextLenRef = useRef(form.maxContextLen);

  useEffect(() => {
    if (prevContextLenRef.current !== form.maxContextLen) {
      prevContextLenRef.current = form.maxContextLen;
      setMaxContextInput(String(form.maxContextLen));
      setMaxContextError(null);
    }
  }, [form.maxContextLen]);

  const handleMaxContextChange = (raw: string) => {
    setMaxContextInput(raw);
    setMaxContextError(null);
    const parsed = validateMaxContextInput(raw);
    if (parsed.ok) {
      prevContextLenRef.current = parsed.value;
      onFormChange({ ...form, maxContextLen: parsed.value });
    }
  };

  const handleMaxContextBlur = () => {
    const parsed = validateMaxContextInput(maxContextInput);
    if (!parsed.ok) {
      setMaxContextError(parsed.error);
      return;
    }
    setMaxContextError(null);
    setMaxContextInput(String(parsed.value));
    if (parsed.value !== form.maxContextLen) {
      prevContextLenRef.current = parsed.value;
      onFormChange({ ...form, maxContextLen: parsed.value });
    }
  };

  const handleDeployClick = () => {
    const parsed = validateMaxContextInput(maxContextInput);
    if (!parsed.ok) {
      setMaxContextError(parsed.error);
      return;
    }
    setMaxContextError(null);
    if (parsed.value !== form.maxContextLen) {
      prevContextLenRef.current = parsed.value;
      onFormChange({ ...form, maxContextLen: parsed.value });
    }
    onDeploySubmit();
  };

  const handlePickScanDir = async () => {
    try {
      const picked = await pickDirectory("Select Model Directory to Scan");
      if (picked) {
        setScanDir(picked);
      }
    } catch (err) {
      setScanError(err instanceof Error ? err.message : String(err));
    }
  };

  const handlePickModelPath = async () => {
    try {
      const picked = await pickFile({
        title: "Select Model File (.gguf / .prism)",
        extensions: ["gguf", "prism", "safetensors"],
      });
      if (picked) {
        onFormChange({ ...form, path: picked });
      }
    } catch (err) {
      setScanError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleScan = async () => {
    const trimmed = scanDir.trim();
    if (!trimmed) {
      setScanError("Enter or pick a directory path before scanning.");
      return;
    }
    setIsScanning(true);
    setScanError(null);
    try {
      const { data, error, response } = await sdkClient.POST("/admin/v1/studio/scan-models", {
        body: { dir: trimmed, max_depth: 3 },
      });
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        setScanError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      setScannedEntries(data.entries);
      setScannedRoot(data.root_dir);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsScanning(false);
    }
  };

  const applyScannedEntry = (entry: ScannedModelEntry) => {
    const inferredQuant: QuantizationMode = entry.format === "gguf" ? "gguf_native" : "auto";
    onFormChange({
      ...form,
      modelId: entry.suggested_id,
      path: entry.path,
      task: entry.suggested_task,
      quantization: inferredQuant,
    });
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Local Model Scanner</CardTitle>
          <CardDescription>
            Scan a local directory for GGUF, Safetensors, or packed .prism artifacts.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
            <div className="flex-1 space-y-1.5">
              <Label htmlFor={`${baseId}-scan-dir`}>Directory Path</Label>
              <Input
                id={`${baseId}-scan-dir`}
                value={scanDir}
                onChange={(e) => setScanDir(e.target.value)}
                placeholder="/models"
                className="font-mono text-xs"
              />
            </div>
            <div className="flex items-center gap-2">
              {capabilities.supportsFilePicker ? (
                <Button
                  variant="secondary"
                  size="md"
                  onClick={() => void handlePickScanDir()}
                  leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
                >
                  Browse
                </Button>
              ) : null}
              <Button
                variant="primary"
                size="md"
                loading={isScanning}
                onClick={() => void handleScan()}
                leftIcon={<Search className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Scan
              </Button>
            </div>
          </div>

          {scanError ? (
            <ErrorRetryBanner
              title="Scan Failed"
              message={scanError}
              onRetry={() => void handleScan()}
              retrying={isScanning}
            />
          ) : null}

          {scannedEntries === null ? (
            <EmptyState
              title="No Scan Results Yet"
              description="Provide a model directory path and run Scan to discover deployable weights."
            />
          ) : scannedEntries.length === 0 ? (
            <EmptyState
              title="No Model Artifacts Found"
              description={`Scanned "${scannedRoot ?? scanDir}" (depth <= 3) without matching .gguf, Safetensors, or .prism files.`}
            />
          ) : (
            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              <div className="flex items-center justify-between font-mono text-[11px] text-[var(--fg-muted)]">
                <span className="truncate">Root: {scannedRoot}</span>
                <span className="tabular-nums shrink-0">{scannedEntries.length} found</span>
              </div>
              {scannedEntries.map((entry) => (
                <div
                  key={entry.path}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-mono text-xs font-semibold text-[var(--fg-primary)] truncate">
                        {entry.suggested_id}
                      </span>
                      <Badge variant="solid">{entry.format}</Badge>
                      <Badge variant="outline">{formatModelTaskKind(entry.suggested_task)}</Badge>
                      <Badge variant="muted">{formatBytes(entry.size_bytes)}</Badge>
                    </div>
                    <p className="font-mono text-[11px] text-[var(--fg-muted)] truncate">
                      {entry.path}
                    </p>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => applyScannedEntry(entry)}
                    leftIcon={<ArrowDownToLine className="h-3 w-3" aria-hidden="true" />}
                  >
                    Use Spec
                  </Button>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Incremental Model Deploy</CardTitle>
          <CardDescription>
            Loads or hot-updates the target ModelSpec without unloading existing pool models.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {deployError ? <ErrorRetryBanner title="Deploy Failed" message={deployError} /> : null}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-model-id`}>Model ID</Label>
              <Input
                id={`${baseId}-model-id`}
                value={form.modelId}
                onChange={(e) => onFormChange({ ...form, modelId: e.target.value })}
                placeholder="qwen3-8b"
                className="font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-task`}>Task Kind</Label>
              <Select
                id={`${baseId}-task`}
                value={form.task}
                onChange={(e) => onFormChange({ ...form, task: e.target.value as ModelTaskKind })}
                className="text-xs"
              >
                {TASK_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </Select>
            </div>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
            <div className="flex-1 space-y-1.5">
              <Label htmlFor={`${baseId}-model-path`}>Artifact Path / Directory</Label>
              <Input
                id={`${baseId}-model-path`}
                value={form.path}
                onChange={(e) => onFormChange({ ...form, path: e.target.value })}
                placeholder="/models/qwen3-8b.gguf"
                className="font-mono text-xs"
              />
            </div>
            {capabilities.supportsFilePicker ? (
              <Button
                variant="secondary"
                size="md"
                onClick={() => void handlePickModelPath()}
                leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                File
              </Button>
            ) : null}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-quant`}>Quantization</Label>
              <Select
                id={`${baseId}-quant`}
                value={form.quantization}
                onChange={(e) =>
                  onFormChange({ ...form, quantization: e.target.value as QuantizationMode })
                }
                className="text-xs"
              >
                {QUANT_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-residency`}>Residency</Label>
              <Select
                id={`${baseId}-residency`}
                value={form.residency}
                onChange={(e) =>
                  onFormChange({ ...form, residency: e.target.value as ResidencyMode })
                }
                className="text-xs"
              >
                {RESIDENCY_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-kv`}>KV Cache</Label>
              <Select
                id={`${baseId}-kv`}
                value={form.kvCacheDtype}
                onChange={(e) =>
                  onFormChange({ ...form, kvCacheDtype: e.target.value as KvCacheDtype })
                }
                className="text-xs"
              >
                {KV_DTYPE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={`${baseId}-ctx`}>Max Context</Label>
              <Input
                id={`${baseId}-ctx`}
                type="text"
                inputMode="numeric"
                value={maxContextInput}
                placeholder="0 (auto-fit)"
                aria-invalid={maxContextError ? true : undefined}
                onChange={(e) => handleMaxContextChange(e.target.value)}
                onBlur={handleMaxContextBlur}
                className="font-mono text-xs tabular-nums"
              />
              <p className="text-[11px] text-[var(--fg-muted)]">0 = Auto-fit by device memory</p>
            </div>
          </div>

          {maxContextError ? (
            <ErrorRetryBanner title="Invalid Max Context" message={maxContextError} />
          ) : null}

          <div className="flex items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-3">
            <span className="font-mono text-[11px] text-[var(--fg-muted)] tabular-nums">
              Active pool models: {activeModelIds.length}
            </span>
            <Button
              variant="primary"
              size="md"
              loading={isDeploying}
              disabled={!form.modelId.trim() || !form.path.trim()}
              onClick={handleDeployClick}
              leftIcon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Load Model
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
