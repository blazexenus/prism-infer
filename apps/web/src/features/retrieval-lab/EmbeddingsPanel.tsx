import type { EmbeddingResponse } from "@prism-infer/sdk";
import { Play, Plus, Trash2 } from "lucide-react";
import { useId, useMemo, useRef, useState } from "react";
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
  Input,
  Label,
  PendingSpinner,
} from "@/shared/ui";
import { computeSimilarityMatrix, parseRetrievalSdkError } from "./math.ts";

export interface EmbeddingsPanelProps {
  modelId: string;
}

interface TextRow {
  readonly id: string;
  readonly text: string;
}

const DEFAULT_EMBEDDING_INPUTS: TextRow[] = [
  {
    id: "emb-default-1",
    text: "PagedAttention eliminates external memory fragmentation for KV caches.",
  },
  {
    id: "emb-default-2",
    text: "Radix prefix caching reuses shared system prompt KV blocks across requests.",
  },
  {
    id: "emb-default-3",
    text: "The weather forecast predicts light rain tomorrow afternoon.",
  },
];

/** Multi-text embedding request runner with pairwise cosine similarity matrix. */
function decodeEmbeddingVector(embedding: string | readonly number[]): number[] {
  if (typeof embedding !== "string") {
    return embedding.map((v) => Number(v));
  }
  const binary = atob(embedding);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const view = new DataView(bytes.buffer);
  const count = Math.floor(bytes.byteLength / 4);
  const out: number[] = new Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

export function EmbeddingsPanel({ modelId }: EmbeddingsPanelProps) {
  const { sdkClient } = useStudio();
  const baseId = useId();
  const nextSeqRef = useRef(4);
  const [rows, setRows] = useState<TextRow[]>(DEFAULT_EMBEDDING_INPUTS);
  const [dimensions, setDimensions] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorState, setErrorState] = useState<{
    status: number;
    code?: string;
    message: string;
  } | null>(null);
  const [result, setResult] = useState<{
    response: EmbeddingResponse;
    snapshotRows: TextRow[];
  } | null>(null);

  const handleAddRow = () => {
    const id = `emb-row-${nextSeqRef.current}`;
    nextSeqRef.current += 1;
    setRows((prev) => [...prev, { id, text: "" }]);
  };

  const handleRun = async () => {
    const activeRows = rows
      .map((r) => ({ id: r.id, text: r.text.trim() }))
      .filter((r) => Boolean(r.text));
    if (!modelId || activeRows.length === 0) {
      setErrorState({
        status: 400,
        code: "INVALID_INPUT",
        message: "Select an embedding model and provide at least one non-empty text.",
      });
      return;
    }
    const parsedDims = dimensions.trim() ? Number(dimensions.trim()) : null;
    if (parsedDims !== null && (!Number.isInteger(parsedDims) || parsedDims <= 0)) {
      setErrorState({
        status: 400,
        code: "INVALID_DIMENSIONS",
        message: "Dimensions must be a positive integer.",
      });
      return;
    }

    setLoading(true);
    setErrorState(null);
    try {
      const { data, error, response } = await sdkClient.POST("/v1/embeddings", {
        body: {
          model: modelId,
          input: activeRows.map((r) => r.text),
          dimensions: parsedDims,
        },
      });
      if (error || !data) {
        setErrorState(parseRetrievalSdkError(error, response));
        return;
      }
      setResult({ response: data, snapshotRows: activeRows });
    } catch (err) {
      setErrorState({
        status: 500,
        code: "NETWORK_ERROR",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setLoading(false);
    }
  };

  const sortedVectors = useMemo(() => {
    if (!result) {
      return [];
    }
    return [...result.response.data]
      .sort((a, b) => a.index - b.index)
      .map((item) => decodeEmbeddingVector(item.embedding));
  }, [result]);

  const matrix = useMemo(() => computeSimilarityMatrix(sortedVectors), [sortedVectors]);
  const vectorDim = sortedVectors[0]?.length ?? 0;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Batch Embedding Inputs</CardTitle>
            <CardDescription>
              Compute dense embeddings via `POST /v1/embeddings` and inspect cosine similarity.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-32">
              <Label htmlFor={`${baseId}-dims`} className="sr-only">
                Dimensions (Optional)
              </Label>
              <Input
                id={`${baseId}-dims`}
                type="number"
                min="1"
                placeholder="Dims (auto)"
                value={dimensions}
                onChange={(e) => setDimensions(e.target.value)}
                className="h-8 font-mono text-xs tabular-nums"
              />
            </div>
            <Button
              variant="secondary"
              size="sm"
              onClick={handleAddRow}
              leftIcon={<Plus className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Add Text
            </Button>
            <Button
              variant="primary"
              size="sm"
              loading={loading}
              disabled={!modelId}
              onClick={() => void handleRun()}
              leftIcon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Compute
            </Button>
          </div>
        </CardHeader>

        <CardContent className="space-y-2.5">
          {rows.map((item, idx) => (
            <div key={item.id} className="flex items-center gap-2">
              <span className="w-8 shrink-0 font-mono text-xs text-[var(--fg-muted)] tabular-nums">
                T{idx + 1}
              </span>
              <Label htmlFor={`${baseId}-${item.id}`} className="sr-only">
                Text {idx + 1}
              </Label>
              <Input
                id={`${baseId}-${item.id}`}
                value={item.text}
                onChange={(e) =>
                  setRows((prev) =>
                    prev.map((row) =>
                      row.id === item.id ? { ...row, text: e.target.value } : row,
                    ),
                  )
                }
                placeholder={`Input text #${idx + 1}...`}
                className="text-xs"
              />
              <Button
                variant="ghost"
                size="sm"
                disabled={rows.length <= 1}
                onClick={() => setRows((prev) => prev.filter((row) => row.id !== item.id))}
                aria-label={`Remove text ${idx + 1}`}
                leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Remove
              </Button>
            </div>
          ))}
        </CardContent>
      </Card>

      {loading ? (
        <PendingSpinner label="Generating embeddings..." detail={`Model: ${modelId}`} />
      ) : null}

      {errorState ? (
        errorState.status === 401 || errorState.status === 403 ? (
          <ForbiddenNotice title="Authentication Required" reason={errorState.message} />
        ) : (
          <ErrorRetryBanner
            title="Embedding Request Failed"
            errorCode={errorState.code}
            message={errorState.message}
            onRetry={() => void handleRun()}
            retrying={loading}
          />
        )
      ) : null}

      {!result ? (
        <EmptyState
          title="No Embedding Vectors Yet"
          description="Run Compute to inspect output dimensions, token usage, and pairwise cosine similarity."
        />
      ) : (
        <Card>
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Pairwise Cosine Similarity Matrix</CardTitle>
              <CardDescription>
                Model: {result.response.model} · Dimension: {vectorDim}
              </CardDescription>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="solid">Dim {vectorDim}</Badge>
              <Badge variant="outline">Prompt {result.response.usage.prompt_tokens} tok</Badge>
              <Badge variant="outline">Total {result.response.usage.total_tokens} tok</Badge>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full border-collapse font-mono text-xs tabular-nums">
              <thead>
                <tr>
                  <th className="border border-[var(--border-default)] bg-[var(--surface-subtle)] px-2.5 py-2 text-left text-[var(--fg-muted)]">
                    Index
                  </th>
                  {result.snapshotRows.map((colRow, colIdx) => (
                    <th
                      key={colRow.id}
                      className="border border-[var(--border-default)] bg-[var(--surface-subtle)] px-2.5 py-2 text-center text-[var(--fg-primary)]"
                    >
                      T{colIdx + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rowIdx) => {
                  const rowMeta = result.snapshotRows[rowIdx];
                  const rowKey = rowMeta?.id ?? String(rowIdx);
                  return (
                    <tr key={rowKey}>
                      <th className="border border-[var(--border-default)] bg-[var(--surface-subtle)] px-2.5 py-2 text-left text-[var(--fg-primary)]">
                        T{rowIdx + 1}
                      </th>
                      {row.map((score, colIdx) => {
                        const colMeta = result.snapshotRows[colIdx];
                        const cellKey = `${rowKey}:${colMeta?.id ?? String(colIdx)}`;
                        const isDiag = rowIdx === colIdx;
                        const isHigh = !isDiag && score >= 0.65;
                        return (
                          <td
                            key={cellKey}
                            className={
                              isDiag
                                ? "border border-[var(--border-default)] bg-[var(--surface-inverse)] px-2.5 py-2 text-center font-semibold text-[var(--fg-inverse)]"
                                : isHigh
                                  ? "border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-2 text-center font-semibold text-[var(--fg-primary)]"
                                  : "border border-[var(--border-subtle)] px-2.5 py-2 text-center text-[var(--fg-secondary)]"
                            }
                          >
                            {score.toFixed(4)}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
