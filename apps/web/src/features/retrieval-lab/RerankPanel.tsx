import type { RerankResponse } from "@prism-infer/sdk";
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
  Textarea,
} from "@/shared/ui";
import { parseRetrievalSdkError } from "./math.ts";

export interface RerankPanelProps {
  modelId: string;
}

interface DocRow {
  readonly id: string;
  readonly text: string;
}

const DEFAULT_QUERY = "How does prism-infer manage KV cache tiers across VRAM, RAM, and NVMe?";
const DEFAULT_DOCS: DocRow[] = [
  {
    id: "rerank-doc-1",
    text: "prism-infer uses a 4-tier storage waterfall spanning L1 VRAM, L2 pinned RAM Radix cache, and L3 NVMe cold cache.",
  },
  {
    id: "rerank-doc-2",
    text: "Web Studio communicates over a pure monochrome interface without external database dependencies.",
  },
  {
    id: "rerank-doc-3",
    text: "Radix prefix caching in pinned host RAM reduces prefill latency when VRAM capacity is tight.",
  },
];

/** Cross-encoder query-document reranking workbench (`POST /v1/rerank`). */
export function RerankPanel({ modelId }: RerankPanelProps) {
  const { sdkClient } = useStudio();
  const baseId = useId();
  const nextSeqRef = useRef(4);
  const [query, setQuery] = useState(DEFAULT_QUERY);
  const [docs, setDocs] = useState<DocRow[]>(DEFAULT_DOCS);
  const [topN, setTopN] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorState, setErrorState] = useState<{
    status: number;
    code?: string;
    message: string;
  } | null>(null);
  const [result, setResult] = useState<{
    response: RerankResponse;
    snapshotDocs: string[];
  } | null>(null);

  const handleAddDoc = () => {
    const id = `rerank-doc-${nextSeqRef.current}`;
    nextSeqRef.current += 1;
    setDocs((prev) => [...prev, { id, text: "" }]);
  };

  const handleRun = async () => {
    const cleanDocs = docs.map((d) => d.text.trim()).filter(Boolean);
    if (!modelId || !query.trim() || cleanDocs.length === 0) {
      setErrorState({
        status: 400,
        code: "INVALID_INPUT",
        message: "Select a model, enter a query, and provide at least one document.",
      });
      return;
    }
    const parsedTopN = topN.trim() ? Number(topN.trim()) : null;
    if (parsedTopN !== null && (!Number.isInteger(parsedTopN) || parsedTopN <= 0)) {
      setErrorState({
        status: 400,
        code: "INVALID_TOP_N",
        message: "top_n must be a positive integer.",
      });
      return;
    }

    setLoading(true);
    setErrorState(null);
    try {
      const { data, error, response } = await sdkClient.POST("/v1/rerank", {
        body: {
          model: modelId,
          query: query.trim(),
          documents: cleanDocs,
          top_n: parsedTopN,
        },
      });
      if (error || !data) {
        setErrorState(parseRetrievalSdkError(error, response));
        return;
      }
      setResult({ response: data, snapshotDocs: cleanDocs });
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

  const sortedResults = useMemo(() => {
    if (!result) {
      return [];
    }
    return [...result.response.results].sort((a, b) => b.relevance_score - a.relevance_score);
  }, [result]);

  const maxAbsScore = useMemo(() => {
    if (sortedResults.length === 0) {
      return 1;
    }
    return Math.max(...sortedResults.map((r) => Math.abs(r.relevance_score)), 1);
  }, [sortedResults]);

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Query &amp; Candidate Documents</CardTitle>
            <CardDescription>
              Score document relevance descending via `POST /v1/rerank`.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-28">
              <Label htmlFor={`${baseId}-topn`} className="sr-only">
                Top N (Optional)
              </Label>
              <Input
                id={`${baseId}-topn`}
                type="number"
                min="1"
                placeholder="Top N"
                value={topN}
                onChange={(e) => setTopN(e.target.value)}
                className="h-8 font-mono text-xs tabular-nums"
              />
            </div>
            <Button
              variant="secondary"
              size="sm"
              onClick={handleAddDoc}
              leftIcon={<Plus className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Add Doc
            </Button>
            <Button
              variant="primary"
              size="sm"
              loading={loading}
              disabled={!modelId}
              onClick={() => void handleRun()}
              leftIcon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Rerank
            </Button>
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-query`}>Search Query</Label>
            <Input
              id={`${baseId}-query`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Enter search query..."
              className="text-xs"
            />
          </div>

          <div className="space-y-2">
            <Label>Documents</Label>
            {docs.map((doc, idx) => (
              <div key={doc.id} className="flex items-start gap-2">
                <span className="mt-2 w-8 shrink-0 font-mono text-xs text-[var(--fg-muted)] tabular-nums">
                  D{idx + 1}
                </span>
                <Textarea
                  rows={2}
                  aria-label={`Candidate document ${idx + 1}`}
                  value={doc.text}
                  onChange={(e) =>
                    setDocs((prev) =>
                      prev.map((row) =>
                        row.id === doc.id ? { ...row, text: e.target.value } : row,
                      ),
                    )
                  }
                  placeholder={`Candidate document #${idx + 1}...`}
                  className="text-xs"
                />
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={docs.length <= 1}
                  onClick={() => setDocs((prev) => prev.filter((row) => row.id !== doc.id))}
                  aria-label={`Remove document ${idx + 1}`}
                  leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
                >
                  Remove
                </Button>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {loading ? (
        <PendingSpinner label="Scoring candidate documents..." detail={`Model: ${modelId}`} />
      ) : null}

      {errorState ? (
        errorState.status === 401 || errorState.status === 403 ? (
          <ForbiddenNotice title="Authentication Required" reason={errorState.message} />
        ) : (
          <ErrorRetryBanner
            title="Rerank Request Failed"
            errorCode={errorState.code}
            message={errorState.message}
            onRetry={() => void handleRun()}
            retrying={loading}
          />
        )
      ) : null}

      {!result ? (
        <EmptyState
          title="No Rerank Scores Yet"
          description="Submit a query and candidate documents to rank relevance scores."
        />
      ) : (
        <Card>
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Ranked Relevance Results</CardTitle>
              <CardDescription>Model: {result.response.model}</CardDescription>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant="outline">Prompt {result.response.usage.prompt_tokens} tok</Badge>
              <Badge variant="outline">Total {result.response.usage.total_tokens} tok</Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {sortedResults.map((item, rankIdx) => {
              const clampedWidth = Math.max(
                0,
                Math.min(100, (Math.max(0, item.relevance_score) / maxAbsScore) * 100),
              );
              const docText = result.snapshotDocs[item.index] ?? "";

              return (
                <div
                  key={`rank-${item.index}`}
                  className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge variant={rankIdx === 0 ? "solid" : "outline"}>#{rankIdx + 1}</Badge>
                      <span className="font-mono text-xs text-[var(--fg-muted)] tabular-nums">
                        Doc D{item.index + 1}
                      </span>
                    </div>
                    <span className="font-mono text-xs font-semibold text-[var(--fg-primary)] tabular-nums">
                      Score {item.relevance_score.toFixed(4)}
                    </span>
                  </div>

                  <div
                    role="progressbar"
                    aria-label={`Relevance score for document ${item.index + 1}`}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(clampedWidth)}
                    className="h-1.5 w-full overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-default)] bg-[var(--surface-canvas)]"
                  >
                    <div
                      className="h-full bg-[var(--fg-primary)] transition-[width] duration-200"
                      style={{ width: `${clampedWidth.toFixed(1)}%` }}
                    />
                  </div>

                  <p className="text-xs leading-relaxed text-[var(--fg-secondary)] break-words">
                    {docText}
                  </p>
                </div>
              );
            })}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
