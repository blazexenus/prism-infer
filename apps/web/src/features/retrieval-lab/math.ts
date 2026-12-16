/** Compute cosine similarity in `[-1, 1]` between two equal-length vectors. */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i += 1) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    if (!Number.isFinite(va) || !Number.isFinite(vb)) {
      return 0;
    }
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA <= 0 || normB <= 0) {
    return 0;
  }
  const sim = dot / (Math.sqrt(normA) * Math.sqrt(normB));
  return Number.isFinite(sim) ? Math.max(-1, Math.min(1, sim)) : 0;
}

/** Build pairwise cosine similarity matrix `[N][N]`. */
export function computeSimilarityMatrix(vectors: readonly (readonly number[])[]): number[][] {
  return vectors.map((rowVec, i) =>
    vectors.map((colVec, j) => (i === j ? 1 : cosineSimilarity(rowVec, colVec))),
  );
}

/** Extract structured API error status, code, and message from SDK error responses. */
export function parseRetrievalSdkError(
  error: unknown,
  response?: Response,
): { status: number; code?: string; message: string } {
  const status = response?.status ?? 500;
  if (
    typeof error === "object" &&
    error !== null &&
    "error" in error &&
    typeof error.error === "object" &&
    error.error !== null
  ) {
    const body = error.error as { message?: unknown; code?: unknown };
    const message =
      typeof body.message === "string" && body.message.trim()
        ? body.message
        : `Request failed with HTTP ${status}`;
    const code = typeof body.code === "string" ? body.code : `HTTP_${status}`;
    return { status, code, message };
  }
  if (error instanceof Error) {
    return { status, code: `HTTP_${status}`, message: error.message };
  }
  return { status, code: `HTTP_${status}`, message: `Request failed with HTTP ${status}` };
}
