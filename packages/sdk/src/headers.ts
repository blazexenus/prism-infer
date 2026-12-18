export type PrismLane = "batch" | "interactive";
export type PrismAuthStyle = "bearer" | "x-api-key";

export interface PrismHeaderOptions {
  /** Explicit prefix-cache tenant/workspace isolation salt (`X-Prism-Cache-Salt`). */
  cacheSalt?: string | null;
  /** Enforce zero-disk confidential mode (`X-Prism-No-Disk-Cache: true`). */
  noDiskCache?: boolean | null;
  /** Integer scheduling priority (`X-Prism-Priority`). */
  priority?: number | null;
  /** Scheduling lane (`X-Prism-Lane: "batch" | "interactive"`). */
  lane?: PrismLane | null;
  /** Optional API key serialized according to `authStyle` (defaults to `"bearer"`). */
  apiKey?: string | null;
  /** Credential header format (`"bearer"` -> `Authorization`, `"x-api-key"` -> `x-api-key`). */
  authStyle?: PrismAuthStyle;
  /** Optional `anthropic-version` header for `/v1/messages` requests. */
  anthropicVersion?: string | null;
}

export interface PrismHttpErrorOptions {
  message?: string;
  code?: string;
  errorType?: string;
  body?: unknown;
}

/** Structured HTTP error thrown on non-2xx responses from `prism-infer` endpoints. */
export class PrismHttpError extends Error {
  readonly status: number;
  readonly statusText: string;
  readonly code?: string;
  readonly errorType?: string;
  readonly response: Response;
  readonly body?: unknown;

  constructor(response: Response, options: PrismHttpErrorOptions = {}) {
    const status = response.status;
    const fallback = `HTTP ${status}${response.statusText ? ` ${response.statusText}` : ""}`;
    super(options.message?.trim() || fallback);
    this.name = "PrismHttpError";
    this.status = status;
    this.statusText = response.statusText;
    this.code = options.code;
    this.errorType = options.errorType;
    this.response = response;
    this.body = options.body;
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function appendHeaderInit(target: Headers, init?: HeadersInit): void {
  if (!init) {
    return;
  }
  if (init instanceof Headers || Array.isArray(init)) {
    new Headers(init).forEach((value, key) => {
      target.set(key, value);
    });
    return;
  }
  for (const [key, value] of Object.entries(init)) {
    if (value !== undefined && value !== null) {
      target.set(key, String(value));
    }
  }
}

/**
 * Build strongly typed `X-Prism-*` and authentication request headers for `prism-infer`.
 *
 * Fails fast on non-integer `priority` or invalid `lane` values.
 */
export function buildPrismHeaders(options: PrismHeaderOptions = {}): Record<string, string> {
  const headers: Record<string, string> = {};

  const salt = options.cacheSalt?.trim();
  if (salt) {
    headers["X-Prism-Cache-Salt"] = salt;
  }

  if (options.noDiskCache === true) {
    headers["X-Prism-No-Disk-Cache"] = "true";
  }

  if (options.priority !== undefined && options.priority !== null) {
    if (!Number.isInteger(options.priority)) {
      throw new RangeError(
        `X-Prism-Priority must be an integer, received ${String(options.priority)}.`,
      );
    }
    headers["X-Prism-Priority"] = String(options.priority);
  }

  if (options.lane !== undefined && options.lane !== null) {
    if (options.lane !== "batch" && options.lane !== "interactive") {
      throw new RangeError(
        `X-Prism-Lane must be "batch" or "interactive", received ${String(options.lane)}.`,
      );
    }
    headers["X-Prism-Lane"] = options.lane;
  }

  const trimmedKey = options.apiKey?.trim();
  if (trimmedKey) {
    if (options.authStyle === "x-api-key") {
      headers["x-api-key"] = trimmedKey;
    } else {
      headers.Authorization = `Bearer ${trimmedKey}`;
    }
  }

  const anthropicVersion = options.anthropicVersion?.trim();
  if (anthropicVersion) {
    headers["anthropic-version"] = anthropicVersion;
  }

  return headers;
}

export function createAbortError(reason?: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  if (typeof DOMException !== "undefined") {
    return new DOMException("SSE stream aborted.", "AbortError");
  }
  const err = new Error("SSE stream aborted.");
  err.name = "AbortError";
  return err;
}

export async function createPrismHttpError(
  response: Response,
  preParsedBody?: unknown,
): Promise<PrismHttpError> {
  let body: unknown = preParsedBody;
  if (body === undefined && !response.bodyUsed) {
    const rawText = await response.text().catch(() => "");
    if (rawText.trim()) {
      try {
        body = JSON.parse(rawText);
      } catch {
        body = rawText;
      }
    }
  }

  let message: string | undefined;
  let code: string | undefined;
  let errorType: string | undefined;

  if (isPlainRecord(body)) {
    if (isPlainRecord(body.error)) {
      if (typeof body.error.message === "string") {
        message = body.error.message;
      }
      if (typeof body.error.code === "string") {
        code = body.error.code;
      }
      if (typeof body.error.type === "string") {
        errorType = body.error.type;
      }
    } else if (typeof body.message === "string") {
      message = body.message;
    }
  } else if (typeof body === "string" && body.trim()) {
    message = body.trim().slice(0, 300);
  }

  return new PrismHttpError(response, { message, code, errorType, body });
}
