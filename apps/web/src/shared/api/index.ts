export interface ParsedSdkError {
  readonly status: number;
  readonly code?: string;
  readonly message: string;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Extract status, error code, and message from an OpenAI or Anthropic SDK error envelope. */
export function parseSdkError(error: unknown, response?: Response): ParsedSdkError {
  const status = response?.status ?? 500;
  if (isPlainRecord(error)) {
    if (isPlainRecord(error.error)) {
      const msg =
        typeof error.error.message === "string" && error.error.message.trim()
          ? error.error.message
          : `Request failed with HTTP ${status}`;
      const code =
        typeof error.error.code === "string"
          ? error.error.code
          : typeof error.error.type === "string"
            ? error.error.type
            : `HTTP_${status}`;
      return { status, code, message: msg };
    }
    if (typeof error.message === "string" && error.message.trim()) {
      return { status, code: `HTTP_${status}`, message: error.message };
    }
  }
  if (error instanceof Error) {
    return { status, code: `HTTP_${status}`, message: error.message };
  }
  return { status, code: `HTTP_${status}`, message: `Request failed with HTTP ${status}` };
}

/** Trigger a client-side file download for text, JSON, Markdown, or JSONL payloads. */
export function triggerTextFileDownload(
  filename: string,
  content: string,
  mimeType = "text/plain;charset=utf-8",
): boolean {
  if (
    typeof document === "undefined" ||
    typeof URL === "undefined" ||
    typeof URL.createObjectURL !== "function"
  ) {
    return false;
  }
  const blob = new Blob([content], { type: mimeType });
  const objectUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    return true;
  } finally {
    window.setTimeout(() => {
      URL.revokeObjectURL(objectUrl);
    }, 1000);
  }
}
