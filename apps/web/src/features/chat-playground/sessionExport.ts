import type { ChatEndpointMode } from "./responsesProtocol.ts";
import type { ChatSessionRecord } from "./sessionStore.ts";

export const CHAT_SESSION_EXPORT_VERSION = 1;

function getEffectiveEndpoint(session: ChatSessionRecord): ChatEndpointMode {
  return session.params.apiMode === "anthropic" ? "anthropic" : session.openAiEndpoint;
}

/** Format a session record into portable Markdown including parameters, turns, and telemetry. */
export function exportSessionToMarkdown(session: ChatSessionRecord): string {
  const endpoint = getEffectiveEndpoint(session);
  const lines: string[] = [
    `# ${session.title}`,
    "",
    `- **Session ID**: \`${session.id}\``,
    `- **Model**: \`${session.modelId || "unselected"}\``,
    `- **Endpoint**: \`${endpoint === "anthropic" ? "/v1/messages" : endpoint === "responses" ? "/v1/responses" : "/v1/chat/completions"}\``,
    `- **Temperature / Top-P / Max Tokens**: \`${session.params.temperature}\` / \`${session.params.topP}\` / \`${session.params.maxTokens}\``,
    `- **Cache Headers**: \`X-Prism-Cache-Salt=${session.params.cacheSalt.trim() || "(unset)"}\` · \`X-Prism-No-Disk-Cache=${session.params.noDiskCache ? "true" : "false"}\``,
    `- **Updated At**: ${new Date(session.updatedAt).toISOString()}`,
    "",
  ];

  if (session.params.systemPrompt.trim()) {
    lines.push("## System Prompt", "", session.params.systemPrompt.trim(), "");
  }

  lines.push("## Conversation", "");

  if (session.turns.length === 0) {
    lines.push("_No messages recorded._", "");
    return lines.join("\n");
  }

  for (const turn of session.turns) {
    if (turn.role === "user") {
      lines.push("### User", "");
      if (turn.attachments.length > 0) {
        lines.push(
          `Attachments: ${turn.attachments.map((a) => `\`${a.name}\` (${a.kind})`).join(", ")}`,
          "",
        );
      }
      if (turn.text) {
        lines.push(turn.text, "");
      }
      continue;
    }

    if (turn.role === "tool") {
      lines.push(
        `### Tool Result (${turn.toolName ?? "tool"} · \`${turn.toolCallId ?? ""}\`)`,
        "",
        "```json",
        turn.text,
        "```",
        "",
      );
      continue;
    }

    lines.push("### Assistant", "");
    if (turn.reasoning) {
      lines.push(
        "<details>",
        "<summary>Thinking Process</summary>",
        "",
        "```text",
        turn.reasoning,
        "```",
        "",
        "</details>",
        "",
      );
    }
    if (turn.text) {
      lines.push(turn.text, "");
    }
    if (turn.toolCalls && turn.toolCalls.length > 0) {
      for (const tc of turn.toolCalls) {
        lines.push(
          `#### Tool Call: \`${tc.name}\` (\`${tc.id}\`)`,
          "",
          "```json",
          tc.argumentsJson,
          "```",
          "",
        );
      }
    }
    if (turn.error) {
      lines.push(`> Error: ${turn.error}`, "");
    }
    if (turn.metrics) {
      const m = turn.metrics;
      lines.push(
        `> Metrics: TTFT=${m.ttftMs !== null ? `${m.ttftMs.toFixed(0)}ms` : "--"}, TPOT=${m.tpotMs !== null ? `${m.tpotMs.toFixed(1)}ms` : "--"}, Rate=${m.tokPerSec !== null ? `${m.tokPerSec.toFixed(1)} tok/s` : "--"}, Prompt=${m.promptTokens ?? "--"}, Completion=${m.completionTokens ?? "--"}, Cached=${m.cachedTokens ?? "--"}`,
        "",
      );
    }
  }

  return lines.join("\n");
}

/** Format a session record as structured JSON for reproducible export. */
export function exportSessionToJson(session: ChatSessionRecord): string {
  return JSON.stringify(
    {
      schemaVersion: CHAT_SESSION_EXPORT_VERSION,
      exportedAt: new Date().toISOString(),
      session,
    },
    null,
    2,
  );
}

/** Build a filesystem-safe export filename for Markdown or JSON session download. */
export function buildSessionExportFilename(
  session: ChatSessionRecord,
  format: "md" | "json",
): string {
  const slug = session.title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40);
  return `prism-session-${slug || session.id}.${format}`;
}
