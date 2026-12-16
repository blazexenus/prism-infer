export type SnippetKind = "openai_curl" | "anthropic_curl" | "python_sdk";

export const DEFAULT_LOCAL_HOST = "127.0.0.1";
export const DEFAULT_LOCAL_PORT = "18100";

export function defaultLocalBindAddr(): string {
  return `${DEFAULT_LOCAL_HOST}:${DEFAULT_LOCAL_PORT}`;
}

export function resolveSnippetEndpointBase(options: {
  isDesktop: boolean;
  connectionMode: "local_engine" | "remote_daemon";
  remoteBaseUrl: string;
  localBridgeListenAddr?: string | null;
}): string {
  if (options.connectionMode === "remote_daemon" && options.remoteBaseUrl.trim()) {
    return options.remoteBaseUrl.trim().replace(/\/+$/, "");
  }
  if (options.isDesktop) {
    const addr = options.localBridgeListenAddr?.trim() || defaultLocalBindAddr();
    return `http://${addr}`;
  }
  if (typeof window !== "undefined" && window.location?.origin) {
    return window.location.origin.replace(/\/+$/, "");
  }
  return `http://${DEFAULT_LOCAL_HOST}:${DEFAULT_LOCAL_PORT}`;
}

export function buildClientSnippet(
  kind: SnippetKind,
  endpointBase: string,
  modelId: string,
): string {
  const model = modelId || "prism-default";
  const base = endpointBase.replace(/\/+$/, "");

  if (kind === "openai_curl") {
    return [
      `curl -N -X POST "${base}/v1/chat/completions" \\`,
      `  -H "Content-Type: application/json" \\`,
      `  -H "Authorization: Bearer $PRISM_API_KEY" \\`,
      `  -d '{`,
      `    "model": "${model}",`,
      `    "messages": [{"role": "user", "content": "Hello prism-infer"}],`,
      `    "stream": true`,
      `  }'`,
    ].join("\n");
  }

  if (kind === "anthropic_curl") {
    return [
      `curl -N -X POST "${base}/v1/messages" \\`,
      `  -H "Content-Type: application/json" \\`,
      `  -H "x-api-key: $PRISM_API_KEY" \\`,
      `  -H "anthropic-version": "2023-06-01" \\`,
      `  -d '{`,
      `    "model": "${model}",`,
      `    "max_tokens": 512,`,
      `    "messages": [{"role": "user", "content": "Hello prism-infer"}],`,
      `    "stream": true`,
      `  }'`,
    ].join("\n");
  }

  return [
    `from openai import OpenAI`,
    `import os`,
    ``,
    `client = OpenAI(`,
    `    base_url="${base}/v1",`,
    `    api_key=os.environ.get("PRISM_API_KEY", "local-dev"),`,
    `)`,
    ``,
    `stream = client.chat.completions.create(`,
    `    model="${model}",`,
    `    messages=[{"role": "user", "content": "Hello prism-infer"}],`,
    `    stream=True,`,
    `)`,
    `for chunk in stream:`,
    `    delta = chunk.choices[0].delta.content`,
    `    if delta:`,
    `        print(delta, end="", flush=True)`,
  ].join("\n");
}
