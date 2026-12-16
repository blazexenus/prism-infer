import { Check, Copy, Terminal } from "lucide-react";
import { useMemo, useState } from "react";
import { useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/shared/ui";
import { buildClientSnippet, resolveSnippetEndpointBase, type SnippetKind } from "./snippets.ts";

export interface SnippetsCardProps {
  defaultModelId: string;
}

const SNIPPET_TABS: readonly { id: SnippetKind; label: string }[] = [
  { id: "openai_curl", label: "OpenAI curl" },
  { id: "anthropic_curl", label: "Anthropic curl" },
  { id: "python_sdk", label: "Python SDK" },
];

/** Copyable external SDK & curl integration examples synced to the active endpoint and model. */
export function SnippetsCard({ defaultModelId }: SnippetsCardProps) {
  const { isDesktop, connectionMode, remoteBaseUrl, desktopState } = useStudio();
  const [activeTab, setActiveTab] = useState<SnippetKind>("openai_curl");
  const [copied, setCopied] = useState(false);

  const endpointBase = useMemo(
    () =>
      resolveSnippetEndpointBase({
        isDesktop,
        connectionMode,
        remoteBaseUrl,
        localBridgeListenAddr: desktopState?.local_http_bridge.listen_addr,
      }),
    [connectionMode, desktopState?.local_http_bridge.listen_addr, isDesktop, remoteBaseUrl],
  );

  const snippet = useMemo(
    () => buildClientSnippet(activeTab, endpointBase, defaultModelId),
    [activeTab, defaultModelId, endpointBase],
  );

  const handleCopy = async () => {
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      await navigator.clipboard.writeText(snippet);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1_800);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>External Client Integration Snippets</CardTitle>
          <CardDescription>
            Ready-to-run OpenAI and Anthropic requests targeting the active endpoint.
          </CardDescription>
        </div>
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="tablist"
          aria-label="Client Snippet Format"
        >
          {SNIPPET_TABS.map((tab) => (
            <Button
              key={tab.id}
              role="tab"
              aria-selected={activeTab === tab.id}
              variant={activeTab === tab.id ? "primary" : "secondary"}
              size="sm"
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </Button>
          ))}
        </div>
      </CardHeader>

      <CardContent className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[var(--fg-muted)]">
            <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{endpointBase}</span>
            {defaultModelId ? <Badge variant="outline">{defaultModelId}</Badge> : null}
          </div>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void handleCopy()}
            leftIcon={
              copied ? (
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
          >
            {copied ? "Copied" : "Copy Snippet"}
          </Button>
        </div>

        <pre className="overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4 font-mono text-xs leading-relaxed text-[var(--fg-primary)]">
          <code>{snippet}</code>
        </pre>
      </CardContent>
    </Card>
  );
}
