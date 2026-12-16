import { Check, Globe, KeyRound, Laptop } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { type ConnectionMode, useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorRetryBanner,
  Input,
  Label,
} from "@/shared/ui";

/** Dual-mode connection switcher (Local IPC vs Remote `prism` + memory-only API key). */
export function ConnectionCard() {
  const {
    capabilities,
    connectionMode,
    remoteBaseUrl,
    hasRemoteApiKey,
    setConnection,
    desktopState,
  } = useStudio();
  const baseId = useId();

  const [modeDraft, setModeDraft] = useState<ConnectionMode>(connectionMode);
  const [urlDraft, setUrlDraft] = useState(remoteBaseUrl);
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [savedFlag, setSavedFlag] = useState(false);

  useEffect(() => {
    setModeDraft(connectionMode);
  }, [connectionMode]);

  useEffect(() => {
    setUrlDraft(remoteBaseUrl);
  }, [remoteBaseUrl]);

  const handleSave = async (nextMode: ConnectionMode = modeDraft) => {
    setSaving(true);
    setSaveError(null);
    setSavedFlag(false);
    try {
      await setConnection({
        mode: nextMode,
        remoteBaseUrl: urlDraft.trim() || null,
        remoteApiKey: apiKeyDraft.trim() ? apiKeyDraft.trim() : undefined,
      });
      setApiKeyDraft("");
      setSavedFlag(true);
      window.setTimeout(() => setSavedFlag(false), 2_000);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleClearKey = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      await setConnection({
        mode: modeDraft,
        remoteBaseUrl: urlDraft.trim() || null,
        remoteApiKey: "",
      });
      setApiKeyDraft("");
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Engine Connection Mode</CardTitle>
          <CardDescription>
            {capabilities.supportsLocalEngine
              ? "Switch between in-process zero-port Tauri IPC or a remote prism daemon."
              : "Target a remote prism origin or leave empty for same-origin /dashboard."}
          </CardDescription>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant={connectionMode === "local_engine" ? "solid" : "outline"} dot="solid">
            {connectionMode === "local_engine" ? "Local IPC" : "Remote Daemon"}
          </Badge>
          {hasRemoteApiKey ? <Badge variant="solid">API Key Active</Badge> : null}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {saveError ? <ErrorRetryBanner title="Connection Error" message={saveError} /> : null}

        {capabilities.supportsLocalEngine ? (
          <fieldset
            className="m-0 grid grid-cols-1 gap-2 border-0 p-0 sm:grid-cols-2"
            aria-label="Connection Mode"
          >
            <button
              type="button"
              aria-pressed={modeDraft === "local_engine"}
              onClick={() => {
                setModeDraft("local_engine");
                void handleSave("local_engine");
              }}
              className={
                modeDraft === "local_engine"
                  ? "flex items-start gap-3 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-inverse)] p-3 text-left text-[var(--fg-inverse)] cursor-pointer"
                  : "flex items-start gap-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 text-left text-[var(--fg-primary)] hover:border-[var(--border-strong)] cursor-pointer"
              }
            >
              <Laptop className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div className="space-y-0.5">
                <p className="text-xs font-semibold">Local In-Process Engine (IPC)</p>
                <p className="text-[11px] opacity-80">
                  Zero TCP ports exposed by default; direct Tauri streaming channel.
                </p>
              </div>
            </button>

            <button
              type="button"
              aria-pressed={modeDraft === "remote_daemon"}
              onClick={() => setModeDraft("remote_daemon")}
              className={
                modeDraft === "remote_daemon"
                  ? "flex items-start gap-3 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--surface-inverse)] p-3 text-left text-[var(--fg-inverse)] cursor-pointer"
                  : "flex items-start gap-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 text-left text-[var(--fg-primary)] hover:border-[var(--border-strong)] cursor-pointer"
              }
            >
              <Globe className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div className="space-y-0.5">
                <p className="text-xs font-semibold">Remote prism Daemon</p>
                <p className="text-[11px] opacity-80">
                  Connect to a remote GPU host via HTTP/HTTPS and Bearer key.
                </p>
              </div>
            </button>
          </fieldset>
        ) : null}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-remote-url`}>Remote Daemon Origin</Label>
            <Input
              id={`${baseId}-remote-url`}
              value={urlDraft}
              onChange={(e) => setUrlDraft(e.target.value)}
              placeholder="https://prism-node.example.com"
              className="font-mono text-xs"
            />
            <p className="text-[11px] text-[var(--fg-muted)]">
              {capabilities.supportsLocalEngine
                ? "Required when Remote Daemon mode is active."
                : "Leave empty to use the current browser origin."}
            </p>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-api-key`}>API Key (Memory-Only)</Label>
            <Input
              id={`${baseId}-api-key`}
              type="password"
              autoComplete="off"
              value={apiKeyDraft}
              onChange={(e) => setApiKeyDraft(e.target.value)}
              placeholder={
                hasRemoteApiKey ? "Configured in memory (enter to replace)" : "sk-prism-..."
              }
              className="font-mono text-xs"
            />
            <p className="text-[11px] text-[var(--fg-muted)]">
              Never written to disk or localStorage; cleared on process exit.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3">
          <span className="font-mono text-[11px] text-[var(--fg-muted)]">
            {desktopState
              ? `Desktop Runtime v${desktopState.engine_version}`
              : "Browser Web Transport"}
          </span>
          <div className="flex items-center gap-2">
            {hasRemoteApiKey ? (
              <Button
                variant="ghost"
                size="sm"
                loading={saving}
                onClick={() => void handleClearKey()}
                leftIcon={<KeyRound className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Clear Key
              </Button>
            ) : null}
            <Button
              variant="primary"
              size="sm"
              loading={saving}
              onClick={() => void handleSave(modeDraft)}
              leftIcon={
                savedFlag ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : undefined
              }
            >
              {savedFlag ? "Saved" : "Apply Connection"}
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
