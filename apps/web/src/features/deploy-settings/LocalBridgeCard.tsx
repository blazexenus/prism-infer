import { Power, PowerOff } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorRetryBanner,
  ForbiddenNotice,
  Input,
  Label,
  Switch,
} from "@/shared/ui";
import { defaultLocalBindAddr } from "./snippets.ts";

/** Desktop-only toggle for exposing local OpenAI/Anthropic compatible TCP HTTP server. */
export function LocalBridgeCard() {
  const { capabilities, desktopState, toggleLocalHttp, setAutoStartHttp } = useStudio();
  const listenInputId = useId();
  const autoStartSwitchId = useId();
  const bridge = desktopState?.local_http_bridge;
  const preferredAddr =
    bridge?.listen_addr ?? desktopState?.preferences.local_http_listen ?? defaultLocalBindAddr();

  const [listenAddr, setListenAddr] = useState(preferredAddr);
  const [busy, setBusy] = useState(false);
  const [autoStartBusy, setAutoStartBusy] = useState(false);
  const [bridgeError, setBridgeError] = useState<string | null>(null);

  useEffect(() => {
    if (preferredAddr) {
      setListenAddr(preferredAddr);
    }
  }, [preferredAddr]);

  if (!capabilities.supportsLocalHttpBridge) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Local OpenAI / Anthropic HTTP Bridge</CardTitle>
          <CardDescription>
            Expose local engine inference over TCP for external SDKs and IDE plugins.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ForbiddenNotice
            title="Desktop Shell Only"
            reason="The built-in TCP HTTP bridge toggle is controlled inside the Tauri desktop application. In browser mode, connect directly to a running prism listener."
          />
        </CardContent>
      </Card>
    );
  }

  const isRunning = Boolean(bridge?.running);
  const autoStart = Boolean(desktopState?.preferences.auto_start_http);

  const handleToggle = async () => {
    setBusy(true);
    setBridgeError(null);
    try {
      await toggleLocalHttp(!isRunning, listenAddr.trim() || defaultLocalBindAddr());
    } catch (err) {
      setBridgeError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleToggleAutoStart = async () => {
    setAutoStartBusy(true);
    setBridgeError(null);
    try {
      await setAutoStartHttp(!autoStart);
    } catch (err) {
      setBridgeError(err instanceof Error ? err.message : String(err));
    } finally {
      setAutoStartBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Local OpenAI / Anthropic HTTP Bridge</CardTitle>
          <CardDescription>
            Publish the in-process desktop engine to local external clients on demand.
          </CardDescription>
        </div>
        <Badge variant={isRunning ? "solid" : "muted"} dot={isRunning ? "solid" : "none"}>
          {isRunning ? `Listening · ${bridge?.listen_addr ?? listenAddr}` : "Stopped"}
        </Badge>
      </CardHeader>

      <CardContent className="space-y-4">
        {bridgeError || bridge?.last_error ? (
          <ErrorRetryBanner
            title="Bridge Error"
            message={bridgeError ?? bridge?.last_error ?? "Unknown bridge failure"}
          />
        ) : null}

        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex-1 space-y-1.5">
            <Label htmlFor={listenInputId}>Bind Address (host:port)</Label>
            <Input
              id={listenInputId}
              value={listenAddr}
              onChange={(e) => setListenAddr(e.target.value)}
              disabled={isRunning || busy}
              placeholder={defaultLocalBindAddr()}
              className="font-mono text-xs"
            />
          </div>

          <Button
            variant={isRunning ? "danger" : "primary"}
            size="md"
            loading={busy}
            disabled={autoStartBusy}
            onClick={() => void handleToggle()}
            leftIcon={
              isRunning ? (
                <PowerOff className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Power className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
          >
            {isRunning ? "Stop Local HTTP" : "Start Local HTTP"}
          </Button>
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-3">
          <div>
            <Label htmlFor={autoStartSwitchId} className="text-[var(--fg-primary)]">
              Auto-start local HTTP bridge on desktop launch
            </Label>
            <p className="text-[11px] text-[var(--fg-muted)]">
              Automatically bind the local TCP endpoint whenever the desktop app starts.
            </p>
          </div>
          <Switch
            id={autoStartSwitchId}
            label="Auto-start local HTTP bridge on desktop launch"
            checked={autoStart}
            disabled={busy || autoStartBusy}
            onCheckedChange={() => void handleToggleAutoStart()}
          />
        </div>
      </CardContent>
    </Card>
  );
}
