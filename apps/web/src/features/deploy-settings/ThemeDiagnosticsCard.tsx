import { Check, Copy, Download, Monitor, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { exportDiagnostics, type ThemePreference, useStudio } from "@/shared/platform";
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
} from "@/shared/ui";

const THEME_OPTIONS: readonly {
  id: ThemePreference;
  label: string;
  icon: typeof Sun;
}[] = [
  { id: "light", label: "Light (White)", icon: Sun },
  { id: "dark", label: "Dark (Black)", icon: Moon },
  { id: "system", label: "System", icon: Monitor },
];

/** Monochrome Light/Dark/System theme selector and sanitized desktop diagnostics exporter. */
export function ThemeDiagnosticsCard() {
  const { theme, resolvedTheme, setTheme, capabilities } = useStudio();
  const [exporting, setExporting] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [diagJson, setDiagJson] = useState<string | null>(null);
  const [copiedDiag, setCopiedDiag] = useState(false);

  const handleExport = async () => {
    setExporting(true);
    setDiagError(null);
    try {
      const json = await exportDiagnostics();
      setDiagJson(json);
    } catch (err) {
      setDiagError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleDownload = () => {
    if (!diagJson || typeof document === "undefined") {
      return;
    }
    const blob = new Blob([diagJson], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `prism-infer-diagnostics-${Date.now()}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const handleCopyDiag = async () => {
    if (!diagJson || typeof navigator === "undefined" || !navigator.clipboard) {
      return;
    }
    await navigator.clipboard.writeText(diagJson);
    setCopiedDiag(true);
    window.setTimeout(() => setCopiedDiag(false), 1_800);
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Monochrome Appearance</CardTitle>
            <CardDescription>
              High-contrast zero-color surface tokens calibrated for Light and Dark modes.
            </CardDescription>
          </div>
          <Badge variant="outline">Active: {resolvedTheme}</Badge>
        </CardHeader>
        <CardContent>
          <fieldset
            className="m-0 grid grid-cols-3 gap-2 border-0 p-0"
            aria-label="Theme Preference"
          >
            {THEME_OPTIONS.map((opt) => {
              const Icon = opt.icon;
              const selected = theme === opt.id;
              return (
                <Button
                  key={opt.id}
                  aria-pressed={selected}
                  variant={selected ? "primary" : "secondary"}
                  size="md"
                  onClick={() => void setTheme(opt.id)}
                  leftIcon={<Icon className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="w-full"
                >
                  {opt.label}
                </Button>
              );
            })}
          </fieldset>
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Sanitized Diagnostics Bundle</CardTitle>
            <CardDescription>
              Export desktop runtime, preferences, and redacted diagnostic state as JSON.
            </CardDescription>
          </div>
          {capabilities.supportsDiagnosticsExport ? (
            <Button
              variant="secondary"
              size="sm"
              loading={exporting}
              onClick={() => void handleExport()}
              leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Export JSON
            </Button>
          ) : null}
        </CardHeader>
        <CardContent className="space-y-3">
          {!capabilities.supportsDiagnosticsExport ? (
            <ForbiddenNotice
              title="Desktop Runtime Required"
              reason="OS-level diagnostics bundle export is available inside the Tauri desktop app."
            />
          ) : (
            <>
              {diagError ? <ErrorRetryBanner title="Export Failed" message={diagError} /> : null}
              {diagJson ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-end gap-2">
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => void handleCopyDiag()}
                      leftIcon={
                        copiedDiag ? (
                          <Check className="h-3.5 w-3.5" aria-hidden="true" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                        )
                      }
                    >
                      {copiedDiag ? "Copied" : "Copy"}
                    </Button>
                    <Button
                      variant="primary"
                      size="sm"
                      onClick={handleDownload}
                      leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                    >
                      Download .json
                    </Button>
                  </div>
                  <pre className="max-h-48 overflow-auto rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 font-mono text-[11px] text-[var(--fg-secondary)]">
                    <code>{diagJson}</code>
                  </pre>
                </div>
              ) : (
                <p className="text-xs text-[var(--fg-muted)]">
                  API keys and secret tokens are automatically stripped prior to export.
                </p>
              )}
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
