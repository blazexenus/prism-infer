import { Check, Copy, RotateCcw } from "lucide-react";
import { useId, useState } from "react";
import { Badge, Button, Input, Label, Switch, Textarea } from "@/shared/ui";
import { validateAndParseToolsJson } from "./chatProtocol.ts";
import { buildEquivalentCurlCommand } from "./curlBuilder.ts";
import { type ChatParams, DEFAULT_CHAT_PARAMS } from "./types.ts";

export interface ChatParamsDrawerProps {
  params: ChatParams;
  onChange: (next: ChatParams) => void;
  endpointBase: string;
  modelId: string;
  samplePrompt: string;
}

/** Collapsible sampling, system prompt, JSON Schema, and `curl` generator panel. */
export function ChatParamsDrawer({
  params,
  onChange,
  endpointBase,
  modelId,
  samplePrompt,
}: ChatParamsDrawerProps) {
  const baseId = useId();
  const [copiedCurl, setCopiedCurl] = useState(false);

  const schemaValidationError = (() => {
    if (!params.structuredOutputEnabled) {
      return null;
    }
    try {
      JSON.parse(params.jsonSchemaText);
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : "Invalid JSON";
    }
  })();

  const toolsValidation = params.toolsEnabled
    ? validateAndParseToolsJson(params.toolsJsonText, params.apiMode)
    : null;
  const isAnthropic = params.apiMode === "anthropic";

  const handleCopyCurl = async () => {
    const cmd = buildEquivalentCurlCommand({
      endpointBase,
      modelId,
      params,
      samplePrompt,
    });
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      await navigator.clipboard.writeText(cmd);
      setCopiedCurl(true);
      window.setTimeout(() => setCopiedCurl(false), 1800);
    }
  };

  const updateNumeric = (key: keyof ChatParams, raw: string, fallback: number) => {
    const num = Number(raw);
    onChange({
      ...params,
      [key]: Number.isFinite(num) ? num : fallback,
    });
  };

  return (
    <aside
      aria-label="Generation parameters"
      className="w-full max-w-full overflow-y-auto overflow-x-hidden border-t border-[var(--border-default)] bg-[var(--surface-subtle)] p-4 lg:w-80 lg:shrink-0 lg:border-t-0 lg:border-l"
    >
      <div className="mb-4 flex flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
          <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[var(--fg-primary)]">
            Parameters
          </span>
          <Badge variant="outline">{isAnthropic ? "/v1/messages" : "/v1/chat/completions"}</Badge>
        </div>
        <div className="flex items-center justify-end gap-1.5">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => onChange({ ...DEFAULT_CHAT_PARAMS, apiMode: params.apiMode })}
            leftIcon={<RotateCcw className="h-3 w-3" aria-hidden="true" />}
          >
            Reset
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void handleCopyCurl()}
            leftIcon={
              copiedCurl ? (
                <Check className="h-3 w-3" aria-hidden="true" />
              ) : (
                <Copy className="h-3 w-3" aria-hidden="true" />
              )
            }
          >
            {copiedCurl ? "Copied" : "Copy curl"}
          </Button>
        </div>
      </div>

      <div className="space-y-4">
        <div className="space-y-1.5">
          <Label htmlFor={`${baseId}-system`}>System Prompt</Label>
          <Textarea
            id={`${baseId}-system`}
            rows={3}
            value={params.systemPrompt}
            onChange={(e) => onChange({ ...params, systemPrompt: e.target.value })}
            placeholder="Optional system instruction..."
            className="text-xs"
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-temp`}>Temperature</Label>
            <Input
              id={`${baseId}-temp`}
              type="number"
              step="0.05"
              min="0"
              max="2"
              value={params.temperature}
              onChange={(e) => updateNumeric("temperature", e.target.value, 0.7)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-topp`}>Top P</Label>
            <Input
              id={`${baseId}-topp`}
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.topP}
              onChange={(e) => updateNumeric("topP", e.target.value, 0.9)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-topk`}>Top K</Label>
            <Input
              id={`${baseId}-topk`}
              type="number"
              step="1"
              min="0"
              max="1000"
              value={params.topK}
              onChange={(e) => updateNumeric("topK", e.target.value, 40)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-minp`}>Min P</Label>
            <Input
              id={`${baseId}-minp`}
              type="number"
              step="0.01"
              min="0"
              max="1"
              disabled={isAnthropic}
              value={params.minP}
              onChange={(e) => updateNumeric("minP", e.target.value, 0.05)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-rep`}>Repetition Penalty</Label>
            <Input
              id={`${baseId}-rep`}
              type="number"
              step="0.05"
              min="0.5"
              max="2"
              disabled={isAnthropic}
              value={params.repetitionPenalty}
              onChange={(e) => updateNumeric("repetitionPenalty", e.target.value, 1.05)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-maxtok`}>Max Tokens</Label>
            <Input
              id={`${baseId}-maxtok`}
              type="number"
              step="64"
              min="1"
              max="32768"
              value={params.maxTokens}
              onChange={(e) => updateNumeric("maxTokens", e.target.value, 1024)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
        </div>

        <div className="space-y-3 border-t border-[var(--border-subtle)] pt-3">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-primary)]">
              Cache Debug Headers
            </span>
            {params.noDiskCache ? (
              <Badge variant="double">Zero-Disk</Badge>
            ) : params.cacheSalt.trim() ? (
              <Badge variant="outline">Salted</Badge>
            ) : (
              <Badge variant="muted">Policy Default</Badge>
            )}
          </div>
          <div className="space-y-1">
            <Label htmlFor={`${baseId}-cache-salt`}>X-Prism-Cache-Salt</Label>
            <Input
              id={`${baseId}-cache-salt`}
              value={params.cacheSalt}
              onChange={(e) => onChange({ ...params, cacheSalt: e.target.value })}
              placeholder="Optional prefix-cache isolation salt..."
              className="font-mono text-xs"
            />
            <p className="text-[11px] text-[var(--fg-muted)]">
              Overrides server default salt policy for Radix KV &amp; exact cache.
            </p>
          </div>
          <div className="flex items-center justify-between gap-3">
            <div>
              <Label htmlFor={`${baseId}-nodisk`} className="text-[var(--fg-primary)]">
                X-Prism-No-Disk-Cache
              </Label>
              <p className="text-[11px] text-[var(--fg-muted)]">
                Bypass disk persistence and isolate cache unless explicit salt is set
              </p>
            </div>
            <Switch
              id={`${baseId}-nodisk`}
              label="Enable X-Prism-No-Disk-Cache header"
              checked={params.noDiskCache}
              onCheckedChange={(checked) => onChange({ ...params, noDiskCache: checked })}
            />
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-3">
          <div>
            <Label htmlFor={`${baseId}-thinking`} className="text-[var(--fg-primary)]">
              Enable Thinking
            </Label>
            <p className="text-[11px] text-[var(--fg-muted)]">
              Emit &lt;think&gt; reasoning deltas
            </p>
          </div>
          <Switch
            id={`${baseId}-thinking`}
            label="Enable thinking reasoning output"
            disabled={isAnthropic}
            checked={params.enableThinking}
            onCheckedChange={(checked) => onChange({ ...params, enableThinking: checked })}
          />
        </div>

        <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
          <div className="flex items-center justify-between gap-3">
            <div>
              <Label htmlFor={`${baseId}-tools`} className="text-[var(--fg-primary)]">
                Tools (JSON array)
              </Label>
              <p className="text-[11px] text-[var(--fg-muted)]">Function calling definitions</p>
            </div>
            <Switch
              id={`${baseId}-tools`}
              label="Enable tool definitions JSON"
              checked={params.toolsEnabled}
              onCheckedChange={(checked) => onChange({ ...params, toolsEnabled: checked })}
            />
          </div>
          {params.toolsEnabled ? (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor={`${baseId}-tools-editor`}>Tools Array</Label>
                {toolsValidation && !toolsValidation.ok ? (
                  <Badge variant="double">Invalid Tools</Badge>
                ) : (
                  <Badge variant="solid">
                    Valid ({toolsValidation?.ok ? toolsValidation.openAiTools.length : 0})
                  </Badge>
                )}
              </div>
              <Textarea
                id={`${baseId}-tools-editor`}
                rows={7}
                value={params.toolsJsonText}
                onChange={(e) => onChange({ ...params, toolsJsonText: e.target.value })}
                placeholder='[{"type":"function","function":{"name":"get_weather","parameters":{}}}]'
                className="font-mono text-xs"
              />
              {toolsValidation && !toolsValidation.ok ? (
                <p className="text-[11px] text-[var(--fg-secondary)] break-words">
                  {toolsValidation.error}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>

        <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3">
          <div className="flex items-center justify-between gap-3">
            <div>
              <Label htmlFor={`${baseId}-jsonschema`} className="text-[var(--fg-primary)]">
                JSON Schema Output
              </Label>
              <p className="text-[11px] text-[var(--fg-muted)]">
                {isAnthropic ? "OpenAI mode only" : "Constrained structured grammar"}
              </p>
            </div>
            <Switch
              id={`${baseId}-jsonschema`}
              label="Enable structured JSON Schema output"
              disabled={isAnthropic}
              checked={params.structuredOutputEnabled}
              onCheckedChange={(checked) =>
                onChange({ ...params, structuredOutputEnabled: checked })
              }
            />
          </div>
          {params.structuredOutputEnabled ? (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor={`${baseId}-schema-editor`}>Schema Definition</Label>
                {schemaValidationError ? (
                  <Badge variant="double">Invalid JSON</Badge>
                ) : (
                  <Badge variant="solid">Valid Schema</Badge>
                )}
              </div>
              <Textarea
                id={`${baseId}-schema-editor`}
                rows={7}
                value={params.jsonSchemaText}
                onChange={(e) => onChange({ ...params, jsonSchemaText: e.target.value })}
                className="font-mono text-xs"
              />
              {schemaValidationError ? (
                <p className="text-[11px] text-[var(--fg-secondary)] break-words">
                  {schemaValidationError}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </aside>
  );
}
