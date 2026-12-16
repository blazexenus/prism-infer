import { useQuery } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { CHAT_TASK_KINDS, filterSelectableModels } from "@/entities/model";
import { useStudio } from "@/shared/platform";
import { EmptyState, ErrorRetryBanner, ForbiddenNotice, SkeletonBlock } from "@/shared/ui";
import { ChatComposer } from "./ChatComposer.tsx";
import { ChatEndpointToolBar } from "./ChatEndpointToolBar.tsx";
import { ChatHeaderBar } from "./ChatHeaderBar.tsx";
import { ChatMessageList } from "./ChatMessageList.tsx";
import { ChatParamsDrawer } from "./ChatParamsDrawer.tsx";
import { buildAnthropicMessagesPayload, buildOpenAiChatPayload } from "./chatProtocol.ts";
import { streamChatTurn } from "./chatStream.ts";
import {
  attachToolChoiceToPayload,
  buildResponsesApiPayload,
  type ChatEndpointMode,
  extractAvailableToolNames,
  normalizeToolChoiceSelection,
  streamResponsesTurn,
  type ToolChoiceSelection,
} from "./responsesProtocol.ts";
import {
  type ChatApiMode,
  type ChatAttachment,
  type ChatParams,
  type ChatTurn,
  createTurnId,
  DEFAULT_CHAT_PARAMS,
} from "./types.ts";

export interface ChatPlaygroundProps {
  onNavigateModels?: () => void;
}

const DEFAULT_LOCAL_HOST = "127.0.0.1";
const DEFAULT_BIND_PORT = "18100";

/** Ephemeral streaming chat playground for verifying deployed chat/multimodal models. */
export function ChatPlayground({ onNavigateModels }: ChatPlaygroundProps) {
  const { sdkClient, transport, connectionMode, remoteBaseUrl, desktopState } = useStudio();
  const abortControllerRef = useRef<AbortController | null>(null);

  const [selectedModel, setSelectedModel] = useState("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [params, setParams] = useState<ChatParams>(DEFAULT_CHAT_PARAMS);
  const [openAiEndpoint, setOpenAiEndpoint] = useState<"chat_completions" | "responses">(
    "chat_completions",
  );
  const [toolChoiceSelection, setToolChoiceSelection] = useState<ToolChoiceSelection>("auto");
  const [showParams, setShowParams] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isAborting, setIsAborting] = useState(false);
  const [composerError, setComposerError] = useState<string | null>(null);

  const effectiveEndpoint: ChatEndpointMode =
    params.apiMode === "anthropic" ? "anthropic" : openAiEndpoint;

  const availableToolNames = useMemo(
    () => extractAvailableToolNames(params.toolsJsonText, effectiveEndpoint),
    [effectiveEndpoint, params.toolsJsonText],
  );

  const effectiveToolChoice = useMemo(
    () => normalizeToolChoiceSelection(toolChoiceSelection, availableToolNames),
    [availableToolNames, toolChoiceSelection],
  );

  const runtimeQuery = useQuery({
    queryKey: ["studio-runtime", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/runtime");
      if (error || !data) {
        const status = response?.status ?? 500;
        const message =
          error && typeof error === "object" && "error" in error
            ? error.error.message
            : `Failed to query runtime (${status})`;
        const code =
          error && typeof error === "object" && "error" in error
            ? (error.error.code ?? `HTTP_${status}`)
            : `HTTP_${status}`;
        throw Object.assign(new Error(message), { status, code });
      }
      return data;
    },
    refetchInterval: 10_000,
  });

  const selectableModels = useMemo(
    () =>
      filterSelectableModels(
        runtimeQuery.data?.models ?? [],
        runtimeQuery.data?.loaded_specs ?? [],
        CHAT_TASK_KINDS,
      ),
    [runtimeQuery.data?.loaded_specs, runtimeQuery.data?.models],
  );

  useEffect(() => {
    if (selectableModels.length === 0) {
      if (selectedModel !== "") {
        setSelectedModel("");
      }
      return;
    }
    const stillValid = selectableModels.some((m) => m.model_id === selectedModel);
    if (!stillValid) {
      setSelectedModel(selectableModels[0]?.model_id ?? "");
    }
  }, [selectableModels, selectedModel]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const endpointBase = useMemo(() => {
    if (connectionMode === "remote_daemon" && remoteBaseUrl) {
      return remoteBaseUrl;
    }
    if (desktopState?.local_http_bridge.listen_addr) {
      return `http://${desktopState.local_http_bridge.listen_addr}`;
    }
    if (typeof window !== "undefined" && window.location?.origin) {
      return window.location.origin;
    }
    return `http://${DEFAULT_LOCAL_HOST}:${DEFAULT_BIND_PORT}`;
  }, [connectionMode, desktopState?.local_http_bridge.listen_addr, remoteBaseUrl]);

  const handleStopStreaming = () => {
    if (isAborting) {
      return;
    }
    setIsAborting(true);
    abortControllerRef.current?.abort();
  };

  const handleClearSession = () => {
    abortControllerRef.current?.abort();
    setIsAborting(false);
    setIsStreaming(false);
    setTurns([]);
    setAttachments([]);
    setComposerError(null);
  };

  const handleApiModeChange = (mode: ChatApiMode) => {
    if (isStreaming || params.apiMode === mode) {
      return;
    }
    setComposerError(null);
    setParams((prev) => ({ ...prev, apiMode: mode }));
  };

  const handleEndpointSelect = (endpoint: ChatEndpointMode) => {
    if (isStreaming || effectiveEndpoint === endpoint) {
      return;
    }
    setComposerError(null);
    if (endpoint === "anthropic") {
      setParams((prev) => ({ ...prev, apiMode: "anthropic" }));
      return;
    }
    setOpenAiEndpoint(endpoint);
    setParams((prev) => (prev.apiMode === "openai" ? prev : { ...prev, apiMode: "openai" }));
  };

  const handleSend = async (overridePrompt?: string) => {
    const promptText = (overridePrompt ?? draft).trim();
    if ((!promptText && attachments.length === 0) || isStreaming) {
      return;
    }
    if (!selectedModel) {
      setComposerError("Select a ready or on-demand model before sending a test request.");
      return;
    }

    const payloadInput = {
      modelId: selectedModel,
      history: turns,
      userText: promptText,
      attachments,
      params,
    };

    const built = (() => {
      if (effectiveEndpoint === "responses") {
        return buildResponsesApiPayload(payloadInput, effectiveToolChoice);
      }
      const baseBuilt =
        effectiveEndpoint === "anthropic"
          ? buildAnthropicMessagesPayload(payloadInput)
          : buildOpenAiChatPayload(payloadInput);
      if (!baseBuilt.ok) {
        return baseBuilt;
      }
      return attachToolChoiceToPayload(baseBuilt.payload, {
        toolsEnabled: params.toolsEnabled,
        structuredOutputEnabled: params.structuredOutputEnabled,
        endpoint: effectiveEndpoint,
        toolChoice: effectiveToolChoice,
      });
    })();

    if (!built.ok) {
      setComposerError(built.error);
      return;
    }

    setComposerError(null);
    if (!overridePrompt) {
      setDraft("");
    }
    const currentAttachments = [...attachments];
    setAttachments([]);

    const userTurn: ChatTurn = {
      id: createTurnId("user"),
      role: "user",
      text: promptText,
      reasoning: "",
      attachments: currentAttachments,
    };
    const assistantTurnId = createTurnId("assistant");
    const assistantTurn: ChatTurn = {
      id: assistantTurnId,
      role: "assistant",
      text: "",
      reasoning: "",
      attachments: [],
    };

    setTurns((prev) => [...prev, userTurn, assistantTurn]);
    setIsStreaming(true);
    setIsAborting(false);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    const handlePatch = (patch: Partial<ChatTurn>) => {
      setTurns((prev) =>
        prev.map((item) => (item.id === assistantTurnId ? { ...item, ...patch } : item)),
      );
    };

    try {
      if (effectiveEndpoint === "responses") {
        await streamResponsesTurn({
          transport,
          remoteBaseUrl,
          payload: built.payload,
          signal: controller.signal,
          onUpdate: handlePatch,
        });
      } else {
        await streamChatTurn({
          transport,
          remoteBaseUrl,
          apiMode: params.apiMode,
          payload: built.payload,
          signal: controller.signal,
          onUpdate: handlePatch,
        });
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsAborting(false);
      setIsStreaming(false);
    }
  };

  const runtimeErr = runtimeQuery.error as (Error & { status?: number; code?: string }) | null;
  const activeModelState = selectableModels.find((m) => m.model_id === selectedModel) ?? null;
  const activeModelTask =
    runtimeQuery.data?.loaded_specs.find((spec) => spec.id === selectedModel)?.task ?? null;
  const showNonMultimodalWarning =
    attachments.length > 0 && activeModelTask !== null && activeModelTask !== "chat_multimodal";

  return (
    <section aria-label="Chat Playground" className="flex h-full min-h-0 flex-col overflow-hidden">
      <ChatHeaderBar
        models={selectableModels}
        selectedModel={selectedModel}
        onSelectModel={setSelectedModel}
        onRefreshModels={() => void runtimeQuery.refetch()}
        isRefreshing={runtimeQuery.isFetching}
        activeModelState={activeModelState}
        apiMode={params.apiMode}
        onApiModeChange={handleApiModeChange}
        isStreaming={isStreaming}
        canClearSession={turns.length > 0 || attachments.length > 0 || isStreaming}
        onClearSession={handleClearSession}
        showParams={showParams}
        onToggleParams={() => setShowParams((prev) => !prev)}
      />

      <ChatEndpointToolBar
        effectiveEndpoint={effectiveEndpoint}
        onSelectEndpoint={handleEndpointSelect}
        effectiveToolChoice={effectiveToolChoice}
        onSelectToolChoice={setToolChoiceSelection}
        availableToolNames={availableToolNames}
        toolsEnabled={params.toolsEnabled}
        onEnableTools={() => setParams((prev) => ({ ...prev, toolsEnabled: true }))}
        isStreaming={isStreaming}
      />

      {runtimeQuery.isPending ? (
        <div className="p-6 space-y-4">
          <SkeletonBlock className="h-8 w-64" />
          <SkeletonBlock lines={5} />
        </div>
      ) : runtimeErr ? (
        <div className="p-6">
          {runtimeErr.status === 401 || runtimeErr.status === 403 ? (
            <ForbiddenNotice
              title="Authentication Required"
              reason={runtimeErr.message || "Provide a valid API key in Deploy & Settings."}
            />
          ) : (
            <ErrorRetryBanner
              title="Runtime Unavailable"
              errorCode={runtimeErr.code}
              message={runtimeErr.message}
              onRetry={() => void runtimeQuery.refetch()}
              retrying={runtimeQuery.isFetching}
            />
          )}
        </div>
      ) : selectableModels.length === 0 ? (
        <div className="flex flex-1 items-center justify-center p-6">
          <EmptyState
            className="max-w-lg w-full"
            icon={<Cpu className="h-6 w-6 stroke-[1.5]" />}
            title="No Available Chat Models"
            description="Deploy a chat or multimodal model (always-resident or on-demand) in Model Deployment before running live SSE streaming tests."
            actionLabel={onNavigateModels ? "Go to Model Deployment" : undefined}
            onAction={onNavigateModels}
          />
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
          <div className="flex min-h-0 flex-1 flex-col">
            <ChatMessageList
              turns={turns}
              isStreaming={isStreaming}
              isAborting={isAborting}
              selectedModel={selectedModel}
              onSelectStarterPrompt={(prompt) => void handleSend(prompt)}
              onStopStreaming={handleStopStreaming}
            />

            <ChatComposer
              draft={draft}
              onDraftChange={setDraft}
              attachments={attachments}
              onAddAttachments={(next) => setAttachments((prev) => [...prev, ...next])}
              onRemoveAttachment={(id) =>
                setAttachments((prev) => prev.filter((item) => item.id !== id))
              }
              composerError={composerError}
              onComposerError={setComposerError}
              showNonMultimodalWarning={showNonMultimodalWarning}
              activeModelTask={activeModelTask}
              isStreaming={isStreaming}
              isAborting={isAborting}
              onSend={() => void handleSend()}
              onStopStreaming={handleStopStreaming}
            />
          </div>

          {showParams ? (
            <ChatParamsDrawer
              params={params}
              onChange={setParams}
              endpointBase={endpointBase}
              modelId={selectedModel}
              samplePrompt={draft}
            />
          ) : null}
        </div>
      )}
    </section>
  );
}
