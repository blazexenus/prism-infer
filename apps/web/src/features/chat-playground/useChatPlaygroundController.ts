import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CHAT_TASK_KINDS, filterModelListItems, hasLegacyUntypedModels } from "@/entities/model";
import { parseSdkError, triggerTextFileDownload } from "@/shared/api";
import { useStudio } from "@/shared/platform";
import type { ToolResultSubmission } from "./ChatToolCallsCard.tsx";
import { type GenerationOptions, runChatGeneration } from "./chatGeneration.ts";
import {
  type ChatEndpointMode,
  extractAvailableToolNames,
  normalizeToolChoiceSelection,
  type ToolChoiceSelection,
} from "./responsesProtocol.ts";
import {
  buildSessionExportFilename,
  exportSessionToJson,
  exportSessionToMarkdown,
} from "./sessionStore.ts";
import {
  type ChatApiMode,
  type ChatAttachment,
  type ChatParams,
  type ChatTurn,
  createTurnId,
} from "./types.ts";
import { useChatSessionStore } from "./useChatSessionStore.ts";

const DEFAULT_LOCAL_HOST = "127.0.0.1";
const DEFAULT_BIND_PORT = "18100";

/** Stateful controller managing models query, session CRUD, and SSE/Responses streaming for `ChatPlayground`. */
export function useChatPlaygroundController() {
  const { sdkClient, transport, connectionMode, remoteBaseUrl, desktopState } = useStudio();
  const abortControllerRef = useRef<AbortController | null>(null);

  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [showParams, setShowParams] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isAborting, setIsAborting] = useState(false);
  const [composerError, setComposerError] = useState<string | null>(null);

  const {
    sessionStore,
    setSessionStore,
    activeSession,
    storageWarning,
    updateActive,
    createSession,
    selectSession,
    renameSession,
    deleteSession,
    flushStore,
  } = useChatSessionStore(isStreaming);

  const selectedModel = activeSession.modelId;
  const params = activeSession.params;
  const turns = activeSession.turns;
  const openAiEndpoint = activeSession.openAiEndpoint;
  const toolChoiceSelection = activeSession.toolChoiceSelection;

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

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

  const modelsQuery = useQuery({
    queryKey: ["v1-models", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/models");
      if (error || !data) {
        const parsed = parseSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data;
    },
    refetchInterval: 10_000,
  });

  const selectableModels = useMemo(
    () => filterModelListItems(modelsQuery.data?.data ?? [], CHAT_TASK_KINDS),
    [modelsQuery.data?.data],
  );

  const hasLegacyTaskFallback = useMemo(
    () => hasLegacyUntypedModels(selectableModels),
    [selectableModels],
  );

  const setSelectedModel = useCallback(
    (modelId: string) => {
      updateActive((s) => (s.modelId === modelId ? s : { ...s, modelId }));
    },
    [updateActive],
  );

  useEffect(() => {
    if (!modelsQuery.data) {
      return;
    }
    if (selectableModels.length === 0) {
      if (selectedModel !== "") {
        setSelectedModel("");
      }
      return;
    }
    const stillValid = selectableModels.some((m) => m.id === selectedModel);
    if (!stillValid) {
      setSelectedModel(selectableModels[0]?.id ?? "");
    }
  }, [modelsQuery.data, selectableModels, selectedModel, setSelectedModel]);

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

  const updateParams = useCallback(
    (nextParams: ChatParams) => {
      updateActive((s) => ({ ...s, params: nextParams }));
    },
    [updateActive],
  );

  const resetComposer = () => {
    setDraft("");
    setAttachments([]);
    setComposerError(null);
  };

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
    setAttachments([]);
    setComposerError(null);
    updateActive((s) => ({ ...s, turns: [] }));
  };

  const handleCreateSession = () => {
    if (isStreaming) {
      return;
    }
    resetComposer();
    createSession();
  };

  const handleSelectSession = (sessionId: string) => {
    if (isStreaming) {
      return;
    }
    resetComposer();
    selectSession(sessionId);
  };

  const handleRenameSession = (sessionId: string, nextTitle: string) => {
    renameSession(sessionId, nextTitle);
  };

  const handleDeleteSession = (sessionId: string) => {
    if (isStreaming) {
      return;
    }
    resetComposer();
    deleteSession(sessionId);
  };

  const handleExportSession = (format: "md" | "json") => {
    const filename = buildSessionExportFilename(activeSession, format);
    const content =
      format === "md" ? exportSessionToMarkdown(activeSession) : exportSessionToJson(activeSession);
    const mimeType =
      format === "md" ? "text/markdown;charset=utf-8" : "application/json;charset=utf-8";
    if (!triggerTextFileDownload(filename, content, mimeType)) {
      setComposerError("File download API is unavailable in this environment.");
    }
  };

  const handleApiModeChange = (mode: ChatApiMode) => {
    if (isStreaming || params.apiMode === mode) {
      return;
    }
    setComposerError(null);
    updateParams({ ...params, apiMode: mode });
  };

  const handleEndpointSelect = (endpoint: ChatEndpointMode) => {
    if (isStreaming || effectiveEndpoint === endpoint) {
      return;
    }
    setComposerError(null);
    if (endpoint === "anthropic") {
      updateParams({ ...params, apiMode: "anthropic" });
      return;
    }
    updateActive((s) => ({
      ...s,
      openAiEndpoint: endpoint,
      params: s.params.apiMode === "openai" ? s.params : { ...s.params, apiMode: "openai" },
    }));
  };

  const handleSelectToolChoice = (selection: ToolChoiceSelection) => {
    updateActive((s) => ({ ...s, toolChoiceSelection: selection }));
  };

  const executeGeneration = (options: GenerationOptions) =>
    runChatGeneration({
      options,
      isStreaming,
      selectedModel,
      activeSessionId: activeSession.id,
      params,
      effectiveEndpoint,
      effectiveToolChoice,
      transport,
      remoteBaseUrl,
      abortControllerRef,
      setComposerError,
      setSessionStore,
      setIsStreaming,
      setIsAborting,
      flushStore,
    });

  const handleSend = async (overridePrompt?: string) => {
    const promptText = (overridePrompt ?? draft).trim();
    if ((!promptText && attachments.length === 0) || isStreaming) {
      return;
    }
    const currentAttachments = overridePrompt ? [] : [...attachments];
    if (!overridePrompt) {
      setDraft("");
      setAttachments([]);
    }
    const userTurn: ChatTurn = {
      id: createTurnId("user"),
      role: "user",
      text: promptText,
      reasoning: "",
      attachments: currentAttachments,
    };
    await executeGeneration({
      baseTurns: turns,
      userTurnToAppend: userTurn,
      userTextForPayload: promptText,
      attachmentsForPayload: currentAttachments,
      titleHint: promptText,
    });
  };

  const handleEditAndResend = async (turnId: string, nextText: string) => {
    if (isStreaming) {
      return;
    }
    const targetIdx = turns.findIndex((t) => t.id === turnId && t.role === "user");
    const targetTurn = targetIdx === -1 ? undefined : turns[targetIdx];
    if (!targetTurn) {
      return;
    }
    const trimmedText = nextText.trim();
    if (!trimmedText && targetTurn.attachments.length === 0) {
      setComposerError("Edited message cannot be empty without attachments.");
      return;
    }
    await executeGeneration({
      baseTurns: turns.slice(0, targetIdx),
      userTurnToAppend: { ...targetTurn, text: trimmedText },
      userTextForPayload: trimmedText,
      attachmentsForPayload: targetTurn.attachments,
    });
  };

  const handleSubmitToolResults = async (results: readonly ToolResultSubmission[]) => {
    if (isStreaming || results.length === 0) {
      return;
    }
    const toolTurns: ChatTurn[] = results.map((res) => ({
      id: createTurnId("tool"),
      role: "tool",
      text: res.content,
      reasoning: "",
      attachments: [],
      toolCallId: res.toolCallId,
      toolName: res.toolName,
    }));
    await executeGeneration({
      baseTurns: [...turns, ...toolTurns],
      toolTurnsToAppend: toolTurns,
      userTextForPayload: "",
      attachmentsForPayload: [],
    });
  };

  const modelsErr = modelsQuery.error as (Error & { status?: number; code?: string }) | null;
  const activeModelState = selectableModels.find((m) => m.id === selectedModel) ?? null;
  const activeModelTask = activeModelState?.task ?? null;
  const showNonMultimodalWarning =
    attachments.length > 0 && activeModelTask !== null && activeModelTask !== "chat_multimodal";

  return {
    draft,
    setDraft,
    attachments,
    setAttachments,
    showParams,
    setShowParams,
    isStreaming,
    isAborting,
    composerError,
    setComposerError,
    sessionStore,
    activeSession,
    storageWarning,
    selectedModel,
    setSelectedModel,
    params,
    turns,
    effectiveEndpoint,
    availableToolNames,
    effectiveToolChoice,
    modelsQuery,
    modelsErr,
    selectableModels,
    hasLegacyTaskFallback,
    activeModelState,
    activeModelTask,
    showNonMultimodalWarning,
    endpointBase,
    updateParams,
    handleStopStreaming,
    handleClearSession,
    handleCreateSession,
    handleSelectSession,
    handleRenameSession,
    handleDeleteSession,
    handleExportSession,
    handleApiModeChange,
    handleEndpointSelect,
    handleSelectToolChoice,
    handleSend,
    handleEditAndResend,
    handleSubmitToolResults,
  };
}
