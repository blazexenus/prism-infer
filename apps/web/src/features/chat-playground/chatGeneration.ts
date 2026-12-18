import type { Dispatch, MutableRefObject, SetStateAction } from "react";
import type { PlatformTransport } from "@/shared/platform";
import { streamChatTurn } from "./chatStream.ts";
import {
  buildEndpointPayload,
  type ChatEndpointMode,
  streamResponsesTurn,
  type ToolChoiceSelection,
} from "./responsesProtocol.ts";
import { type ChatSessionStoreState, maybeDeriveSessionTitle } from "./sessionStore.ts";
import { type ChatAttachment, type ChatParams, type ChatTurn, createTurnId } from "./types.ts";

export interface GenerationOptions {
  baseTurns: readonly ChatTurn[];
  userTurnToAppend?: ChatTurn;
  toolTurnsToAppend?: readonly ChatTurn[];
  userTextForPayload: string;
  attachmentsForPayload: readonly ChatAttachment[];
  titleHint?: string;
}

export interface RunChatGenerationContext {
  options: GenerationOptions;
  isStreaming: boolean;
  selectedModel: string;
  activeSessionId: string;
  params: ChatParams;
  effectiveEndpoint: ChatEndpointMode;
  effectiveToolChoice: ToolChoiceSelection;
  transport: PlatformTransport;
  remoteBaseUrl: string;
  abortControllerRef: MutableRefObject<AbortController | null>;
  setComposerError: Dispatch<SetStateAction<string | null>>;
  setSessionStore: Dispatch<SetStateAction<ChatSessionStoreState>>;
  setIsStreaming: Dispatch<SetStateAction<boolean>>;
  setIsAborting: Dispatch<SetStateAction<boolean>>;
  flushStore: () => void;
}

/** Builds endpoint payload, appends assistant turn placeholder, and streams deltas into session state. */
export async function runChatGeneration(ctx: RunChatGenerationContext): Promise<void> {
  const {
    options,
    isStreaming,
    selectedModel,
    activeSessionId,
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
  } = ctx;

  if (isStreaming) {
    return;
  }
  if (!selectedModel) {
    setComposerError("Select a ready or on-demand model before sending a request.");
    return;
  }

  const built = buildEndpointPayload(
    {
      modelId: selectedModel,
      history: options.baseTurns,
      userText: options.userTextForPayload,
      attachments: options.attachmentsForPayload,
      params,
    },
    effectiveEndpoint,
    effectiveToolChoice,
  );
  if (!built.ok) {
    setComposerError(built.error);
    return;
  }

  setComposerError(null);
  const assistantTurnId = createTurnId("assistant");
  const assistantTurn: ChatTurn = {
    id: assistantTurnId,
    role: "assistant",
    text: "",
    reasoning: "",
    attachments: [],
  };
  const appendedTurns: ChatTurn[] = [
    ...(options.userTurnToAppend ? [options.userTurnToAppend] : []),
    ...(options.toolTurnsToAppend ?? []),
    assistantTurn,
  ];

  setSessionStore((prev) => ({
    ...prev,
    sessions: prev.sessions.map((s) =>
      s.id === activeSessionId
        ? {
            ...s,
            title: options.titleHint
              ? maybeDeriveSessionTitle(s.title, options.titleHint)
              : s.title,
            turns: [...options.baseTurns, ...appendedTurns],
            updatedAt: Date.now(),
          }
        : s,
    ),
  }));

  setIsStreaming(true);
  setIsAborting(false);

  const controller = new AbortController();
  abortControllerRef.current = controller;

  const handlePatch = (patch: Partial<ChatTurn>) => {
    setSessionStore((prev) => ({
      ...prev,
      sessions: prev.sessions.map((sess) =>
        sess.id !== activeSessionId
          ? sess
          : {
              ...sess,
              updatedAt: Date.now(),
              turns: sess.turns.map((item) =>
                item.id === assistantTurnId ? { ...item, ...patch } : item,
              ),
            },
      ),
    }));
  };

  try {
    if (effectiveEndpoint === "responses") {
      await streamResponsesTurn({
        transport,
        remoteBaseUrl,
        payload: built.payload,
        cacheSalt: params.cacheSalt,
        noDiskCache: params.noDiskCache,
        signal: controller.signal,
        onUpdate: handlePatch,
      });
    } else {
      await streamChatTurn({
        transport,
        remoteBaseUrl,
        apiMode: params.apiMode,
        payload: built.payload,
        cacheSalt: params.cacheSalt,
        noDiskCache: params.noDiskCache,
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
    flushStore();
  }
}
