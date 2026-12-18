import { AlertTriangle, Cpu } from "lucide-react";
import { Badge, EmptyState, ErrorRetryBanner, ForbiddenNotice, SkeletonBlock } from "@/shared/ui";
import { ChatComposer } from "./ChatComposer.tsx";
import { ChatEndpointToolBar } from "./ChatEndpointToolBar.tsx";
import { ChatHeaderBar } from "./ChatHeaderBar.tsx";
import { ChatMessageList } from "./ChatMessageList.tsx";
import { ChatParamsDrawer } from "./ChatParamsDrawer.tsx";
import { ChatSessionBar } from "./ChatSessionBar.tsx";
import { useChatPlaygroundController } from "./useChatPlaygroundController.ts";

export interface ChatPlaygroundProps {
  onNavigateModels?: () => void;
}

/** Persistent streaming chat & tool workbench for verifying deployed chat/multimodal models. */
export function ChatPlayground({ onNavigateModels }: ChatPlaygroundProps) {
  const ctrl = useChatPlaygroundController();

  return (
    <section aria-label="Chat Playground" className="flex h-full min-h-0 flex-col overflow-hidden">
      <ChatHeaderBar
        models={ctrl.selectableModels}
        selectedModel={ctrl.selectedModel}
        onSelectModel={ctrl.setSelectedModel}
        onRefreshModels={() => void ctrl.modelsQuery.refetch()}
        isRefreshing={ctrl.modelsQuery.isFetching}
        activeModelState={ctrl.activeModelState}
        apiMode={ctrl.params.apiMode}
        onApiModeChange={ctrl.handleApiModeChange}
        cacheSalt={ctrl.params.cacheSalt}
        noDiskCache={ctrl.params.noDiskCache}
        isStreaming={ctrl.isStreaming}
        canClearSession={ctrl.turns.length > 0 || ctrl.attachments.length > 0 || ctrl.isStreaming}
        onClearSession={ctrl.handleClearSession}
        showParams={ctrl.showParams}
        onToggleParams={() => ctrl.setShowParams((prev) => !prev)}
      />

      <ChatSessionBar
        sessions={ctrl.sessionStore.sessions}
        activeSession={ctrl.activeSession}
        isStreaming={ctrl.isStreaming}
        storageWarning={ctrl.storageWarning}
        onSelectSession={ctrl.handleSelectSession}
        onCreateSession={ctrl.handleCreateSession}
        onRenameSession={ctrl.handleRenameSession}
        onDeleteSession={ctrl.handleDeleteSession}
        onExportSession={ctrl.handleExportSession}
      />

      <ChatEndpointToolBar
        effectiveEndpoint={ctrl.effectiveEndpoint}
        onSelectEndpoint={ctrl.handleEndpointSelect}
        effectiveToolChoice={ctrl.effectiveToolChoice}
        onSelectToolChoice={ctrl.handleSelectToolChoice}
        availableToolNames={ctrl.availableToolNames}
        toolsEnabled={ctrl.params.toolsEnabled}
        onEnableTools={() => ctrl.updateParams({ ...ctrl.params, toolsEnabled: true })}
        isStreaming={ctrl.isStreaming}
      />

      {ctrl.hasLegacyTaskFallback ? (
        <div
          role="status"
          className="flex shrink-0 flex-wrap items-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--status-warning-bg)] px-4 py-1.5 text-xs text-[var(--status-warning-fg)] sm:px-6"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <Badge variant="double">Task Metadata Missing</Badge>
          <span>
            Server returned models without <code>task</code> classification; displaying unclassified
            models in compatibility fallback mode.
          </span>
        </div>
      ) : null}

      {ctrl.modelsQuery.isPending ? (
        <div className="p-6 space-y-4">
          <SkeletonBlock className="h-8 w-64" />
          <SkeletonBlock lines={5} />
        </div>
      ) : ctrl.modelsErr ? (
        <div className="p-6">
          {ctrl.modelsErr.status === 401 || ctrl.modelsErr.status === 403 ? (
            <ForbiddenNotice
              title="Authentication Required"
              reason={ctrl.modelsErr.message || "Provide a valid API key in Deploy & Settings."}
            />
          ) : (
            <ErrorRetryBanner
              title="Models Endpoint Unavailable"
              errorCode={ctrl.modelsErr.code}
              message={ctrl.modelsErr.message}
              onRetry={() => void ctrl.modelsQuery.refetch()}
              retrying={ctrl.modelsQuery.isFetching}
            />
          )}
        </div>
      ) : ctrl.selectableModels.length === 0 ? (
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
              turns={ctrl.turns}
              isStreaming={ctrl.isStreaming}
              isAborting={ctrl.isAborting}
              selectedModel={ctrl.selectedModel}
              onSelectStarterPrompt={(prompt) => void ctrl.handleSend(prompt)}
              onStopStreaming={ctrl.handleStopStreaming}
              onEditAndResend={(turnId, nextText) =>
                void ctrl.handleEditAndResend(turnId, nextText)
              }
              onSubmitToolResults={(results) => void ctrl.handleSubmitToolResults(results)}
            />

            <ChatComposer
              draft={ctrl.draft}
              onDraftChange={ctrl.setDraft}
              attachments={ctrl.attachments}
              onAddAttachments={(next) => ctrl.setAttachments((prev) => [...prev, ...next])}
              onRemoveAttachment={(id) =>
                ctrl.setAttachments((prev) => prev.filter((item) => item.id !== id))
              }
              composerError={ctrl.composerError}
              onComposerError={ctrl.setComposerError}
              showNonMultimodalWarning={ctrl.showNonMultimodalWarning}
              activeModelTask={ctrl.activeModelTask}
              isStreaming={ctrl.isStreaming}
              isAborting={ctrl.isAborting}
              onSend={() => void ctrl.handleSend()}
              onStopStreaming={ctrl.handleStopStreaming}
            />
          </div>

          {ctrl.showParams ? (
            <ChatParamsDrawer
              params={ctrl.params}
              onChange={ctrl.updateParams}
              endpointBase={ctrl.endpointBase}
              modelId={ctrl.selectedModel}
              samplePrompt={ctrl.draft}
            />
          ) : null}
        </div>
      )}
    </section>
  );
}
