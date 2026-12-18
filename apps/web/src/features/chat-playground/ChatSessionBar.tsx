import { Check, Download, FileCode2, Pencil, Plus, Trash2, X } from "lucide-react";
import { useId, useState } from "react";
import { Badge, Button, Input, Label, Select } from "@/shared/ui";
import type { ChatSessionRecord } from "./sessionStore.ts";

export interface ChatSessionBarProps {
  sessions: readonly ChatSessionRecord[];
  activeSession: ChatSessionRecord;
  isStreaming: boolean;
  storageWarning: string | null;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onRenameSession: (sessionId: string, nextTitle: string) => void;
  onDeleteSession: (sessionId: string) => void;
  onExportSession: (format: "md" | "json") => void;
}

/** Monochrome multi-session management, rename, delete, and Markdown/JSON export toolbar. */
export function ChatSessionBar({
  sessions,
  activeSession,
  isStreaming,
  storageWarning,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onDeleteSession,
  onExportSession,
}: ChatSessionBarProps) {
  const sessionSelectId = useId();
  const renameInputId = useId();
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");

  const startRename = () => {
    setTitleDraft(activeSession.title);
    setEditingTitle(true);
  };

  const commitRename = () => {
    const trimmed = titleDraft.trim();
    if (trimmed) {
      onRenameSession(activeSession.id, trimmed);
    }
    setEditingTitle(false);
  };

  return (
    <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--surface-canvas)] px-4 py-2 sm:px-6">
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
          Session
        </span>

        {editingTitle ? (
          <div className="flex items-center gap-1.5">
            <Label htmlFor={renameInputId} className="sr-only">
              Rename Session
            </Label>
            <Input
              id={renameInputId}
              value={titleDraft}
              onChange={(e) => setTitleDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitRename();
                } else if (e.key === "Escape") {
                  setEditingTitle(false);
                }
              }}
              className="h-7 w-48 font-mono text-xs"
              placeholder="Session title..."
            />
            <Button
              variant="primary"
              size="sm"
              className="h-7 px-2"
              onClick={commitRename}
              aria-label="Save session title"
              leftIcon={<Check className="h-3 w-3" aria-hidden="true" />}
            >
              Save
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-1.5"
              onClick={() => setEditingTitle(false)}
              aria-label="Cancel rename"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-1.5">
            <Label htmlFor={sessionSelectId} className="sr-only">
              Active Session
            </Label>
            <Select
              id={sessionSelectId}
              aria-label="Active session"
              value={activeSession.id}
              disabled={isStreaming}
              onChange={(e) => onSelectSession(e.target.value)}
              className="h-7 w-auto min-w-[190px] max-w-[280px] py-0 font-mono text-xs"
            >
              {sessions.map((session) => (
                <option key={session.id} value={session.id}>
                  {`${session.title} (${session.turns.length})`}
                </option>
              ))}
            </Select>

            <Button
              variant="secondary"
              size="sm"
              className="h-7 px-2"
              disabled={isStreaming}
              onClick={onCreateSession}
              leftIcon={<Plus className="h-3 w-3" aria-hidden="true" />}
            >
              New
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-2"
              disabled={isStreaming}
              onClick={startRename}
              aria-label="Rename active session"
              leftIcon={<Pencil className="h-3 w-3" aria-hidden="true" />}
            >
              Rename
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-2"
              disabled={isStreaming}
              onClick={() => onDeleteSession(activeSession.id)}
              aria-label="Delete active session"
              leftIcon={<Trash2 className="h-3 w-3" aria-hidden="true" />}
            >
              Delete
            </Button>
          </div>
        )}

        {storageWarning ? (
          <Badge variant="double" title={storageWarning}>
            Storage Quota Trimmed
          </Badge>
        ) : null}
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <Button
          variant="secondary"
          size="sm"
          className="h-7 px-2 text-[11px]"
          onClick={() => onExportSession("md")}
          leftIcon={<Download className="h-3 w-3" aria-hidden="true" />}
        >
          Export MD
        </Button>
        <Button
          variant="secondary"
          size="sm"
          className="h-7 px-2 text-[11px]"
          onClick={() => onExportSession("json")}
          leftIcon={<FileCode2 className="h-3 w-3" aria-hidden="true" />}
        >
          Export JSON
        </Button>
      </div>
    </div>
  );
}
