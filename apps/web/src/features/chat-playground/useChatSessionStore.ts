import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ChatSessionRecord,
  type ChatSessionStoreState,
  createSessionInStore,
  deleteSessionInStore,
  getActiveSession,
  loadChatSessionStore,
  renameSessionInStore,
  saveChatSessionStore,
  switchSessionInStore,
  updateActiveSession,
} from "./sessionStore.ts";

const STREAM_PERSIST_INTERVAL_MS = 450;

/** Manage persisted multi-session store state with throttled writes during live streaming. */
export function useChatSessionStore(isStreaming: boolean) {
  const [sessionStore, setSessionStore] = useState<ChatSessionStoreState>(() =>
    loadChatSessionStore(),
  );
  const [storageWarning, setStorageWarning] = useState<string | null>(null);

  const latestStoreRef = useRef(sessionStore);
  latestStoreRef.current = sessionStore;
  const lastSavedAtRef = useRef(0);

  const activeSession: ChatSessionRecord = useMemo(
    () => getActiveSession(sessionStore),
    [sessionStore],
  );

  const persistStoreNow = useCallback((state: ChatSessionStoreState) => {
    const result = saveChatSessionStore(state);
    lastSavedAtRef.current = Date.now();
    setStorageWarning(result.warning ?? null);
  }, []);

  useEffect(() => {
    if (!isStreaming) {
      persistStoreNow(sessionStore);
      return;
    }
    const now = Date.now();
    if (now - lastSavedAtRef.current >= STREAM_PERSIST_INTERVAL_MS) {
      persistStoreNow(sessionStore);
      return;
    }
    const timer = window.setTimeout(() => {
      persistStoreNow(latestStoreRef.current);
    }, STREAM_PERSIST_INTERVAL_MS);
    return () => {
      window.clearTimeout(timer);
    };
  }, [isStreaming, persistStoreNow, sessionStore]);

  useEffect(() => {
    return () => {
      saveChatSessionStore(latestStoreRef.current);
    };
  }, []);

  const updateActive = useCallback((updater: (session: ChatSessionRecord) => ChatSessionRecord) => {
    setSessionStore((prev) => updateActiveSession(prev, updater));
  }, []);

  const createSession = useCallback(() => {
    setSessionStore((prev) => createSessionInStore(prev));
  }, []);

  const selectSession = useCallback((sessionId: string) => {
    setSessionStore((prev) => switchSessionInStore(prev, sessionId));
  }, []);

  const renameSession = useCallback((sessionId: string, title: string) => {
    setSessionStore((prev) => renameSessionInStore(prev, sessionId, title));
  }, []);

  const deleteSession = useCallback((sessionId: string) => {
    setSessionStore((prev) => deleteSessionInStore(prev, sessionId));
  }, []);

  const flushStore = useCallback(() => {
    persistStoreNow(latestStoreRef.current);
  }, [persistStoreNow]);

  return {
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
  };
}
