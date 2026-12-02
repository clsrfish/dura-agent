import {
  AlertTriangle,
  ArrowLeft,
  ArrowUp,
  Bell,
  Eye,
  Play,
  Sparkles,
  Wrench,
} from "lucide-react";
import { type FormEvent, type KeyboardEvent, useEffect, useMemo, useRef } from "react";
import { formatRequestDescriptor } from "../api/client";
import type { EphemeralDisplayEntry, HistoryItem } from "../api/types";
import { isObject, isString } from "../api/validators";
import { buildConversationItems } from "../state/conversation";
import {
  findOwningForegroundSessionId,
  getSessionTitle,
  isBackgroundSession,
} from "../state/sessionTree";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";
import { InquiryPanel } from "./InquiryPanel";
import { InspectorDrawer } from "./InspectorDrawer";
import { MarkdownContent } from "./MarkdownContent";
import { ToolCallRow } from "./ToolCallRow";

interface WorkspaceProps {
  state: WebClientViewState;
  store: WebClientStore;
  inspectorOpen: boolean;
  onOpenInspector: () => void;
  onCloseInspector: () => void;
  onSelectSession: (sessionId: string) => void;
}

function summarizeHistoryItem(item: HistoryItem): { type: string; eventId: string } {
  const record =
    item.event.version === 1 && isObject(item.event.record) ? item.event.record : null;
  const fields = record && isObject(record.fields) ? record.fields : null;
  return {
    type: record && isString(record.type) ? record.type : "Unrecognized event",
    eventId: fields && isString(fields.event_id) ? fields.event_id : "No event identity",
  };
}

export function Workspace({
  state,
  store,
  inspectorOpen,
  onOpenInspector,
  onCloseInspector,
  onSelectSession,
}: WorkspaceProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const input = state.input;
  const inputLocked = Boolean(input?.attempt && input.attempt.state !== "accepted");
  const inputAttempt = input?.attempt ?? null;
  const inputAttemptState = inputAttempt?.uncertain ? "unknown" : inputAttempt?.state ?? "";
  const showInputRetry = Boolean(
    inputAttempt && (inputAttempt.state === "unknown" || inputAttempt.state === "rejected"),
  );

  const conversationItems = useMemo(
    () => buildConversationItems(state.history, state.snapshot),
    [state.history, state.snapshot],
  );

  const toolProgressByCallId = useMemo(() => {
    const map = new Map<string, EphemeralDisplayEntry>();
    for (const entry of state.ephemeral) {
      if (entry.kind === "tool_progress") {
        map.set(entry.call_id, entry);
      }
    }
    return map;
  }, [state.ephemeral]);

  const sessionTitle =
    state.snapshot?.metadata &&
    isString(state.snapshot.metadata.title) &&
    state.snapshot.metadata.title.trim()
      ? state.snapshot.metadata.title.trim()
      : null;

  const activeSummary = useMemo(() => {
    if (state.sessionId === null) return null;
    const found = state.sessions.find((item) => item.session_id === state.sessionId);
    if (found) {
      return state.snapshot?.metadata ? { ...found, metadata: state.snapshot.metadata } : found;
    }
    return state.snapshot
      ? { session_id: state.snapshot.session_id, metadata: state.snapshot.metadata }
      : null;
  }, [state.sessionId, state.sessions, state.snapshot]);

  const activeIsBg = activeSummary ? isBackgroundSession(activeSummary) : false;
  const owningForegroundId = useMemo(() => {
    if (!activeIsBg || state.sessionId === null) return null;
    return findOwningForegroundSessionId(state.sessionId, state.sessions);
  }, [activeIsBg, state.sessionId, state.sessions]);
  const owningForegroundTitle = useMemo(() => {
    if (!owningForegroundId) return null;
    const owner = state.sessions.find((item) => item.session_id === owningForegroundId);
    return owner ? getSessionTitle(owner.metadata) : null;
  }, [owningForegroundId, state.sessions]);

  // Gently follow live streaming / new messages when already near the bottom.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom < 140) {
      el.scrollTop = el.scrollHeight;
    }
  }, [conversationItems.length, state.ephemeral]);

  const handleMessageSubmit = (event: FormEvent) => {
    event.preventDefault();
    store.submitNewInput("send");
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // IME-safe guard: never submit while composing CJK or other IME input.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.altKey
    ) {
      event.preventDefault();
      if (!inputLocked && (input?.draft ?? "").trim().length > 0) {
        store.submitNewInput("send");
      }
    }
  };

  return (
    <section
      id="content"
      aria-label="Selected Session"
      aria-busy={state.statusState === "loading"}
      className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[#fafaf9]"
    >
      {/* Session Header */}
      <div className="shrink-0 border-b border-neutral-200/80 bg-white/80 px-4 py-2.5 backdrop-blur-xs">
        <div className="mx-auto flex max-w-3xl flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline gap-2">
              <h2
                id="selected"
                className="truncate text-sm font-semibold tracking-tight text-neutral-900"
              >
                {state.selectedLabel}
              </h2>
              {sessionTitle && (
                <span className="truncate text-xs font-normal text-neutral-500">
                  {sessionTitle}
                </span>
              )}
              {state.hasResource && activeSummary && (
                <span
                  id="session-mode-badge"
                  className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                    activeIsBg
                      ? "border-neutral-200 bg-neutral-100 text-neutral-600"
                      : "border-neutral-200 bg-white text-neutral-700"
                  }`}
                >
                  {activeIsBg ? "background" : "foreground"}
                </span>
              )}
            </div>
            {state.snapshot && (
              <p className="truncate text-[11px] text-neutral-500">
                {state.snapshot.config.model.name} · v{state.snapshot.version}
              </p>
            )}
          </div>
          {state.hasResource && (
            <div className="flex shrink-0 flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={onOpenInspector}
                className="shrink-0 rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
              >
                Inspect resource
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Scrollable Main Area */}
      <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto max-w-3xl space-y-5">
          <p id="empty" className="text-sm text-neutral-500 empty:hidden">
            {state.emptyMessage}
          </p>

          {state.hasResource && activeIsBg && (
            <div
              data-background-readonly="true"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-neutral-200 bg-neutral-100/80 px-3.5 py-2.5 text-xs text-neutral-700"
            >
              <div className="flex min-w-0 items-center gap-2">
                <Eye className="h-3.5 w-3.5 shrink-0 text-neutral-500" aria-hidden="true" />
                <span className="break-words">
                  Read-only inspection view — headless background worker sessions do not accept
                  interactive chat input.
                </span>
              </div>
              {owningForegroundId && (
                <button
                  type="button"
                  onClick={() => onSelectSession(owningForegroundId)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-neutral-300 bg-white px-2.5 py-1 text-[11px] font-medium text-neutral-800 hover:bg-neutral-50"
                >
                  <ArrowLeft className="h-3 w-3" />
                  <span>
                    {owningForegroundTitle
                      ? `Open owning session (${owningForegroundTitle})`
                      : `Open owning session (${owningForegroundId})`}
                  </span>
                </button>
              )}
            </div>
          )}

          <div id="resource" hidden={!state.hasResource} className="space-y-6">
            {/* Personal Agent Conversation Stream */}
            <section
              id="conversation"
              aria-label="Conversation"
              className="space-y-3.5"
            >
              {conversationItems.length === 0 && state.ephemeral.length === 0 ? (
                <div className="rounded-xl border border-dashed border-neutral-200 bg-white/60 px-4 py-6 text-center text-xs text-neutral-500">
                  {activeIsBg
                    ? "No activity recorded yet for this background worker session."
                    : "No messages yet. Send a prompt below to start the conversation."}
                </div>
              ) : (
                conversationItems.map((item) => {
                  if (item.kind === "user") {
                    return (
                      <div key={item.id} className="flex justify-end">
                        <div className="max-w-[85%] rounded-2xl border border-neutral-200/80 bg-neutral-100/90 px-4 py-2.5 shadow-2xs">
                          <MarkdownContent content={item.content} />
                        </div>
                      </div>
                    );
                  }

                  if (item.kind === "assistant") {
                    if (item.outcome === "failed") {
                      return (
                        <div
                          key={item.id}
                          className="rounded-xl border border-red-200 bg-red-50/70 px-4 py-3 text-xs text-red-800"
                        >
                          <div className="mb-1 flex items-center gap-1.5 font-semibold">
                            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                            Model call failed
                          </div>
                          <p className="whitespace-pre-wrap break-words">
                            {item.error ?? "Unknown model error"}
                          </p>
                        </div>
                      );
                    }
                    return (
                      <article
                        key={item.id}
                        className="assistant-message rounded-2xl border border-neutral-200/70 bg-white px-4 py-3 shadow-2xs"
                      >
                        <MarkdownContent content={item.content} />
                      </article>
                    );
                  }

                  if (item.kind === "tool") {
                    return (
                      <ToolCallRow
                        key={item.id}
                        item={item}
                        progress={toolProgressByCallId.get(item.callId)}
                      />
                    );
                  }

                  if (item.kind === "turn_limit") {
                    return (
                      <div
                        key={item.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-900"
                      >
                        <div className="flex items-center gap-2">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                          <span>
                            {item.limit !== null
                              ? `Turn limit reached (${item.limit} operations). Click Resume or send a new message to continue.`
                              : "Turn limit reached. Click Resume or send a new message to continue."}
                          </span>
                        </div>
                        {!activeIsBg && (
                          <button
                            type="button"
                            disabled={inputLocked}
                            onClick={() => store.submitNewInput("resume")}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-white px-2.5 py-1 text-[11px] font-medium text-amber-900 hover:bg-amber-50 disabled:opacity-40"
                          >
                            <Play className="h-3 w-3" />
                            Resume session
                          </button>
                        )}
                      </div>
                    );
                  }

                  if (item.kind === "external") {
                    return (
                      <div
                        key={item.id}
                        className="flex items-center gap-2 rounded-lg border border-neutral-200/80 bg-neutral-50 px-3 py-1.5 text-xs text-neutral-600"
                      >
                        <Bell className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
                        <span className="font-medium text-neutral-800">{item.source}</span>
                        <span className="font-mono-code text-[11px] text-neutral-500">
                          {item.name}
                        </span>
                      </div>
                    );
                  }

                  return (
                    <div
                      key={item.id}
                      className="flex items-center gap-2 rounded-lg border border-amber-200/70 bg-amber-50/50 px-3 py-1.5 text-xs text-amber-800"
                    >
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                      <span className="break-words">{`Attempt failed (${item.callId}): ${item.reason}`}</span>
                    </div>
                  );
                })
              )}
            </section>

            {/* Inline Live Streaming (ephemeral model_delta & tool_progress) */}
            <section
              id="ephemeral-panel"
              hidden={state.ephemeral.length === 0}
              aria-label="Live progress"
              className="space-y-2.5"
            >
              <ol id="ephemeral" className="space-y-2.5">
                {state.ephemeral.map((entry) => {
                  if (entry.kind === "model_delta") {
                    return (
                      <li
                        key={entry.call_id}
                        data-call-id={entry.call_id}
                        data-kind={entry.kind}
                        className="rounded-2xl border border-neutral-200/80 bg-white px-4 py-3 shadow-2xs"
                      >
                        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-neutral-500">
                          <Sparkles className="h-3 w-3 animate-pulse text-amber-500" />
                          <span>Streaming…</span>
                        </div>
                        <div className="ephemeral-text">
                          <MarkdownContent content={entry.text} />
                        </div>
                      </li>
                    );
                  }

                  const parts: string[] = [];
                  if (entry.text) parts.push(entry.text);
                  if (entry.data !== null && entry.data !== undefined) {
                    parts.push(JSON.stringify(entry.data, null, 2));
                  }
                  return (
                    <li
                      key={entry.call_id}
                      data-call-id={entry.call_id}
                      data-kind={entry.kind}
                      className="space-y-1 rounded-lg border border-sky-200/80 bg-sky-50/40 px-3 py-2"
                    >
                      <span className="ephemeral-meta flex items-center gap-1.5 text-[11px] font-medium text-sky-800">
                        <Wrench className="h-3 w-3 animate-pulse" />
                        {`${entry.kind} · ${entry.call_id}`}
                      </span>
                      <pre className="ephemeral-text font-mono-code overflow-x-auto whitespace-pre-wrap break-words text-xs text-neutral-800">
                        {parts.join("\n")}
                      </pre>
                    </li>
                  );
                })}
              </ol>
            </section>
          </div>

          {/* Inline Inquiry & Tool-Approval Cards (mounted outside #resource to retain focus on refresh) */}
          <InquiryPanel state={state} store={store} onInspectSession={onSelectSession} />

          {/* Protocol Durable Event Log */}
          <section
            aria-label="History"
            hidden={!state.hasResource}
            className="space-y-2 border-t border-neutral-200/70 pt-4"
          >
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
                History{" "}
                <span id="count" className="font-mono-code font-normal text-neutral-400">
                  {state.hasResource ? `(${state.history.length})` : ""}
                </span>
              </h3>
            </div>

            <ol id="history" className="space-y-1">
              {state.history.map((item) => {
                const { type, eventId } = summarizeHistoryItem(item);
                return (
                  <li
                    key={item.index}
                    data-index={item.index}
                    className="rounded-lg border border-neutral-200/60 bg-white/80 transition-colors hover:border-neutral-300"
                  >
                    <details className="group">
                      <summary className="flex cursor-pointer list-none flex-wrap items-baseline justify-between gap-x-3 gap-y-1 px-3 py-1.5 text-[11px] font-medium text-neutral-600 select-none">
                        <span>{`#${item.index} · ${type}`}</span>
                        <span className="event-meta font-mono-code text-[10px] font-normal text-neutral-400">
                          {`${item.recorded_at} · ${eventId}`}
                        </span>
                      </summary>
                      <pre className="font-mono-code max-h-96 overflow-auto border-t border-neutral-100 bg-neutral-50/70 p-3 text-[11px] leading-relaxed text-neutral-700">
                        {JSON.stringify(item, null, 2)}
                      </pre>
                    </details>
                  </li>
                );
              })}
            </ol>
          </section>
        </div>
      </div>

      {/* Protocol Inspector slide-over drawer (mounts #snapshot) */}
      <InspectorDrawer
        state={state}
        open={inspectorOpen}
        onClose={onCloseInspector}
      />

      {/* Docked Codex-style Rounded Composer (foreground sessions only) */}
      {!activeIsBg && (
        <section
          id="input-panel"
          hidden={!state.connected || state.sessionId === null}
          aria-label="Session input"
          className="shrink-0 border-t border-neutral-200/80 bg-[#fafaf9] px-4 py-3"
        >
        <div className="mx-auto max-w-3xl space-y-2">
          <form
            id="message-form"
            onSubmit={handleMessageSubmit}
            className="rounded-2xl border border-neutral-200 bg-white p-2.5 shadow-xs transition-colors focus-within:border-neutral-400"
          >
            <label htmlFor="message" className="sr-only">
              User message
            </label>
            <div
              className="composer-grow max-h-44 min-h-[2.75rem]"
              data-replicated-value={input?.draft ?? ""}
            >
              <textarea
                id="message"
                rows={1}
                required
                disabled={inputLocked}
                value={input?.draft ?? ""}
                onChange={(e) => store.setInputDraft(e.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder="Send a message to this Session… (Enter to send, Shift+Enter for newline)"
                className="max-h-44 min-h-[2.75rem] w-full bg-transparent px-1.5 py-1 text-sm leading-relaxed text-neutral-900 placeholder:text-neutral-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
              />
            </div>

            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 border-t border-neutral-100 pt-2">
              <p id="input-target" className="truncate text-[11px] text-neutral-400">
                {state.connected && state.sessionId !== null
                  ? `Input target: ${state.runtimeId} / ${state.sessionId}`
                  : ""}
              </p>
              <div className="flex items-center gap-1.5">
                <button
                  id="resume"
                  type="button"
                  disabled={inputLocked}
                  onClick={() => store.submitNewInput("resume")}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Play className="h-3 w-3" />
                  Resume
                </button>
                <button
                  id="send"
                  type="submit"
                  disabled={inputLocked}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ArrowUp className="h-3.5 w-3.5" />
                  Send message
                </button>
              </div>
            </div>
          </form>

          <p
            id="input-status"
            aria-live="polite"
            data-state={inputAttemptState}
            className="px-1 text-xs leading-relaxed break-words text-neutral-600 empty:hidden"
          >
            {inputAttempt?.message ?? ""}
          </p>

          <pre
            id="input-payload"
            hidden={!inputAttempt}
            className="font-mono-code max-h-36 overflow-auto rounded-lg border border-neutral-200 bg-white p-2 text-[11px] text-neutral-700"
          >
            {inputAttempt ? formatRequestDescriptor(inputAttempt.request) : ""}
          </pre>

          <div className="flex flex-wrap items-center gap-2">
            <button
              id="retry-input"
              type="button"
              hidden={!showInputRetry}
              onClick={() => store.retryWrite("input")}
              className="rounded-lg bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
            >
              Retry original input
            </button>
            <button
              id="edit-input"
              type="button"
              hidden={!showInputRetry}
              onClick={() => store.editWrite("input")}
              className="rounded-lg border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
            >
              Edit as new input
            </button>
          </div>

          <p
            id="new-input-warning"
            hidden={!input?.warning}
            className="px-1 text-xs text-amber-800"
          >
            A new input gets a new ID and may repeat work already accepted. Use Retry original input
            to keep the same ID.
          </p>
        </div>
      </section>
      )}
    </section>
  );
}
