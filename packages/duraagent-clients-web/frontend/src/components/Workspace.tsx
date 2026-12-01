import { ArrowUp, Play, Sparkles } from "lucide-react";
import type { FormEvent } from "react";
import { formatRequestDescriptor } from "../api/client";
import type { HistoryItem } from "../api/types";
import { isObject, isString } from "../api/validators";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";
import { InquiryPanel } from "./InquiryPanel";
import { InspectorDrawer } from "./InspectorDrawer";

interface WorkspaceProps {
  state: WebClientViewState;
  store: WebClientStore;
  inspectorOpen: boolean;
  onOpenInspector: () => void;
  onCloseInspector: () => void;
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
}: WorkspaceProps) {
  const input = state.input;
  const inputLocked = Boolean(input?.attempt && input.attempt.state !== "accepted");
  const inputAttempt = input?.attempt ?? null;
  const inputAttemptState = inputAttempt?.uncertain ? "unknown" : inputAttempt?.state ?? "";
  const showInputRetry = Boolean(
    inputAttempt && (inputAttempt.state === "unknown" || inputAttempt.state === "rejected"),
  );

  const handleMessageSubmit = (event: FormEvent) => {
    event.preventDefault();
    store.submitNewInput("send");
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
        <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
          <div className="min-w-0">
            <h2
              id="selected"
              className="truncate text-sm font-semibold tracking-tight text-neutral-900"
            >
              {state.selectedLabel}
            </h2>
            {state.snapshot && (
              <p className="truncate text-[11px] text-neutral-500">
                {state.snapshot.config.model.name} · v{state.snapshot.version}
              </p>
            )}
          </div>
          {state.hasResource && (
            <button
              type="button"
              onClick={onOpenInspector}
              className="shrink-0 rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
            >
              Inspect resource
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Main Area */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto max-w-3xl space-y-5">
          <p
            id="empty"
            className="text-sm text-neutral-500 empty:hidden"
          >
            {state.emptyMessage}
          </p>

          <InquiryPanel state={state} store={store} />

          <div id="resource" hidden={!state.hasResource} className="space-y-5">
            {/* Ephemeral live progress */}
            <section
              id="ephemeral-panel"
              hidden={state.ephemeral.length === 0}
              aria-label="Live progress"
              className="space-y-2 rounded-xl border border-neutral-200 bg-white p-3.5 shadow-xs"
            >
              <div className="flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-amber-500" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-700">
                  Live progress (ephemeral)
                </h3>
              </div>
              <p className="text-[11px] text-neutral-500">
                Best-effort in-flight updates. Not persisted in Session history; cleared when
                durable results commit or on reconnect.
              </p>
              <ol id="ephemeral" className="space-y-2">
                {state.ephemeral.map((entry) => {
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
                      className="space-y-1 rounded-lg border border-neutral-100 bg-neutral-50 p-2.5"
                    >
                      <span className="ephemeral-meta block text-[11px] font-medium text-neutral-500">
                        {`${entry.kind} · ${entry.call_id} · ${entry.timestamp}`}
                      </span>
                      <pre className="ephemeral-text font-mono-code overflow-x-auto whitespace-pre-wrap break-words text-xs text-neutral-800">
                        {parts.join("\n")}
                      </pre>
                    </li>
                  );
                })}
              </ol>
            </section>

            {/* Durable History Timeline */}
            <section aria-label="History" className="space-y-2">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-500">
                  History{" "}
                  <span id="count" className="font-mono-code font-normal text-neutral-400">
                    {state.hasResource ? `(${state.history.length})` : ""}
                  </span>
                </h3>
              </div>

              <ol id="history" className="space-y-1.5">
                {state.history.map((item) => {
                  const { type, eventId } = summarizeHistoryItem(item);
                  return (
                    <li
                      key={item.index}
                      data-index={item.index}
                      className="rounded-lg border border-neutral-200/80 bg-white transition-colors hover:border-neutral-300"
                    >
                      <details className="group">
                        <summary className="flex cursor-pointer list-none flex-wrap items-baseline justify-between gap-x-3 gap-y-1 px-3 py-2 text-xs font-medium text-neutral-800 select-none">
                          <span>{`#${item.index} · ${type}`}</span>
                          <span className="event-meta font-mono-code text-[11px] font-normal text-neutral-400">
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
      </div>

      {/* Protocol Inspector slide-over drawer (mounts #snapshot) */}
      <InspectorDrawer
        state={state}
        open={inspectorOpen}
        onClose={onCloseInspector}
      />

      {/* Pinned Bottom Composer */}
      <section
        id="input-panel"
        hidden={!state.connected || state.sessionId === null}
        aria-label="Session input"
        className="shrink-0 border-t border-neutral-200 bg-white px-4 py-3"
      >
        <div className="mx-auto max-w-3xl space-y-2">
          <h3 id="input-target" className="text-[11px] font-medium text-neutral-500">
            {state.connected && state.sessionId !== null
              ? `Input target: ${state.runtimeId} / ${state.sessionId}`
              : ""}
          </h3>

          <form id="message-form" onSubmit={handleMessageSubmit} className="space-y-2">
            <label htmlFor="message" className="sr-only">
              User message
            </label>
            <textarea
              id="message"
              rows={3}
              required
              disabled={inputLocked}
              value={input?.draft ?? ""}
              onChange={(e) => store.setInputDraft(e.target.value)}
              placeholder="Send a message to this Session…"
              className="w-full resize-y rounded-lg border border-neutral-200 bg-neutral-50 px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[11px] text-neutral-400">
                An accepted input may still be running. Use Resume to continue after a turn limit.
              </p>
              <div className="flex items-center gap-2">
                <button
                  id="resume"
                  type="button"
                  disabled={inputLocked}
                  onClick={() => store.submitNewInput("resume")}
                  className="inline-flex h-8 items-center gap-1.5 rounded-md border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Play className="h-3 w-3" />
                  Resume
                </button>
                <button
                  id="send"
                  type="submit"
                  disabled={inputLocked}
                  className="inline-flex h-8 items-center gap-1.5 rounded-md bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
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
            className="text-xs leading-relaxed break-words text-neutral-700 empty:hidden"
          >
            {inputAttempt?.message ?? ""}
          </p>

          <pre
            id="input-payload"
            hidden={!inputAttempt}
            className="font-mono-code max-h-36 overflow-auto rounded-md border border-neutral-200 bg-neutral-50 p-2 text-[11px] text-neutral-700"
          >
            {inputAttempt ? formatRequestDescriptor(inputAttempt.request) : ""}
          </pre>

          <div className="flex flex-wrap items-center gap-2">
            <button
              id="retry-input"
              type="button"
              hidden={!showInputRetry}
              onClick={() => store.retryWrite("input")}
              className="rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
            >
              Retry original input
            </button>
            <button
              id="edit-input"
              type="button"
              hidden={!showInputRetry}
              onClick={() => store.editWrite("input")}
              className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
            >
              Edit as new input
            </button>
          </div>

          <p
            id="new-input-warning"
            hidden={!input?.warning}
            className="text-xs text-amber-800"
          >
            A new input gets a new ID and may repeat work already accepted. Use Retry original input
            to keep the same ID.
          </p>
        </div>
      </section>
    </section>
  );
}
