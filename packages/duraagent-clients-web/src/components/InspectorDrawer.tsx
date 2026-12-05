import { Radio, X } from "lucide-react";
import { useEffect, useState } from "react";
import { formatRequestDescriptor } from "../api/client";
import { formatTokenCount } from "../api/modelFormat";
import type { HistoryItem, JsonObject, StreamState } from "../api/types";
import { isObject, isString } from "../api/validators";
import { extractEvent } from "../state/conversation";
import type { InspectorActions } from "../state/actions";
import type { WebClientViewState } from "../state/WebClientStore";

interface InspectorDrawerProps {
  state: WebClientViewState;
  actions: InspectorActions;
  open: boolean;
  onClose: () => void;
}

type DebugTab = "events" | "snapshot" | "protocol";

const STREAM_BADGE: Record<StreamState, string> = {
  stopped: "bg-neutral-100 text-neutral-600 border-neutral-200",
  connecting: "bg-amber-50 text-amber-800 border-amber-200",
  reconnecting: "bg-amber-50 text-amber-800 border-amber-200",
  live: "bg-emerald-50 text-emerald-800 border-emerald-200",
  error: "bg-red-50 text-red-800 border-red-200",
};

function summarizeHistoryItem(item: HistoryItem): { type: string; eventId: string } {
  const ev = extractEvent(item);
  return {
    type: ev?.type ?? "Unrecognized event",
    eventId: ev && isString(ev.fields.event_id) ? ev.fields.event_id : "No event identity",
  };
}

export function InspectorDrawer({ state, actions, open, onClose }: InspectorDrawerProps) {
  const [tab, setTab] = useState<DebugTab>("events");
  const snapshot = state.snapshot;
  const inputAttempt = state.input?.attempt ?? null;
  const inputAttemptState = inputAttempt?.uncertain ? "unknown" : inputAttempt?.state ?? "";
  const [editingBinding, setEditingBinding] = useState(false);
  const [bindingDraft, setBindingDraft] = useState("{}");
  const [bindingBusy, setBindingBusy] = useState(false);
  const [bindingError, setBindingError] = useState<string | null>(null);

  useEffect(() => {
    setEditingBinding(false);
    setBindingError(null);
  }, [snapshot?.session_id]);

  const handleSaveBinding = async () => {
    if (!snapshot || bindingBusy) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(bindingDraft);
    } catch {
      setBindingError("Extension config must be valid JSON.");
      return;
    }
    if (!isObject(parsed) || !Object.values(parsed).every((val) => isObject(val))) {
      setBindingError("Expected a JSON object mapping extension IDs to config objects.");
      return;
    }
    setBindingBusy(true);
    setBindingError(null);
    const result = await actions.updateSessionBinding(
      snapshot.session_id,
      parsed as Record<string, JsonObject>,
    );
    setBindingBusy(false);
    if (result.ok) {
      setEditingBinding(false);
    } else if (result.error) {
      setBindingError(result.error);
    }
  };

  return (
    <>
      {open && (
        <div
          onClick={onClose}
          aria-hidden="true"
          className="fixed inset-x-0 top-12 bottom-0 z-30 bg-black/20 backdrop-blur-[1px] lg:hidden"
        />
      )}
      <aside
        aria-label="Protocol inspector"
        hidden={!open}
        className="fixed top-12 bottom-0 right-0 z-40 flex w-[92vw] max-w-md shrink-0 flex-col border-l border-neutral-200/80 bg-white shadow-xl lg:static lg:top-0 lg:z-auto lg:w-[380px] lg:max-w-none lg:shadow-none xl:w-[420px]"
      >
        <div className="flex items-center justify-between border-b border-neutral-200/80 px-3.5 py-2.5">
          <div>
            <h3 className="text-xs font-semibold tracking-tight text-neutral-900">
              Debug &amp; Protocol
            </h3>
            <p className="text-[11px] text-neutral-500">
              Domain events, resource snapshot &amp; transport
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div
          role="tablist"
          aria-label="Debug sections"
          className="flex items-center gap-1 border-b border-neutral-200/80 bg-neutral-50/70 px-3 py-1.5"
        >
          {(
            [
              { id: "events", label: `Events (${state.history.length})` },
              { id: "snapshot", label: "Snapshot" },
              { id: "protocol", label: "Protocol" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={tab === item.id}
              onClick={() => setTab(item.id)}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                tab === item.id
                  ? "bg-white text-neutral-900 shadow-2xs ring-1 ring-neutral-200/80"
                  : "text-neutral-500 hover:text-neutral-900"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto p-3.5">
          {/* Tab 1: Domain History Events */}
          <section aria-label="History" hidden={tab !== "events"} className="space-y-2">
            <div className="flex items-baseline justify-between gap-2">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                History{" "}
                <span id="count" className="font-mono-code font-normal text-neutral-400">
                  {state.hasResource ? `(${state.history.length})` : ""}
                </span>
              </h4>
            </div>

            {state.history.length === 0 && (
              <p className="rounded-lg border border-dashed border-neutral-200 px-3 py-4 text-center text-xs text-neutral-500">
                {state.hasResource ? "No history events recorded." : "Select a Session to inspect events."}
              </p>
            )}
            <ol id="history" className="space-y-1.5">
              {state.history.map((item) => {
                const { type, eventId } = summarizeHistoryItem(item);
                return (
                  <li
                    key={item.index}
                    data-index={item.index}
                    className="rounded-lg border border-neutral-200/70 bg-neutral-50/40 transition-colors hover:border-neutral-300"
                  >
                    <details className="group">
                      <summary className="flex cursor-pointer list-none flex-col gap-0.5 px-2.5 py-2 text-[11px] font-medium text-neutral-700 select-none">
                        <span>{`#${item.index} · ${type}`}</span>
                        <span className="event-meta font-mono-code truncate text-[10px] font-normal text-neutral-400">
                          {`${item.recorded_at} · ${eventId}`}
                        </span>
                      </summary>
                      <pre className="font-mono-code max-h-80 overflow-auto border-t border-neutral-100 bg-white p-2.5 text-[10px] leading-relaxed text-neutral-700">
                        {JSON.stringify(item, null, 2)}
                      </pre>
                    </details>
                  </li>
                );
              })}
            </ol>
          </section>

          {/* Tab 2: Session Resource Snapshot */}
          <div hidden={tab !== "snapshot"} className="space-y-4">
            {snapshot && (
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg border border-neutral-200/80 bg-neutral-50 p-2.5">
                  <div className="text-[11px] text-neutral-500">Version</div>
                  <div className="font-mono-code font-medium text-neutral-900">
                    {snapshot.version}
                  </div>
                </div>
                <div className="rounded-lg border border-neutral-200/80 bg-neutral-50 p-2.5">
                  <div className="text-[11px] text-neutral-500">Model</div>
                  <div className="font-mono-code truncate font-medium text-neutral-900">
                    {snapshot.config.model.name}
                  </div>
                </div>
                <div className="rounded-lg border border-neutral-200/80 bg-neutral-50 p-2.5">
                  <div className="text-[11px] text-neutral-500">Active Calls</div>
                  <div className="font-mono-code font-medium text-neutral-900">
                    {snapshot.calls.length}
                  </div>
                </div>
                <div className="rounded-lg border border-neutral-200/80 bg-neutral-50 p-2.5">
                  <div className="text-[11px] text-neutral-500">Pending Inputs</div>
                  <div className="font-mono-code font-medium text-neutral-900">
                    {snapshot.pending_inputs.length}
                  </div>
                </div>
              </div>
            )}

            {snapshot?.usage && (
              <div
                data-session-usage-panel="true"
                className="space-y-2 rounded-lg border border-neutral-200/80 bg-neutral-50/80 p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                    Usage &amp; Context
                  </span>
                  <span className="font-mono-code text-[11px] text-neutral-600">
                    {`${formatTokenCount(snapshot.usage.total_tokens)} tok`}
                  </span>
                </div>
                {snapshot.usage.latest_input_tokens !== null &&
                  snapshot.usage.context_window_tokens !== null &&
                  snapshot.usage.context_window_tokens > 0 && (() => {
                    const pct = Math.min(
                      100,
                      Math.round(
                        (snapshot.usage.latest_input_tokens /
                          snapshot.usage.context_window_tokens) *
                          100,
                      ),
                    );
                    return (
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px] text-neutral-600">
                          <span>Context window</span>
                          <span className="font-mono-code">
                            {`${formatTokenCount(snapshot.usage.latest_input_tokens)} / ${formatTokenCount(snapshot.usage.context_window_tokens)} (${pct}%)`}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-neutral-200">
                          <div
                            className={`h-full rounded-full transition-all ${
                              pct >= 85 ? "bg-amber-500" : "bg-neutral-800"
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })()}
                <div className="grid grid-cols-3 gap-1.5 pt-0.5 text-[11px]">
                  <div className="rounded bg-white px-2 py-1 ring-1 ring-neutral-200/70">
                    <div className="text-[10px] text-neutral-400">Input</div>
                    <div className="font-mono-code font-medium text-neutral-800">
                      {formatTokenCount(snapshot.usage.input_tokens)}
                    </div>
                  </div>
                  <div className="rounded bg-white px-2 py-1 ring-1 ring-neutral-200/70">
                    <div className="text-[10px] text-neutral-400">Output</div>
                    <div className="font-mono-code font-medium text-neutral-800">
                      {formatTokenCount(snapshot.usage.output_tokens)}
                    </div>
                  </div>
                  <div className="rounded bg-white px-2 py-1 ring-1 ring-neutral-200/70">
                    <div className="text-[10px] text-neutral-400">Compactions</div>
                    <div className="font-mono-code font-medium text-neutral-800">
                      {snapshot.usage.compaction_count}
                    </div>
                  </div>
                </div>
                <div className="font-mono-code text-[10px] text-neutral-500">
                  {`Model calls: ${snapshot.usage.model_call_count} · Tool calls: ${snapshot.usage.tool_call_count}`}
                </div>
              </div>
            )}

            {snapshot && (
              <div
                data-session-binding-panel="true"
                className="space-y-2 rounded-lg border border-neutral-200/80 bg-neutral-50/80 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                    Session Binding
                  </span>
                  {!editingBinding && (
                    <button
                      type="button"
                      onClick={() => {
                        setBindingDraft(
                          JSON.stringify(snapshot.config.extension_config ?? {}, null, 2),
                        );
                        setBindingError(null);
                        setEditingBinding(true);
                      }}
                      className="rounded border border-neutral-200 bg-white px-2 py-0.5 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50"
                    >
                      Edit
                    </button>
                  )}
                </div>
                {editingBinding ? (
                  <div className="space-y-2">
                    <textarea
                      value={bindingDraft}
                      disabled={bindingBusy}
                      rows={5}
                      aria-label="Session extension config JSON"
                      onChange={(e) => setBindingDraft(e.target.value)}
                      className="font-mono-code w-full rounded-md border border-neutral-300 bg-white p-2 text-[11px] text-neutral-900 focus:border-neutral-500 focus:outline-none"
                    />
                    {bindingError && (
                      <p role="alert" className="text-[11px] text-red-600">
                        {bindingError}
                      </p>
                    )}
                    <div className="flex items-center justify-end gap-1.5">
                      <button
                        type="button"
                        disabled={bindingBusy}
                        onClick={() => {
                          setEditingBinding(false);
                          setBindingError(null);
                        }}
                        className="rounded border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        disabled={bindingBusy}
                        onClick={() => void handleSaveBinding()}
                        className="rounded bg-neutral-900 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-neutral-800 disabled:opacity-50"
                      >
                        {bindingBusy ? "Saving…" : "Save"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <pre className="font-mono-code max-h-40 overflow-auto rounded border border-neutral-200/70 bg-white p-2 text-[10px] text-neutral-700">
                    {JSON.stringify(snapshot.config.extension_config ?? {}, null, 2)}
                  </pre>
                )}
              </div>
            )}

            <div className="space-y-1.5">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                Session resource
              </h4>
              <pre
                id="snapshot"
                className="font-mono-code overflow-auto rounded-lg border border-neutral-200/80 bg-neutral-50 p-3 text-[11px] leading-relaxed text-neutral-800"
              >
                {state.snapshotText}
              </pre>
            </div>
          </div>

          {/* Tab 3: Transport, Observation & Request Admission */}
          <div hidden={tab !== "protocol"} className="space-y-4">
            <section aria-label="Live observation" className="space-y-2">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                <Radio className="h-3 w-3" />
                Live observation
              </div>
              <p
                id="stream-status"
                aria-live="polite"
                data-state={state.streamState}
                className={`rounded-lg border px-2.5 py-2 text-[11px] leading-relaxed break-words ${STREAM_BADGE[state.streamState]}`}
              >
                {`${state.streamState}: ${state.streamMessage}`}
              </p>
              <div className="flex gap-1.5">
                <button
                  id="reconnect"
                  type="button"
                  disabled={!state.canReconnect}
                  onClick={actions.reconnectObservation}
                  className="flex-1 rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Reconnect observation
                </button>
                <button
                  id="stop-stream"
                  type="button"
                  disabled={!state.canStopStream}
                  onClick={actions.stopObservation}
                  className="flex-1 rounded-md border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Stop observation
                </button>
              </div>
            </section>

            <section aria-label="Client status" className="space-y-1.5">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                Client status
              </h4>
              <p
                data-state={state.statusState}
                className="rounded-lg border border-neutral-200/80 bg-neutral-50 px-2.5 py-2 text-xs leading-relaxed break-words text-neutral-700"
              >
                {state.statusMessage}
              </p>
            </section>

            <section aria-label="Last input request" className="space-y-1.5">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                Last input admission
              </h4>
              <p
                id="input-status"
                aria-live="polite"
                data-state={inputAttemptState}
                className="rounded-lg border border-neutral-200/80 bg-neutral-50 px-2.5 py-2 text-xs leading-relaxed break-words text-neutral-700 empty:hidden"
              >
                {inputAttempt?.message ?? ""}
              </p>
              <pre
                id="input-payload"
                hidden={!inputAttempt}
                className="font-mono-code max-h-56 overflow-auto rounded-lg border border-neutral-200/80 bg-neutral-50 p-2.5 text-[11px] leading-relaxed text-neutral-700"
              >
                {inputAttempt ? formatRequestDescriptor(inputAttempt.request) : ""}
              </pre>
              {!inputAttempt && (
                <p className="rounded-lg border border-dashed border-neutral-200 px-3 py-3 text-xs text-neutral-500">
                  No input request recorded for this Session yet.
                </p>
              )}
            </section>
          </div>
        </div>
      </aside>
    </>
  );
}
