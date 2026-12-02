import {
  AlertCircle,
  GitBranch,
  Plus,
  Radio,
  Shuffle,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { type FormEvent, useEffect, useMemo, useState } from "react";
import { formatRequestDescriptor } from "../api/client";
import type { SessionExecutionState, SessionSummary, StreamState } from "../api/types";
import {
  getSessionTitle,
  getSubagentMeta,
  groupSidebarSessions,
  type SessionMode,
  type SessionTreeNode,
} from "../state/sessionTree";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

interface SidebarProps {
  state: WebClientViewState;
  store: WebClientStore;
  open: boolean;
  onSelectSession: (sessionId: string) => void;
  onSelectAttentionSession: (sessionId: string) => void;
  onCloseMobile: () => void;
}

const STREAM_BADGE: Record<StreamState, string> = {
  stopped: "bg-neutral-100 text-neutral-600 border-neutral-200",
  connecting: "bg-amber-50 text-amber-800 border-amber-200",
  reconnecting: "bg-amber-50 text-amber-800 border-amber-200",
  live: "bg-emerald-50 text-emerald-800 border-emerald-200",
  error: "bg-red-50 text-red-800 border-red-200",
};

const EXEC_STATE_STYLE: Record<SessionExecutionState, string> = {
  running: "bg-emerald-50 text-emerald-700",
  waiting: "bg-amber-50 text-amber-700",
  idle: "bg-neutral-100 text-neutral-600",
};

const DEPTH_INDENT = ["", "pl-3", "pl-6", "pl-9"] as const;

function SidebarSessionRow({
  item,
  selected,
  depth = 0,
  isChild = false,
  onSelect,
}: {
  item: SessionSummary;
  selected: boolean;
  depth?: number;
  isChild?: boolean;
  onSelect: (sessionId: string) => void;
}) {
  const title = getSessionTitle(item.metadata);
  const subagent = getSubagentMeta(item.metadata);
  const indentClass = DEPTH_INDENT[Math.min(depth, DEPTH_INDENT.length - 1)] ?? "";

  return (
    <div className={indentClass}>
      <button
        type="button"
        data-session-item={item.session_id}
        onClick={() => onSelect(item.session_id)}
        className={`flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors ${
          selected
            ? "bg-neutral-900 text-white"
            : "text-neutral-700 hover:bg-neutral-200/60"
        }`}
      >
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            {isChild && (
              <GitBranch
                className={`h-3 w-3 shrink-0 ${selected ? "text-neutral-400" : "text-neutral-400"}`}
                aria-hidden="true"
              />
            )}
            {item.needs_attention && (
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500"
                title="Needs attention"
              />
            )}
            <span className="truncate font-medium">{title ?? item.session_id}</span>
          </div>
          {title && (
            <p
              className={`font-mono-code truncate text-[10px] ${
                selected ? "text-neutral-300" : "text-neutral-400"
              }`}
            >
              {item.session_id}
            </p>
          )}
          {(item.model || subagent?.name) && (
            <p
              className={`truncate text-[11px] ${
                selected ? "text-neutral-300" : "text-neutral-400"
              }`}
            >
              {[subagent?.name, item.model].filter(Boolean).join(" · ")}
            </p>
          )}
        </div>
        {item.execution_state && (
          <span
            className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
              selected
                ? "bg-white/15 text-neutral-100"
                : EXEC_STATE_STYLE[item.execution_state]
            }`}
          >
            {item.execution_state}
          </span>
        )}
      </button>
    </div>
  );
}

function SidebarTreeList({
  nodes,
  selectedId,
  onSelect,
}: {
  nodes: SessionTreeNode[];
  selectedId: string | null;
  onSelect: (sessionId: string) => void;
}) {
  const renderNode = (node: SessionTreeNode): React.ReactNode => (
    <li key={node.session.session_id} className="space-y-1">
      <SidebarSessionRow
        item={node.session}
        selected={node.session.session_id === selectedId}
        depth={node.depth}
        isChild={node.subagent !== null}
        onSelect={onSelect}
      />
      {node.children.length > 0 && (
        <ul className="space-y-1">{node.children.map((child) => renderNode(child))}</ul>
      )}
    </li>
  );

  return <ul className="space-y-1">{nodes.map((node) => renderNode(node))}</ul>;
}

export function Sidebar({
  state,
  store,
  open,
  onSelectSession,
  onSelectAttentionSession,
  onCloseMobile,
}: SidebarProps) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const groups = useMemo(() => groupSidebarSessions(state.sessions), [state.sessions]);

  const creation = state.creation;
  const createLocked = Boolean(creation?.attempt && creation.attempt.state !== "accepted");
  const modelIdx =
    creation && creation.model !== null ? creation.models.indexOf(creation.model) : -1;
  const createAttempt = creation?.attempt ?? null;
  const createAttemptState = createAttempt?.uncertain
    ? "unknown"
    : createAttempt?.state ?? "";
  const showCreateRetry = Boolean(
    createAttempt && (createAttempt.state === "unknown" || createAttempt.state === "rejected"),
  );
  const canQuickCreate = Boolean(
    state.connected &&
      state.runtimeId !== null &&
      !createLocked &&
      creation &&
      creation.models.length > 0,
  );

  // Auto-close the custom options popover when creation succeeds.
  useEffect(() => {
    if (createAttempt?.state === "accepted") {
      setPopoverOpen(false);
    }
  }, [createAttempt, createAttempt?.state]);

  // Keep the popover visible if a creation attempt needs retry or has validation feedback.
  const effectivePopoverOpen =
    state.connected &&
    state.runtimeId !== null &&
    (popoverOpen || showCreateRetry || Boolean(state.createValidationError));

  useEffect(() => {
    if (!effectivePopoverOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setPopoverOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [effectivePopoverOpen]);

  const handleCreateSubmit = (event: FormEvent) => {
    event.preventDefault();
    store.submitCreation();
  };

  return (
    <>
      {/* Mobile backdrop */}
      {open && (
        <div
          onClick={onCloseMobile}
          aria-hidden="true"
          className="fixed inset-0 z-30 bg-black/25 backdrop-blur-[1px] min-[901px]:hidden"
        />
      )}

      <aside
        aria-label="Resource selection"
        className={`flex flex-col border-r border-neutral-200 bg-neutral-50/95 transition-transform duration-200 ease-out
          fixed inset-y-0 left-0 z-40 w-[85vw] max-w-xs
          min-[901px]:static min-[901px]:z-auto min-[901px]:w-72 min-[901px]:max-w-none min-[901px]:shrink-0
          ${open ? "translate-x-0" : "-translate-x-full min-[901px]:hidden"}`}
      >
        <div className="flex items-center justify-between border-b border-neutral-200 px-3 py-2 min-[901px]:hidden">
          <span className="text-xs font-semibold uppercase tracking-wider text-neutral-500">
            Workspace
          </span>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-200/70 hover:text-neutral-900"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-3">
          {/* Primary one-click New Session + restrained Options popover */}
          {state.connected && state.runtimeId !== null && (
            <div className="space-y-2">
              <div className="flex items-center gap-1.5">
                <button
                  id="quick-new-session"
                  type="button"
                  disabled={!canQuickCreate}
                  onClick={() => {
                    store.quickCreateSession();
                    onCloseMobile();
                  }}
                  className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white shadow-xs transition-colors hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Plus className="h-3.5 w-3.5" />
                  New Session
                </button>
                <button
                  id="new-session-options"
                  type="button"
                  aria-label="New Session options"
                  aria-expanded={effectivePopoverOpen}
                  title="Custom session options"
                  onClick={() => setPopoverOpen((prev) => !prev)}
                  className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border transition-colors ${
                    effectivePopoverOpen
                      ? "border-neutral-400 bg-neutral-200/70 text-neutral-900"
                      : "border-neutral-200 bg-white text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                </button>
              </div>

              {creation && creation.models.length === 0 && creation.modelMessage && (
                <p id="model-status" aria-live="polite" className="px-0.5 text-[11px] text-neutral-500">
                  {creation.modelMessage}
                </p>
              )}

              <p
                id="create-status"
                aria-live="polite"
                data-state={createAttemptState}
                className="px-0.5 text-[11px] leading-relaxed break-words text-neutral-600 empty:hidden"
              >
                {state.createValidationError || createAttempt?.message || ""}
              </p>

              {/* Restrained New Session Options Popover */}
              {effectivePopoverOpen && (
                <section
                  id="create-panel"
                  aria-label="New Session options"
                  className="space-y-3 rounded-xl border border-neutral-200 bg-white p-3 shadow-sm"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-xs font-semibold text-neutral-900">Session options</h2>
                    <button
                      type="button"
                      onClick={() => setPopoverOpen(false)}
                      aria-label="Close new session options"
                      className="inline-flex h-6 w-6 items-center justify-center rounded-md text-neutral-400 hover:bg-neutral-100 hover:text-neutral-800"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {creation && creation.models.length > 0 && creation.modelMessage && (
                    <p id="model-status" aria-live="polite" className="text-[11px] text-neutral-500">
                      {creation.modelMessage}
                    </p>
                  )}

                  <form id="create-form" onSubmit={handleCreateSubmit} className="space-y-2.5">
                    <div className="space-y-1">
                      <div className="flex items-center justify-between">
                        <label
                          htmlFor="new-session"
                          className="block text-[11px] font-medium text-neutral-700"
                        >
                          New Session ID
                        </label>
                        <button
                          type="button"
                          disabled={createLocked}
                          onClick={() => store.generateCreationSessionId()}
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium text-neutral-500 hover:bg-neutral-100 hover:text-neutral-800 disabled:opacity-40"
                        >
                          <Shuffle className="h-2.5 w-2.5" />
                          UUID
                        </button>
                      </div>
                      <input
                        id="new-session"
                        required
                        disabled={createLocked}
                        value={creation?.session_id ?? ""}
                        onChange={(e) => store.setCreationField("session_id", e.target.value)}
                        placeholder="Auto-generate or custom ID"
                        className="h-7 w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      />
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="model"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        Model
                      </label>
                      <select
                        id="model"
                        required
                        disabled={createLocked || !creation || creation.models.length === 0}
                        value={modelIdx >= 0 ? String(modelIdx) : ""}
                        onChange={(e) => {
                          const chosen = creation?.models[Number(e.target.value)];
                          if (chosen !== undefined) store.setCreationModel(chosen);
                        }}
                        className="h-7 w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      >
                        <option value="" disabled>
                          Select a model
                        </option>
                        {(creation?.models ?? []).map((name, index) => (
                          <option key={name} value={String(index)}>
                            {name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="session-title"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        Title (optional)
                      </label>
                      <input
                        id="session-title"
                        disabled={createLocked}
                        value={creation?.title ?? ""}
                        onChange={(e) => store.setCreationField("title", e.target.value)}
                        placeholder="Saved into metadata.title"
                        className="h-7 w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      />
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="session-mode"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        Mode
                      </label>
                      <select
                        id="session-mode"
                        disabled={createLocked}
                        value={creation?.mode ?? "foreground"}
                        onChange={(e) => store.setCreationMode(e.target.value as SessionMode)}
                        className="h-7 w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      >
                        <option value="foreground">Foreground</option>
                        <option value="background">Background</option>
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="system-prompt"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        System prompt
                      </label>
                      <textarea
                        id="system-prompt"
                        rows={2}
                        disabled={createLocked}
                        value={creation?.system_prompt ?? ""}
                        onChange={(e) => store.setCreationField("system_prompt", e.target.value)}
                        className="w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 py-1 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      />
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="reasoning"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        Reasoning effort (optional)
                      </label>
                      <input
                        id="reasoning"
                        disabled={createLocked}
                        value={creation?.reasoning_effort ?? ""}
                        onChange={(e) => store.setCreationField("reasoning_effort", e.target.value)}
                        className="h-7 w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      />
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="configuration-overrides"
                        className="block text-[11px] font-medium text-neutral-700"
                      >
                        Configuration overrides (JSON)
                      </label>
                      <textarea
                        id="configuration-overrides"
                        rows={3}
                        spellCheck={false}
                        disabled={createLocked}
                        value={creation?.configuration ?? ""}
                        onChange={(e) => store.setCreationField("configuration", e.target.value)}
                        className="font-mono-code w-full rounded-md border border-neutral-200 bg-neutral-50 px-2 py-1 text-[11px] text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-50"
                      />
                    </div>

                    <button
                      id="create"
                      type="submit"
                      disabled={
                        createLocked ||
                        !creation ||
                        !creation.model ||
                        !creation.models.includes(creation.model)
                      }
                      className="h-7 w-full rounded-md bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Create Session
                    </button>
                  </form>

                  <pre
                    id="create-payload"
                    hidden={!createAttempt}
                    className="font-mono-code max-h-32 overflow-auto rounded-md border border-neutral-200 bg-neutral-50 p-2 text-[10px] text-neutral-700"
                  >
                    {createAttempt ? formatRequestDescriptor(createAttempt.request) : ""}
                  </pre>

                  <div className="flex flex-wrap gap-1.5">
                    <button
                      id="retry-create"
                      type="button"
                      hidden={!showCreateRetry}
                      onClick={() => store.retryWrite("create")}
                      className="rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
                    >
                      Retry original creation
                    </button>
                    <button
                      id="edit-create"
                      type="button"
                      hidden={!showCreateRetry}
                      onClick={() => store.editWrite("create")}
                      className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                    >
                      Edit creation
                    </button>
                  </div>
                </section>
              )}
            </div>
          )}

          {/* Sessions list grouped into Needs Attention, Foreground, and Background */}
          <section aria-label="Sessions" className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                Sessions
              </h2>
              {state.sessions.length > 0 && (
                <span className="text-[11px] text-neutral-400">{state.sessions.length}</span>
              )}
            </div>
            {state.sessions.length === 0 ? (
              <p className="rounded-md border border-dashed border-neutral-200 px-2.5 py-2 text-xs text-neutral-500">
                {state.runtimeId === null
                  ? "Select a Runtime to list Sessions."
                  : "No saved Sessions yet."}
              </p>
            ) : (
              <div className="space-y-3">
                {groups.attention.length > 0 && (
                  <div data-session-group="attention" className="space-y-1">
                    <div className="flex items-center justify-between px-1">
                      <h3 className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-amber-700">
                        <AlertCircle className="h-3 w-3" />
                        Needs Attention
                      </h3>
                      <span className="rounded-full bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                        {groups.attention.length}
                      </span>
                    </div>
                    <ul className="space-y-1">
                      {groups.attention.map((item) => (
                        <li key={`attention-${item.session_id}`}>
                          <SidebarSessionRow
                            item={item}
                            selected={item.session_id === state.sessionId}
                            isChild={getSubagentMeta(item.metadata) !== null}
                            onSelect={(sid) => {
                              onSelectAttentionSession(sid);
                              onCloseMobile();
                            }}
                          />
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {groups.foreground.length > 0 && (
                  <div data-session-group="foreground" className="space-y-1">
                    <div className="flex items-center justify-between px-1">
                      <h3 className="text-[10px] font-semibold uppercase tracking-wider text-neutral-500">
                        Foreground
                      </h3>
                      <span className="text-[10px] text-neutral-400">
                        {groups.foreground.length}
                      </span>
                    </div>
                    <SidebarTreeList
                      nodes={groups.foreground}
                      selectedId={state.sessionId}
                      onSelect={(sid) => {
                        onSelectSession(sid);
                        onCloseMobile();
                      }}
                    />
                  </div>
                )}

                {groups.background.length > 0 && (
                  <div data-session-group="background" className="space-y-1">
                    <div className="flex items-center justify-between px-1">
                      <h3 className="text-[10px] font-semibold uppercase tracking-wider text-neutral-500">
                        Background
                      </h3>
                      <span className="text-[10px] text-neutral-400">
                        {groups.background.length}
                      </span>
                    </div>
                    <SidebarTreeList
                      nodes={groups.background}
                      selectedId={state.sessionId}
                      onSelect={(sid) => {
                        onSelectSession(sid);
                        onCloseMobile();
                      }}
                    />
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Observation stream controls */}
          <section
            aria-label="Live observation"
            className="space-y-2 rounded-lg border border-neutral-200 bg-white p-2.5"
          >
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
              <Radio className="h-3 w-3" />
              Observation
            </div>
            <p
              id="stream-status"
              aria-live="polite"
              data-state={state.streamState}
              className={`rounded-md border px-2 py-1.5 text-[11px] leading-relaxed break-words ${STREAM_BADGE[state.streamState]}`}
            >
              {`${state.streamState}: ${state.streamMessage}`}
            </p>
            <div className="flex flex-wrap gap-1.5">
              <button
                id="reconnect"
                type="button"
                disabled={!state.canReconnect}
                onClick={() => store.reconnectObservation()}
                className="flex-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Reconnect observation
              </button>
              <button
                id="stop-stream"
                type="button"
                disabled={!state.canStopStream}
                onClick={() => store.stopObservation()}
                className="flex-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Stop observation
              </button>
            </div>
          </section>

          <p className="px-1 text-[11px] leading-relaxed text-neutral-400">
            Token stays in page memory only. Reloading clears token, drafts and retry details.
          </p>
        </div>
      </aside>
    </>
  );
}
