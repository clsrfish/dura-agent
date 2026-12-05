import {
  AlertCircle,
  Archive,
  ArchiveRestore,
  Check,
  Pencil,
  Plus,
  Search,
  X,
} from "lucide-react";
import { type FormEvent, useMemo, useState } from "react";
import { formatModelSelector } from "../api/modelFormat";
import type { ModelResource, SessionExecutionState, SessionSummary, StatusState } from "../api/types";
import type { ConnectionSummary } from "../state/ConnectionManager";
import {
  getSessionTitle,
  getSubagentMeta,
  groupSidebarSessions,
  isArchivedSession,
} from "../state/sessionTree";
import type { WebClientViewState } from "../state/WebClientStore";

interface SidebarProps {
  state: WebClientViewState;
  connections: ConnectionSummary[];
  onSwitchConnection: (id: string) => void;
  open: boolean;
  onNewSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onSelectAttentionSession: (sessionId: string) => void;
  onSearchChange: (query: string) => void;
  onToggleArchived: (include: boolean) => void;
  onRenameSession: (sessionId: string, title: string) => Promise<boolean>;
  onArchiveSession: (sessionId: string) => Promise<boolean>;
  onUnarchiveSession: (sessionId: string) => Promise<boolean>;
  onCloseMobile: () => void;
}

const RUNTIME_DOT: Record<StatusState, string> = {
  disconnected: "bg-neutral-400",
  loading: "bg-amber-500 animate-pulse",
  ready: "bg-emerald-500",
  empty: "bg-neutral-400",
  unauthorized: "bg-red-500",
  unavailable: "bg-red-500",
  "invalid-response": "bg-red-500",
  error: "bg-red-500",
};

const EXEC_STATE_STYLE: Record<SessionExecutionState, string> = {
  running: "bg-emerald-50 text-emerald-700",
  waiting: "bg-amber-50 text-amber-700",
  idle: "bg-neutral-100 text-neutral-600",
};

function SidebarSessionRow({
  item,
  selected,
  busy,
  modelResources,
  onSelect,
  onRename,
  onArchive,
  onUnarchive,
}: {
  item: SessionSummary;
  selected: boolean;
  busy: boolean;
  modelResources: readonly ModelResource[];
  onSelect: (sessionId: string) => void;
  onRename: (sessionId: string, title: string) => Promise<boolean>;
  onArchive: (sessionId: string) => Promise<boolean>;
  onUnarchive: (sessionId: string) => Promise<boolean>;
}) {
  const title = getSessionTitle(item.metadata);
  const subagent = getSubagentMeta(item.metadata);
  const archived = isArchivedSession(item);
  const [renaming, setRenaming] = useState(false);
  const [draftTitle, setDraftTitle] = useState("");

  const startRename = () => {
    setDraftTitle(title ?? "");
    setRenaming(true);
  };

  const cancelRename = () => {
    setRenaming(false);
    setDraftTitle("");
  };

  const handleRenameSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = draftTitle.trim();
    if (!trimmed) return;
    const ok = await onRename(item.session_id, trimmed);
    if (ok) {
      setRenaming(false);
      setDraftTitle("");
    }
  };

  if (renaming) {
    return (
      <form
        data-rename-form={item.session_id}
        onSubmit={(event) => void handleRenameSubmit(event)}
        className="flex w-full items-center gap-1 rounded-lg border border-neutral-300 bg-white px-2 py-1.5"
      >
        <input
          data-rename-input={item.session_id}
          type="text"
          value={draftTitle}
          autoFocus
          disabled={busy}
          aria-label={`Rename ${item.session_id}`}
          placeholder="Session title"
          onChange={(e) => setDraftTitle(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              e.preventDefault();
              cancelRename();
            }
          }}
          className="min-w-0 flex-1 bg-transparent text-xs text-neutral-900 placeholder:text-neutral-400 focus:outline-none"
        />
        <button
          type="submit"
          data-rename-save={item.session_id}
          disabled={busy || !draftTitle.trim()}
          aria-label="Save title"
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-emerald-700 hover:bg-emerald-50 disabled:opacity-40"
        >
          <Check className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          data-rename-cancel={item.session_id}
          disabled={busy}
          onClick={cancelRename}
          aria-label="Cancel rename"
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-neutral-500 hover:bg-neutral-100 disabled:opacity-40"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </form>
    );
  }

  return (
    <div
      className={`group flex w-full items-start gap-1 rounded-lg transition-colors ${
        selected
          ? "bg-neutral-900 text-white"
          : "text-neutral-700 hover:bg-neutral-200/60"
      }`}
    >
      <button
        type="button"
        data-session-item={item.session_id}
        aria-current={selected ? "true" : undefined}
        onClick={() => onSelect(item.session_id)}
        className="flex min-w-0 flex-1 items-start justify-between gap-2 px-2.5 py-1.5 text-left text-xs"
      >
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            {item.needs_attention && !archived && (
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500"
                title="Needs attention"
              />
            )}
            <span className="truncate font-medium">{title ?? item.session_id}</span>
            {archived && (
              <span
                data-archived-badge={item.session_id}
                className={`shrink-0 rounded px-1 py-0.5 text-[9px] font-medium uppercase ${
                  selected
                    ? "bg-white/15 text-neutral-200"
                    : "bg-neutral-200 text-neutral-600"
                }`}
              >
                Archived
              </span>
            )}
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
              {[
                subagent?.name,
                item.model ? formatModelSelector(item.model, modelResources) : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          )}
        </div>
        {item.execution_state && !archived && (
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

      <div className="flex shrink-0 items-center gap-0.5 pr-1 pt-1">
        <button
          type="button"
          data-rename-session={item.session_id}
          disabled={busy}
          onClick={startRename}
          aria-label={`Rename session ${item.session_id}`}
          title="Rename session"
          className={`inline-flex h-6 w-6 items-center justify-center rounded transition-colors disabled:opacity-40 ${
            selected
              ? "text-neutral-300 hover:bg-white/15 hover:text-white"
              : "text-neutral-400 hover:bg-neutral-200 hover:text-neutral-800"
          }`}
        >
          <Pencil className="h-3 w-3" />
        </button>
        {archived ? (
          <button
            type="button"
            data-unarchive-session={item.session_id}
            disabled={busy}
            onClick={() => void onUnarchive(item.session_id)}
            aria-label={`Restore session ${item.session_id}`}
            title="Restore session"
            className={`inline-flex h-6 w-6 items-center justify-center rounded transition-colors disabled:opacity-40 ${
              selected
                ? "text-neutral-300 hover:bg-white/15 hover:text-white"
                : "text-neutral-400 hover:bg-neutral-200 hover:text-neutral-800"
            }`}
          >
            <ArchiveRestore className="h-3 w-3" />
          </button>
        ) : (
          <button
            type="button"
            data-archive-session={item.session_id}
            disabled={busy}
            onClick={() => void onArchive(item.session_id)}
            aria-label={`Archive session ${item.session_id}`}
            title="Archive session"
            className={`inline-flex h-6 w-6 items-center justify-center rounded transition-colors disabled:opacity-40 ${
              selected
                ? "text-neutral-300 hover:bg-white/15 hover:text-white"
                : "text-neutral-400 hover:bg-neutral-200 hover:text-neutral-800"
            }`}
          >
            <Archive className="h-3 w-3" />
          </button>
        )}
      </div>
    </div>
  );
}

export function Sidebar({
  state,
  connections,
  onSwitchConnection,
  open,
  onNewSession,
  onSelectSession,
  onSelectAttentionSession,
  onSearchChange,
  onToggleArchived,
  onRenameSession,
  onArchiveSession,
  onUnarchiveSession,
  onCloseMobile,
}: SidebarProps) {
  const groups = useMemo(() => groupSidebarSessions(state.sessions), [state.sessions]);
  const pendingSet = useMemo(
    () => new Set(state.lifecyclePendingIds),
    [state.lifecyclePendingIds],
  );

  return (
    <>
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

        <div className="flex-1 space-y-3 overflow-y-auto p-3">
          {connections.length > 1 && (
            <div
              id="sidebar-runtime-switcher"
              role="tablist"
              aria-label="Connected Runtimes"
              className="flex flex-wrap gap-1 border-b border-neutral-200/80 pb-2.5"
            >
              {connections.map((conn) => (
                <button
                  key={conn.id}
                  type="button"
                  role="tab"
                  aria-selected={conn.active}
                  data-sidebar-runtime={conn.id}
                  onClick={() => onSwitchConnection(conn.id)}
                  className={`inline-flex max-w-full items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                    conn.active
                      ? "border-neutral-900 bg-neutral-900 text-white"
                      : "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-100"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${RUNTIME_DOT[conn.statusState]}`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{conn.label}</span>
                  {conn.attentionCount > 0 && (
                    <span
                      className={`inline-flex min-w-[1rem] items-center justify-center rounded-full px-1 text-[9px] font-semibold ${
                        conn.active
                          ? "bg-amber-400 text-neutral-950"
                          : "bg-amber-100 text-amber-900"
                      }`}
                    >
                      {conn.attentionCount}
                    </span>
                  )}
                </button>
              ))}
            </div>
          )}

          {state.connected && (
            <div className="space-y-2">
              <button
                id="quick-new-session"
                type="button"
                onClick={() => {
                  onNewSession();
                  onCloseMobile();
                }}
                className="inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white shadow-xs transition-colors hover:bg-neutral-800"
              >
                <Plus className="h-3.5 w-3.5" />
                New Session
              </button>

              <div className="relative">
                <Search
                  className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-neutral-400"
                  aria-hidden="true"
                />
                <input
                  id="session-search"
                  type="search"
                  value={state.searchQuery}
                  onChange={(e) => onSearchChange(e.target.value)}
                  placeholder="Search sessions…"
                  aria-label="Search sessions"
                  className="h-8 w-full rounded-lg border border-neutral-200 bg-white pl-8 pr-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
                />
              </div>

              <button
                id="toggle-archived"
                type="button"
                aria-pressed={state.includeArchived}
                onClick={() => onToggleArchived(!state.includeArchived)}
                className={`inline-flex h-7 w-full items-center justify-between rounded-md border px-2.5 text-[11px] font-medium transition-colors ${
                  state.includeArchived
                    ? "border-neutral-900 bg-neutral-900 text-white"
                    : "border-neutral-200 bg-white text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
                }`}
              >
                <span className="inline-flex items-center gap-1.5">
                  <Archive className="h-3 w-3" />
                  Show archived
                </span>
                <span>{state.includeArchived ? "On" : "Off"}</span>
              </button>
            </div>
          )}

          <section aria-label="Sessions" className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                Sessions
              </h2>
              {groups.foreground.length > 0 && (
                <span className="text-[11px] text-neutral-400">{groups.foreground.length}</span>
              )}
            </div>
            {groups.foreground.length === 0 && groups.attention.length === 0 ? (
              <p className="rounded-md border border-dashed border-neutral-200 px-2.5 py-2 text-xs text-neutral-500">
                {state.searchQuery.trim()
                  ? "No matching Sessions."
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
                            busy={pendingSet.has(item.session_id)}
                            modelResources={state.creation?.modelResources ?? []}
                            onSelect={(sid) => {
                              onSelectAttentionSession(sid);
                              onCloseMobile();
                            }}
                            onRename={onRenameSession}
                            onArchive={onArchiveSession}
                            onUnarchive={onUnarchiveSession}
                          />
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {groups.foreground.length > 0 && (
                  <ul data-session-list="sessions" className="space-y-1">
                    {groups.foreground.map((node) => (
                      <li key={node.session.session_id}>
                        <SidebarSessionRow
                          item={node.session}
                          selected={node.session.session_id === state.sessionId}
                          busy={pendingSet.has(node.session.session_id)}
                          modelResources={state.creation?.modelResources ?? []}
                          onSelect={(sid) => {
                            onSelectSession(sid);
                            onCloseMobile();
                          }}
                          onRename={onRenameSession}
                          onArchive={onArchiveSession}
                          onUnarchive={onUnarchiveSession}
                        />
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </section>
        </div>
      </aside>
    </>
  );
}
