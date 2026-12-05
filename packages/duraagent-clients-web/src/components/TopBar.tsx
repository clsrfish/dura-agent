import {
  Bell,
  BellOff,
  Check,
  ChevronDown,
  LogOut,
  PanelLeft,
  Pencil,
  Plus,
  Puzzle,
  RefreshCw,
  X,
} from "lucide-react";
import { type FormEvent, useEffect, useRef, useState } from "react";
import type { StatusState } from "../api/types";
import {
  type ConnectionSummary,
  type CrossRuntimeAttentionItem,
  formatConnectionHost,
} from "../state/ConnectionManager";
import { getSessionTitle, getSubagentMeta, isBackgroundSession } from "../state/sessionTree";
import type { WebClientViewState } from "../state/WebClientStore";

interface TopBarProps {
  connections: ConnectionSummary[];
  activeConnectionId: string | null;
  attentionItems: CrossRuntimeAttentionItem[];
  state: WebClientViewState;
  onConnect: (token: string, serviceUrl: string, label?: string) => string | null;
  onSwitchConnection: (id: string) => void;
  onRenameConnection: (id: string, label: string) => void;
  onRefreshConnection: (id?: string) => void;
  onDisconnectConnection: (id?: string) => void;
  onJumpToAttention: (connectionId: string, sessionId: string) => void;
  onToggleNotifications: () => void;
  onOpenExtensions: () => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
}

const STATUS_DOT: Record<StatusState, string> = {
  disconnected: "bg-neutral-400",
  loading: "bg-amber-500 animate-pulse",
  ready: "bg-emerald-500",
  empty: "bg-neutral-400",
  unauthorized: "bg-red-500",
  unavailable: "bg-red-500",
  "invalid-response": "bg-red-500",
  error: "bg-red-500",
};

interface RuntimeRenameFormProps {
  initialLabel: string;
  serviceUrl: string;
  ariaLabel: string;
  compact?: boolean;
  inverted?: boolean;
  onSave: (label: string) => void;
  onCancel: () => void;
}

function RuntimeRenameForm({
  initialLabel,
  serviceUrl,
  ariaLabel,
  compact = false,
  inverted = false,
  onSave,
  onCancel,
}: RuntimeRenameFormProps) {
  const defaultHost = formatConnectionHost(serviceUrl);
  const [draft, setDraft] = useState(initialLabel === defaultHost ? "" : initialLabel);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    onSave(draft);
  };

  return (
    <form onSubmit={handleSubmit} className="flex min-w-0 flex-1 items-center gap-1">
      <input
        type="text"
        autoFocus
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        placeholder={defaultHost}
        aria-label={ariaLabel}
        className={`${compact ? "h-6 rounded px-1.5" : "h-7 rounded-md px-2"} min-w-0 flex-1 border border-neutral-300 bg-white text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-500 focus:outline-none`}
      />
      <button
        type="submit"
        aria-label="Save runtime name"
        className={`inline-flex ${compact ? "h-6 w-6 rounded hover:bg-neutral-700" : "h-7 w-7 rounded-md hover:bg-neutral-800"} shrink-0 items-center justify-center bg-neutral-900 text-white`}
      >
        <Check className={compact ? "h-3 w-3" : "h-3.5 w-3.5"} />
      </button>
      <button
        type="button"
        aria-label="Cancel rename"
        onClick={onCancel}
        className={`inline-flex ${compact ? "h-6 w-6 rounded" : "h-7 w-7 rounded-md border border-neutral-200"} shrink-0 items-center justify-center ${
          inverted
            ? "text-neutral-300 hover:bg-white/15 hover:text-white"
            : "text-neutral-500 hover:bg-neutral-100 hover:text-neutral-800"
        }`}
      >
        <X className={compact ? "h-3 w-3" : "h-3.5 w-3.5"} />
      </button>
    </form>
  );
}

interface AddConnectionFormProps {
  onConnect: (token: string, serviceUrl: string, label?: string) => string | null;
  onSuccess: () => void;
  onCancel: () => void;
}

function AddConnectionForm({ onConnect, onSuccess, onCancel }: AddConnectionFormProps) {
  const [url, setUrl] = useState("");
  const [label, setLabel] = useState("");
  const [token, setToken] = useState("");
  const [error, setError] = useState("");

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const submittedToken = token;
    setToken("");
    const result = onConnect(submittedToken, url, label);
    if (result) {
      setError(result);
      return;
    }
    onSuccess();
  };

  return (
    <form id="add-connection-form" onSubmit={handleSubmit} className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-semibold text-neutral-800">Add Runtime connection</span>
        <button
          type="button"
          aria-label="Cancel adding connection"
          onClick={onCancel}
          className="inline-flex h-5 w-5 items-center justify-center rounded text-neutral-400 hover:bg-neutral-100 hover:text-neutral-700"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
      <input
        id="add-service-url"
        type="url"
        required
        value={url}
        onChange={(e) => setUrl(e.target.value)}
        placeholder="http://127.0.0.1:8001"
        aria-label="Runtime Service URL"
        className="font-mono-code h-8 w-full rounded-md border border-neutral-200 bg-white px-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
      />
      <input
        id="add-connection-label"
        type="text"
        value={label}
        onChange={(e) => setLabel(e.target.value)}
        placeholder="Name (optional)"
        aria-label="Runtime name (optional)"
        className="h-8 w-full rounded-md border border-neutral-200 bg-white px-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
      />
      <input
        id="add-token"
        type="password"
        autoComplete="off"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        placeholder="Bearer token (optional for local dev)"
        aria-label="Runtime Bearer token"
        className="font-mono-code h-8 w-full rounded-md border border-neutral-200 bg-white px-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
      />
      {error && (
        <p role="alert" className="text-[11px] text-red-600 break-words">
          {error}
        </p>
      )}
      <button
        id="add-connection-submit"
        type="submit"
        className="inline-flex h-8 w-full items-center justify-center rounded-md bg-neutral-900 px-2.5 text-xs font-medium text-white hover:bg-neutral-800"
      >
        Connect Runtime
      </button>
    </form>
  );
}

export function TopBar({
  connections,
  activeConnectionId,
  attentionItems,
  state,
  onConnect,
  onSwitchConnection,
  onRenameConnection,
  onRefreshConnection,
  onDisconnectConnection,
  onJumpToAttention,
  onToggleNotifications,
  onOpenExtensions,
  sidebarOpen,
  onToggleSidebar,
}: TopBarProps) {
  const [attentionOpen, setAttentionOpen] = useState(false);
  const [connectionOpen, setConnectionOpen] = useState(false);
  const [addingConnection, setAddingConnection] = useState(false);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const attentionRef = useRef<HTMLDivElement | null>(null);
  const connectionRef = useRef<HTMLDivElement | null>(null);

  const activeConnection =
    connections.find((item) => item.id === activeConnectionId) ?? null;
  const hasMultipleConnections = connections.length > 1;

  const closeConnectionPopover = () => {
    setConnectionOpen(false);
    setAddingConnection(false);
    setRenamingId(null);
  };

  useEffect(() => {
    if (!attentionOpen && !connectionOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (renamingId !== null) {
        setRenamingId(null);
        return;
      }
      setAttentionOpen(false);
      closeConnectionPopover();
    };
    const onPointerDown = (event: MouseEvent) => {
      if (attentionRef.current && !attentionRef.current.contains(event.target as Node)) {
        setAttentionOpen(false);
      }
      if (connectionRef.current && !connectionRef.current.contains(event.target as Node)) {
        closeConnectionPopover();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [attentionOpen, connectionOpen, renamingId]);

  useEffect(() => {
    if (!state.connected) {
      setAttentionOpen(false);
      closeConnectionPopover();
    }
  }, [state.connected]);

  const handleSaveRename = (id: string, label: string) => {
    onRenameConnection(id, label);
    setRenamingId(null);
  };

  return (
    <header className="shrink-0 border-b border-neutral-200/80 bg-white">
      <div className="flex h-12 items-center justify-between gap-2 px-3">
        <div className="flex min-w-0 items-center gap-2">
          {state.connected && (
            <button
              type="button"
              onClick={onToggleSidebar}
              aria-label="Toggle sidebar"
              aria-expanded={sidebarOpen}
              title="Toggle sidebar (Ctrl/Cmd+B)"
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          )}
          <h1
            className={`shrink-0 text-sm font-semibold tracking-tight text-neutral-900 ${
              state.connected ? "hidden sm:block" : ""
            }`}
          >
            DuraAgent
          </h1>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {state.connected && (
            <>
              <div ref={connectionRef} className="relative">
                <button
                  id="connection-button"
                  type="button"
                  aria-label="Connection"
                  aria-expanded={connectionOpen}
                  onClick={() => setConnectionOpen((prev) => !prev)}
                  className="inline-flex h-8 max-w-[190px] items-center gap-1.5 rounded-md border border-neutral-200/80 bg-white px-2 text-xs text-neutral-700 hover:bg-neutral-50"
                >
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[state.statusState]}`}
                    aria-hidden="true"
                  />
                  <span className="hidden md:inline truncate font-mono-code text-[11px]">
                    {activeConnection?.label || formatConnectionHost(state.serviceUrl)}
                  </span>
                  {hasMultipleConnections && (
                    <span
                      id="connection-count"
                      className="inline-flex min-w-[1.1rem] items-center justify-center rounded-full bg-neutral-100 px-1 py-0.5 text-[10px] font-semibold text-neutral-600"
                    >
                      {connections.length}
                    </span>
                  )}
                  <ChevronDown className="h-3 w-3 shrink-0 text-neutral-400" />
                </button>

                {connectionOpen && (
                  <section
                    aria-label="Connection"
                    className="fixed right-3 top-14 z-50 w-[min(20rem,calc(100vw-1.5rem))] rounded-xl border border-neutral-200 bg-white p-3 shadow-lg sm:absolute sm:right-0 sm:top-full sm:mt-1.5"
                  >
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-neutral-900">
                          {hasMultipleConnections
                            ? `Connections (${connections.length})`
                            : "Service connection"}
                        </span>
                        <span className="inline-flex items-center gap-1.5 text-[11px] text-neutral-500">
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${STATUS_DOT[state.statusState]}`}
                          />
                          {state.statusState}
                        </span>
                      </div>

                      {hasMultipleConnections && (
                        <ul
                          aria-label="Connected Runtimes"
                          className="max-h-44 space-y-1 overflow-y-auto border-b border-neutral-100 pb-2"
                        >
                          {connections.map((conn) => (
                            <li
                              key={conn.id}
                              data-connection-item={conn.id}
                              className={`flex items-center gap-1 rounded-lg border px-1.5 py-1 transition-colors ${
                                conn.active
                                  ? "border-neutral-900 bg-neutral-900 text-white"
                                  : "border-neutral-200/80 bg-neutral-50/70 text-neutral-800 hover:bg-neutral-100"
                              }`}
                            >
                              {renamingId === conn.id ? (
                                <RuntimeRenameForm
                                  initialLabel={conn.label}
                                  serviceUrl={conn.serviceUrl}
                                  ariaLabel={`Name for ${conn.label}`}
                                  compact
                                  inverted={conn.active}
                                  onSave={(label) => handleSaveRename(conn.id, label)}
                                  onCancel={() => setRenamingId(null)}
                                />
                              ) : (
                                <>
                                  <button
                                    type="button"
                                    data-switch-connection={conn.id}
                                    aria-current={conn.active ? "true" : undefined}
                                    onClick={() => {
                                      onSwitchConnection(conn.id);
                                      closeConnectionPopover();
                                    }}
                                    className="flex min-w-0 flex-1 items-center gap-2 px-1 py-0.5 text-left"
                                  >
                                    <span
                                      className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[conn.statusState]}`}
                                      aria-hidden="true"
                                    />
                                    <span className="min-w-0 flex-1">
                                      <span className="block truncate text-xs font-medium">
                                        {conn.label}
                                      </span>
                                      <span
                                        className={`font-mono-code block truncate text-[10px] ${
                                          conn.active ? "text-neutral-300" : "text-neutral-500"
                                        }`}
                                      >
                                        {formatConnectionHost(conn.serviceUrl)} · {conn.sessionCount}
                                      </span>
                                    </span>
                                    {conn.active && (
                                      <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                    )}
                                  </button>
                                  <button
                                    type="button"
                                    data-rename-connection={conn.id}
                                    aria-label={`Rename ${conn.label}`}
                                    title={`Rename ${conn.label}`}
                                    onClick={() => setRenamingId(conn.id)}
                                    className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded transition-colors ${
                                      conn.active
                                        ? "text-neutral-300 hover:bg-white/15 hover:text-white"
                                        : "text-neutral-400 hover:bg-neutral-200 hover:text-neutral-800"
                                    }`}
                                  >
                                    <Pencil className="h-3 w-3" />
                                  </button>
                                  <button
                                    type="button"
                                    data-disconnect-connection={conn.id}
                                    aria-label={`Disconnect ${conn.label}`}
                                    title={`Disconnect ${conn.label}`}
                                    onClick={() => onDisconnectConnection(conn.id)}
                                    className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded transition-colors ${
                                      conn.active
                                        ? "text-neutral-300 hover:bg-white/15 hover:text-white"
                                        : "text-neutral-400 hover:bg-neutral-200 hover:text-red-600"
                                    }`}
                                  >
                                    <LogOut className="h-3 w-3" />
                                  </button>
                                </>
                              )}
                            </li>
                          ))}
                        </ul>
                      )}

                      {!hasMultipleConnections && activeConnection && (
                        renamingId === activeConnection.id ? (
                          <RuntimeRenameForm
                            initialLabel={activeConnection.label}
                            serviceUrl={activeConnection.serviceUrl}
                            ariaLabel="Runtime name"
                            onSave={(label) => handleSaveRename(activeConnection.id, label)}
                            onCancel={() => setRenamingId(null)}
                          />
                        ) : (
                          <div className="flex items-center justify-between gap-1.5 rounded-md border border-neutral-200/70 bg-neutral-50 px-2 py-1.5">
                            <span className="truncate text-xs font-medium text-neutral-800">
                              {activeConnection.label}
                            </span>
                            <button
                              type="button"
                              data-rename-connection={activeConnection.id}
                              aria-label={`Rename ${activeConnection.label}`}
                              title="Name this Runtime"
                              onClick={() => setRenamingId(activeConnection.id)}
                              className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded text-neutral-400 hover:bg-neutral-200/80 hover:text-neutral-800"
                            >
                              <Pencil className="h-3 w-3" />
                            </button>
                          </div>
                        )
                      )}

                      <p className="font-mono-code truncate rounded-md bg-neutral-50 px-2 py-1.5 text-[11px] text-neutral-700 border border-neutral-200/70">
                        {state.serviceUrl}
                      </p>
                      <p className="text-[11px] leading-relaxed text-neutral-500 break-words">
                        {state.statusMessage}
                      </p>
                      <div className="flex items-center gap-1.5">
                        <button
                          id="refresh"
                          type="button"
                          aria-label="Refresh"
                          title="Refresh sessions"
                          disabled={!state.connected}
                          onClick={() => {
                            closeConnectionPopover();
                            onRefreshConnection();
                          }}
                          className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 hover:text-neutral-900 disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          Refresh
                        </button>
                        <button
                          id="disconnect"
                          type="button"
                          onClick={() => {
                            closeConnectionPopover();
                            onDisconnectConnection();
                          }}
                          className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 hover:text-red-600"
                        >
                          <LogOut className="h-3.5 w-3.5" />
                          Disconnect
                        </button>
                      </div>

                      <div className="border-t border-neutral-100 pt-2">
                        {!addingConnection ? (
                          <button
                            id="add-connection-toggle"
                            type="button"
                            onClick={() => setAddingConnection(true)}
                            className="inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-md border border-dashed border-neutral-300 bg-neutral-50/70 px-2.5 text-xs font-medium text-neutral-700 hover:border-neutral-400 hover:bg-neutral-100 hover:text-neutral-900"
                          >
                            <Plus className="h-3.5 w-3.5" />
                            Add connection
                          </button>
                        ) : (
                          <AddConnectionForm
                            onConnect={onConnect}
                            onSuccess={closeConnectionPopover}
                            onCancel={() => setAddingConnection(false)}
                          />
                        )}
                      </div>
                    </div>
                  </section>
                )}
              </div>

              <button
                id="extensions-button"
                type="button"
                aria-label="Extensions"
                title="Manage Runtime extensions"
                onClick={onOpenExtensions}
                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-neutral-200/80 bg-white px-2 text-xs font-medium text-neutral-600 transition-colors hover:bg-neutral-50 hover:text-neutral-900"
              >
                <Puzzle className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden sm:inline">Extensions</span>
              </button>

              <div ref={attentionRef} className="relative">
                <button
                  id="attention-button"
                  type="button"
                  aria-label="Needs Attention queue"
                  aria-expanded={attentionOpen}
                  onClick={() => setAttentionOpen((prev) => !prev)}
                  className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition-colors ${
                    attentionItems.length > 0
                      ? "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100/80"
                      : "border-neutral-200/80 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
                  }`}
                >
                  <Bell className="h-3.5 w-3.5 shrink-0" />
                  <span
                    id="attention-count"
                    className={`inline-flex min-w-[1.15rem] items-center justify-center rounded-full px-1 py-0.5 text-[10px] font-semibold ${
                      attentionItems.length > 0
                        ? "bg-amber-600 text-white"
                        : "bg-neutral-100 text-neutral-500"
                    }`}
                  >
                    {attentionItems.length}
                  </span>
                </button>

                {attentionOpen && (
                  <section
                    id="attention-popover"
                    aria-label="Needs Attention queue"
                    className="fixed right-3 top-14 z-50 w-[min(22rem,calc(100vw-1.5rem))] rounded-xl border border-neutral-200 bg-white p-3 shadow-lg sm:absolute sm:right-0 sm:top-full sm:mt-1.5"
                  >
                    <div className="mb-2 flex items-center justify-between gap-2 border-b border-neutral-100 pb-2">
                      <h2 className="text-xs font-semibold text-neutral-900">
                        Needs Attention ({attentionItems.length})
                      </h2>
                      <button
                        type="button"
                        aria-label="Close Needs Attention queue"
                        onClick={() => setAttentionOpen(false)}
                        className="inline-flex h-6 w-6 items-center justify-center rounded text-neutral-400 hover:bg-neutral-100 hover:text-neutral-800"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-neutral-200/70 bg-neutral-50/80 px-2.5 py-1.5 text-[11px]">
                      <div className="flex min-w-0 items-center gap-1.5 text-neutral-700">
                        {state.notificationsEnabled ? (
                          <Bell className="h-3.5 w-3.5 shrink-0 text-emerald-600" aria-hidden="true" />
                        ) : (
                          <BellOff className="h-3.5 w-3.5 shrink-0 text-neutral-400" aria-hidden="true" />
                        )}
                        <span className="truncate font-medium">
                          {state.notificationPermission === "unsupported"
                            ? "Browser alerts unavailable"
                            : state.notificationPermission === "denied"
                              ? "Browser alerts blocked"
                              : "Browser alerts (unfocused tab)"}
                        </span>
                      </div>
                      <button
                        id="notifications-toggle"
                        type="button"
                        aria-pressed={state.notificationsEnabled}
                        data-notification-permission={state.notificationPermission}
                        disabled={
                          state.notificationPermission === "unsupported" ||
                          state.notificationPermission === "denied"
                        }
                        onClick={onToggleNotifications}
                        className={`shrink-0 rounded-md border px-2 py-0.5 text-[10px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                          state.notificationsEnabled
                            ? "border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100"
                            : "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-100"
                        }`}
                      >
                        {state.notificationsEnabled ? "On" : "Off"}
                      </button>
                    </div>

                    {attentionItems.length === 0 ? (
                      <p className="py-3 text-center text-xs text-neutral-500">
                        All clear — no sessions currently need attention.
                      </p>
                    ) : (
                      <ul className="max-h-72 space-y-1.5 overflow-y-auto">
                        {attentionItems.map(({ connectionId, connectionLabel, session: item }) => {
                          const title = getSessionTitle(item.metadata);
                          const subagent = getSubagentMeta(item.metadata);
                          const isBg = isBackgroundSession(item);
                          const waitingCount = item.waiting_call_count ?? 0;
                          return (
                            <li key={`${connectionId}:${item.session_id}`}>
                              <button
                                type="button"
                                onClick={() => {
                                  setAttentionOpen(false);
                                  onJumpToAttention(connectionId, item.session_id);
                                }}
                                className="flex w-full flex-col gap-1 rounded-lg border border-amber-200/80 bg-amber-50/40 px-2.5 py-2 text-left transition-colors hover:bg-amber-50"
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="truncate text-xs font-semibold text-neutral-900">
                                    {title ?? item.session_id}
                                  </span>
                                  <span className="shrink-0 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-900">
                                    {waitingCount > 0 ? `${waitingCount} waiting` : "attention"}
                                  </span>
                                </div>
                                {title && (
                                  <span className="font-mono-code truncate text-[10px] text-neutral-500">
                                    {item.session_id}
                                  </span>
                                )}
                                <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-neutral-600">
                                  {hasMultipleConnections && (
                                    <span className="font-mono-code rounded bg-neutral-100 px-1.5 py-0.5 border border-neutral-200 text-neutral-700">
                                      {connectionLabel}
                                    </span>
                                  )}
                                  <span className="rounded bg-white px-1.5 py-0.5 border border-neutral-200">
                                    {isBg ? "background" : "foreground"}
                                  </span>
                                  {subagent && (
                                    <span className="rounded bg-sky-50 px-1.5 py-0.5 border border-sky-200 text-sky-800">
                                      {subagent.name ? `child: ${subagent.name}` : "child"}
                                    </span>
                                  )}
                                  {item.last_wake_source && (
                                    <span className="font-mono-code truncate text-neutral-500">
                                      {`wake: ${item.last_wake_source}`}
                                    </span>
                                  )}
                                </div>
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </section>
                )}
              </div>
            </>
          )}
        </div>
      </div>
      <p
        id="status"
        role="status"
        aria-live="polite"
        data-state={state.statusState}
        className="sr-only"
      >
        {state.statusMessage}
      </p>
    </header>
  );
}
