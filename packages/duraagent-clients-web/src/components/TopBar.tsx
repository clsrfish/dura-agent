import {
  Bell,
  MessageSquare,
  Network,
  PanelLeft,
  PanelRight,
  RefreshCw,
  X,
} from "lucide-react";
import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import type { StatusState } from "../api/types";
import { getSessionTitle, getSubagentMeta, isBackgroundSession } from "../state/sessionTree";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

export type WorkspaceView = "conversation" | "agents";

interface TopBarProps {
  state: WebClientViewState;
  store: WebClientStore;
  activeView: WorkspaceView;
  onChangeView: (view: WorkspaceView) => void;
  onJumpToSession: (sessionId: string) => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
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

export function TopBar({
  state,
  store,
  activeView,
  onChangeView,
  onJumpToSession,
  sidebarOpen,
  onToggleSidebar,
  inspectorOpen,
  onToggleInspector,
}: TopBarProps) {
  const [serviceUrlDraft, setServiceUrlDraft] = useState(state.serviceUrl);
  const [tokenDraft, setTokenDraft] = useState("");
  const [attentionOpen, setAttentionOpen] = useState(false);
  const attentionRef = useRef<HTMLDivElement | null>(null);

  const attentionSessions = useMemo(
    () => state.sessions.filter((item) => item.needs_attention === true),
    [state.sessions],
  );

  useEffect(() => {
    if (!attentionOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setAttentionOpen(false);
    };
    const onPointerDown = (event: MouseEvent) => {
      if (attentionRef.current && !attentionRef.current.contains(event.target as Node)) {
        setAttentionOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [attentionOpen]);

  useEffect(() => {
    if (!state.connected) setAttentionOpen(false);
  }, [state.connected]);

  const runtimeIdx = state.runtimeId === null ? -1 : state.runtimes.indexOf(state.runtimeId);
  const sessionIdx =
    state.sessionId === null
      ? -1
      : state.sessions.findIndex((item) => item.session_id === state.sessionId);

  const handleConnect = (event: FormEvent) => {
    event.preventDefault();
    const submitted = tokenDraft;
    setTokenDraft("");
    store.connect(submitted, serviceUrlDraft);
  };

  return (
    <header className="shrink-0 border-b border-neutral-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 px-3 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={onToggleSidebar}
            aria-label="Toggle sidebar"
            aria-expanded={sidebarOpen}
            title="Toggle sidebar (Ctrl/Cmd+B)"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-neutral-200 bg-white text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
          >
            <PanelLeft className="h-4 w-4" />
          </button>
          <div className="flex items-baseline gap-2 min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-tight text-neutral-900">
              DuraAgent <span className="font-normal text-neutral-500">Sessions</span>
            </h1>
            <span className="hidden sm:inline-flex items-center rounded-full border border-neutral-200 bg-neutral-50 px-2 py-0.5 text-[11px] font-medium text-neutral-600">
              Local client
            </span>
          </div>
        </div>

        <section aria-label="Connection" className="flex min-w-0 flex-wrap items-center gap-2">
          <form
            id="connect-form"
            onSubmit={handleConnect}
            className="flex min-w-0 flex-wrap items-center gap-1.5"
          >
            <label htmlFor="service-url" className="text-xs font-medium text-neutral-600">
              Service URL
            </label>
            <input
              id="service-url"
              type="url"
              autoComplete="off"
              required
              spellCheck={false}
              disabled={state.connected}
              value={serviceUrlDraft}
              onChange={(e) => setServiceUrlDraft(e.target.value)}
              placeholder="http://127.0.0.1:8765"
              className="h-8 w-40 sm:w-52 min-w-0 rounded-md border border-neutral-200 bg-neutral-50 px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            />
            <label htmlFor="token" className="text-xs font-medium text-neutral-600">
              Service token
            </label>
            <input
              id="token"
              type="password"
              autoComplete="off"
              required
              spellCheck={false}
              disabled={state.connected}
              value={state.connected ? "" : tokenDraft}
              onChange={(e) => setTokenDraft(e.target.value)}
              placeholder={state.connected ? "In memory" : "Bearer token"}
              className="h-8 w-32 sm:w-44 min-w-0 rounded-md border border-neutral-200 bg-neutral-50 px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            />
            <button
              id="connect"
              type="submit"
              disabled={state.connected}
              className="h-8 rounded-md bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Connect
            </button>
            <button
              id="disconnect"
              type="button"
              disabled={!state.connected}
              onClick={() => {
                setTokenDraft("");
                store.disconnect();
              }}
              className="h-8 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Disconnect
            </button>
          </form>

          <div
            role="group"
            aria-label="Workspace view"
            className="inline-flex h-8 items-center rounded-md border border-neutral-200 bg-neutral-100/80 p-0.5"
          >
            <button
              id="view-conversation"
              type="button"
              aria-pressed={activeView === "conversation"}
              onClick={() => onChangeView("conversation")}
              className={`inline-flex h-7 items-center gap-1 rounded px-2 text-xs font-medium transition-colors ${
                activeView === "conversation"
                  ? "bg-white text-neutral-900 shadow-2xs"
                  : "text-neutral-600 hover:text-neutral-900"
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Conversation</span>
            </button>
            <button
              id="view-agents"
              type="button"
              aria-pressed={activeView === "agents"}
              onClick={() => onChangeView("agents")}
              className={`inline-flex h-7 items-center gap-1 rounded px-2 text-xs font-medium transition-colors ${
                activeView === "agents"
                  ? "bg-white text-neutral-900 shadow-2xs"
                  : "text-neutral-600 hover:text-neutral-900"
              }`}
            >
              <Network className="h-3.5 w-3.5" />
              <span>Agent View</span>
            </button>
          </div>

          <div ref={attentionRef} className="relative">
            <button
              id="attention-button"
              type="button"
              disabled={!state.connected}
              aria-label="Needs Attention queue"
              aria-expanded={attentionOpen}
              onClick={() => setAttentionOpen((prev) => !prev)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                attentionSessions.length > 0
                  ? "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100/80"
                  : "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50"
              }`}
            >
              <Bell className="h-3.5 w-3.5 shrink-0" />
              <span className="hidden md:inline">Needs Attention</span>
              <span
                id="attention-count"
                className={`inline-flex min-w-[1.25rem] items-center justify-center rounded-full px-1.5 py-0.5 text-[10px] font-semibold ${
                  attentionSessions.length > 0
                    ? "bg-amber-600 text-white"
                    : "bg-neutral-200 text-neutral-600"
                }`}
              >
                {attentionSessions.length}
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
                    Needs Attention ({attentionSessions.length})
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

                {attentionSessions.length === 0 ? (
                  <p className="py-3 text-center text-xs text-neutral-500">
                    All clear — no sessions currently need attention.
                  </p>
                ) : (
                  <ul className="max-h-72 space-y-1.5 overflow-y-auto">
                    {attentionSessions.map((item) => {
                      const title = getSessionTitle(item.metadata);
                      const subagent = getSubagentMeta(item.metadata);
                      const isBg = isBackgroundSession(item);
                      const waitingCount = item.waiting_call_count ?? 0;
                      return (
                        <li key={item.session_id}>
                          <button
                            type="button"
                            onClick={() => {
                              setAttentionOpen(false);
                              onJumpToSession(item.session_id);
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

          <button
            type="button"
            onClick={onToggleInspector}
            aria-label="Toggle protocol inspector"
            aria-expanded={inspectorOpen}
            title="Protocol inspector (Ctrl/Cmd+I)"
            className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs font-medium transition-colors ${
              inspectorOpen
                ? "border-neutral-900 bg-neutral-900 text-white"
                : "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50"
            }`}
          >
            <PanelRight className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Inspector</span>
          </button>
        </section>
      </div>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-neutral-100 bg-neutral-50/70 px-3 py-1.5 text-xs">
        <div className="flex min-w-0 items-center gap-1.5">
          <label htmlFor="runtime" className="shrink-0 font-medium text-neutral-600">
            Runtime
          </label>
          <select
            id="runtime"
            disabled={state.runtimes.length === 0}
            value={runtimeIdx >= 0 ? String(runtimeIdx) : ""}
            onChange={(e) => {
              const chosen = state.runtimes[Number(e.target.value)];
              if (chosen !== undefined) store.selectRuntime(chosen);
            }}
            className="h-7 max-w-[160px] sm:max-w-[200px] min-w-0 rounded-md border border-neutral-200 bg-white px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
          >
            <option value="" disabled>
              {state.runtimesPlaceholder}
            </option>
            {state.runtimes.map((name, index) => (
              <option key={name} value={String(index)}>
                {name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex min-w-0 items-center gap-1.5">
          <label htmlFor="session" className="shrink-0 font-medium text-neutral-600">
            Saved Session
          </label>
          <select
            id="session"
            disabled={state.sessions.length === 0}
            value={sessionIdx >= 0 ? String(sessionIdx) : ""}
            onChange={(e) => {
              const chosen = state.sessions[Number(e.target.value)];
              if (chosen !== undefined) store.selectSession(chosen.session_id);
            }}
            className="h-7 max-w-[170px] sm:max-w-[240px] min-w-0 rounded-md border border-neutral-200 bg-white px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
          >
            <option value="" disabled>
              {state.sessionsPlaceholder}
            </option>
            {state.sessions.map((item, index) => (
              <option key={item.session_id} value={String(index)}>
                {item.session_id}
              </option>
            ))}
          </select>
        </div>

        <button
          id="refresh"
          type="button"
          disabled={!state.connected}
          onClick={() => store.refresh()}
          className="inline-flex h-7 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-100 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <RefreshCw className="h-3 w-3" />
          Refresh
        </button>

        <div className="flex w-full min-w-0 items-center gap-1.5 sm:w-auto sm:flex-1 sm:justify-end">
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[state.statusState]}`}
            aria-hidden="true"
          />
          <p
            id="status"
            role="status"
            aria-live="polite"
            data-state={state.statusState}
            className="min-w-0 break-words text-xs text-neutral-600"
          >
            {state.statusMessage}
          </p>
        </div>
      </div>
    </header>
  );
}
