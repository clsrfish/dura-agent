import {
  Bell,
  BellOff,
  ChevronDown,
  LogOut,
  PanelLeft,
  RefreshCw,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { StatusState } from "../api/types";
import { getSessionTitle, getSubagentMeta, isBackgroundSession } from "../state/sessionTree";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

interface TopBarProps {
  state: WebClientViewState;
  store: WebClientStore;
  onJumpToSession: (sessionId: string) => void;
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

function formatHost(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

export function TopBar({
  state,
  store,
  onJumpToSession,
  sidebarOpen,
  onToggleSidebar,
}: TopBarProps) {
  const [attentionOpen, setAttentionOpen] = useState(false);
  const [connectionOpen, setConnectionOpen] = useState(false);
  const attentionRef = useRef<HTMLDivElement | null>(null);
  const connectionRef = useRef<HTMLDivElement | null>(null);

  const attentionSessions = useMemo(
    () => state.sessions.filter((item) => item.needs_attention === true),
    [state.sessions],
  );

  useEffect(() => {
    if (!attentionOpen && !connectionOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setAttentionOpen(false);
        setConnectionOpen(false);
      }
    };
    const onPointerDown = (event: MouseEvent) => {
      if (attentionRef.current && !attentionRef.current.contains(event.target as Node)) {
        setAttentionOpen(false);
      }
      if (connectionRef.current && !connectionRef.current.contains(event.target as Node)) {
        setConnectionOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [attentionOpen, connectionOpen]);

  useEffect(() => {
    if (!state.connected) {
      setAttentionOpen(false);
      setConnectionOpen(false);
    }
  }, [state.connected]);

  return (
    <header className="shrink-0 border-b border-neutral-200/80 bg-white">
      <div className="flex h-12 items-center justify-between gap-2 px-3">
        {/* Left: Sidebar toggle + Brand */}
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

        {/* Right: Connection pill + Attention */}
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
                  className="inline-flex h-8 max-w-[160px] items-center gap-1.5 rounded-md border border-neutral-200/80 bg-white px-2 text-xs text-neutral-700 hover:bg-neutral-50"
                >
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[state.statusState]}`}
                    aria-hidden="true"
                  />
                  <span className="hidden md:inline truncate font-mono-code text-[11px]">
                    {formatHost(state.serviceUrl)}
                  </span>
                  <ChevronDown className="h-3 w-3 shrink-0 text-neutral-400" />
                </button>

                {connectionOpen && (
                  <section
                    aria-label="Connection"
                    className="fixed right-3 top-14 z-50 w-72 rounded-xl border border-neutral-200 bg-white p-3 shadow-lg sm:absolute sm:right-0 sm:top-full sm:mt-1.5"
                  >
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-neutral-900">
                          Service connection
                        </span>
                        <span className="inline-flex items-center gap-1.5 text-[11px] text-neutral-500">
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${STATUS_DOT[state.statusState]}`}
                          />
                          {state.statusState}
                        </span>
                      </div>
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
                            setConnectionOpen(false);
                            store.refresh();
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
                            setConnectionOpen(false);
                            store.disconnect();
                          }}
                          className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 hover:text-red-600"
                        >
                          <LogOut className="h-3.5 w-3.5" />
                          Disconnect
                        </button>
                      </div>
                    </div>
                  </section>
                )}
              </div>

              <div ref={attentionRef} className="relative">
                <button
                  id="attention-button"
                  type="button"
                  aria-label="Needs Attention queue"
                  aria-expanded={attentionOpen}
                  onClick={() => setAttentionOpen((prev) => !prev)}
                  className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition-colors ${
                    attentionSessions.length > 0
                      ? "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100/80"
                      : "border-neutral-200/80 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
                  }`}
                >
                  <Bell className="h-3.5 w-3.5 shrink-0" />
                  <span
                    id="attention-count"
                    className={`inline-flex min-w-[1.15rem] items-center justify-center rounded-full px-1 py-0.5 text-[10px] font-semibold ${
                      attentionSessions.length > 0
                        ? "bg-amber-600 text-white"
                        : "bg-neutral-100 text-neutral-500"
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
                        onClick={() => void store.toggleNotifications()}
                        className={`shrink-0 rounded-md border px-2 py-0.5 text-[10px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                          state.notificationsEnabled
                            ? "border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100"
                            : "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-100"
                        }`}
                      >
                        {state.notificationsEnabled ? "On" : "Off"}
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
