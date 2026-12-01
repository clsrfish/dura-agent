import { PanelLeft, PanelRight, RefreshCw } from "lucide-react";
import { type FormEvent, useState } from "react";
import type { StatusState } from "../api/types";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

interface TopBarProps {
  state: WebClientViewState;
  store: WebClientStore;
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
  sidebarOpen,
  onToggleSidebar,
  inspectorOpen,
  onToggleInspector,
}: TopBarProps) {
  const [tokenDraft, setTokenDraft] = useState("");

  const runtimeIdx = state.runtimeId === null ? -1 : state.runtimes.indexOf(state.runtimeId);
  const sessionIdx =
    state.sessionId === null
      ? -1
      : state.sessions.findIndex((item) => item.session_id === state.sessionId);

  const handleConnect = (event: FormEvent) => {
    event.preventDefault();
    const submitted = tokenDraft;
    setTokenDraft("");
    store.connect(submitted);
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

      {/* Resource navigation bar: always reachable on desktop and mobile */}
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

        <div className="flex min-w-0 flex-1 items-center gap-1.5 sm:justify-end">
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
