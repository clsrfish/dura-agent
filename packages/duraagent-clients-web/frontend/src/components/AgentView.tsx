import {
  AlertCircle,
  ArrowDownToLine,
  ArrowUpFromLine,
  GitBranch,
  Network,
  Radio,
} from "lucide-react";
import { useMemo } from "react";
import type { SessionExecutionState } from "../api/types";
import {
  buildSessionTree,
  getNextSessionMode,
  getSessionTitle,
  isBackgroundSession,
  type SessionTreeNode,
} from "../state/sessionTree";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

interface AgentViewProps {
  state: WebClientViewState;
  store: WebClientStore;
  onOpenSession: (sessionId: string) => void;
}

const EXEC_BADGE: Record<SessionExecutionState, { container: string; dot: string }> = {
  running: {
    container: "border-emerald-200 bg-emerald-50 text-emerald-800",
    dot: "bg-emerald-500 animate-pulse",
  },
  waiting: {
    container: "border-amber-200 bg-amber-50 text-amber-800",
    dot: "bg-amber-500",
  },
  idle: {
    container: "border-neutral-200 bg-neutral-100 text-neutral-600",
    dot: "bg-neutral-400",
  },
};

function AgentTreeBranch({
  node,
  state,
  store,
  onOpenSession,
}: {
  node: SessionTreeNode;
  state: WebClientViewState;
  store: WebClientStore;
  onOpenSession: (sessionId: string) => void;
}) {
  const { session, subagent, children } = node;
  const title = getSessionTitle(session.metadata);
  const execState: SessionExecutionState = session.execution_state ?? "idle";
  const badge = EXEC_BADGE[execState];
  const isBg = isBackgroundSession(session);
  const nextMode = getNextSessionMode(session);
  const isUpdating = state.modeUpdatingIds.includes(session.session_id);
  const isSelected = state.sessionId === session.session_id;
  const waitingCount = session.waiting_call_count ?? 0;
  const canMutateMode = state.connected && state.runtimeId !== null && !isUpdating;

  return (
    <li className="space-y-2">
      <div
        data-agent-node={session.session_id}
        data-execution-state={execState}
        data-session-mode={isBg ? "background" : "foreground"}
        className={`rounded-xl border bg-white p-3 shadow-2xs transition-colors ${
          session.needs_attention
            ? "border-amber-300 ring-1 ring-amber-200/70"
            : isSelected
              ? "border-neutral-900"
              : "border-neutral-200 hover:border-neutral-300"
        }`}
      >
        <div className="flex flex-wrap items-start justify-between gap-2">
          <button
            type="button"
            onClick={() => onOpenSession(session.session_id)}
            className="group min-w-0 flex-1 text-left focus:outline-none"
          >
            <div className="flex flex-wrap items-center gap-1.5">
              {subagent && (
                <GitBranch
                  className="h-3.5 w-3.5 shrink-0 text-neutral-400"
                  aria-hidden="true"
                />
              )}
              <span className="truncate text-sm font-semibold text-neutral-900 group-hover:underline">
                {title ?? session.session_id}
              </span>
              {subagent?.name && (
                <span className="rounded-md border border-sky-200 bg-sky-50 px-1.5 py-0.5 text-[10px] font-medium text-sky-800">
                  {subagent.name}
                </span>
              )}
            </div>
            {title && (
              <p className="font-mono-code mt-0.5 truncate text-[11px] text-neutral-400">
                {session.session_id}
              </p>
            )}
          </button>

          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium ${badge.container}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${badge.dot}`} aria-hidden="true" />
              {execState}
            </span>
            <button
              type="button"
              disabled={!canMutateMode}
              onClick={() => void store.updateSessionMode(session.session_id, nextMode)}
              className="inline-flex h-7 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {nextMode === "background" ? (
                <>
                  <ArrowDownToLine className="h-3 w-3" />
                  <span>Move to Background</span>
                </>
              ) : (
                <>
                  <ArrowUpFromLine className="h-3 w-3" />
                  <span>Bring to Foreground</span>
                </>
              )}
            </button>
          </div>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
          <span
            className={`rounded border px-1.5 py-0.5 font-medium ${
              isBg
                ? "border-neutral-200 bg-neutral-100 text-neutral-600"
                : "border-neutral-200 bg-white text-neutral-700"
            }`}
          >
            {isBg ? "background" : "foreground"}
          </span>

          {session.model && (
            <span className="font-mono-code max-w-full truncate rounded border border-neutral-200/80 bg-neutral-50 px-1.5 py-0.5 text-neutral-600">
              {session.model}
            </span>
          )}

          {session.last_wake_source && (
            <span className="font-mono-code max-w-full truncate rounded border border-neutral-200/80 bg-neutral-50 px-1.5 py-0.5 text-neutral-600">
              {`wake: ${session.last_wake_source}`}
            </span>
          )}

          {(session.needs_attention || waitingCount > 0) && (
            <span className="inline-flex items-center gap-1 rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-medium text-amber-900">
              <AlertCircle className="h-3 w-3 shrink-0 text-amber-600" />
              {waitingCount > 0
                ? `Needs attention · ${waitingCount} waiting`
                : "Needs attention"}
            </span>
          )}
        </div>
      </div>

      {children.length > 0 && (
        <ul className="ml-3 space-y-2 border-l-2 border-neutral-200 pl-3 sm:ml-4 sm:pl-4">
          {children.map((child) => (
            <AgentTreeBranch
              key={child.session.session_id}
              node={child}
              state={state}
              store={store}
              onOpenSession={onOpenSession}
            />
          ))}
        </ul>
      )}
    </li>
  );
}

export function AgentView({ state, store, onOpenSession }: AgentViewProps) {
  const tree = useMemo(() => buildSessionTree(state.sessions), [state.sessions]);

  const counts = useMemo(() => {
    let running = 0;
    let attention = 0;
    let background = 0;
    for (const s of state.sessions) {
      if (s.execution_state === "running") running += 1;
      if (s.needs_attention) attention += 1;
      if (isBackgroundSession(s)) background += 1;
    }
    return { total: state.sessions.length, running, attention, background };
  }, [state.sessions]);

  const runtimeLive = state.runtimeStreamState === "live";

  return (
    <section
      id="agent-view"
      aria-label="Agent View"
      className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[#fafaf9]"
    >
      <div className="shrink-0 border-b border-neutral-200/80 bg-white/80 px-4 py-2.5 backdrop-blur-xs">
        <div className="mx-auto flex max-w-4xl flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <Network className="h-4 w-4 shrink-0 text-neutral-700" />
            <h2 className="truncate text-sm font-semibold tracking-tight text-neutral-900">
              Agent View
            </h2>
            <span
              id="runtime-stream-badge"
              data-state={state.runtimeStreamState}
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                runtimeLive
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : "border-neutral-200 bg-neutral-100 text-neutral-600"
              }`}
            >
              <Radio className="h-2.5 w-2.5" />
              {runtimeLive ? "Live" : state.runtimeStreamState}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-neutral-600">
            <span className="rounded-md border border-neutral-200 bg-white px-2 py-0.5">
              {`${counts.total} total`}
            </span>
            <span className="rounded-md border border-emerald-200 bg-emerald-50/70 px-2 py-0.5 text-emerald-800">
              {`${counts.running} running`}
            </span>
            <span className="rounded-md border border-amber-200 bg-amber-50/70 px-2 py-0.5 text-amber-800">
              {`${counts.attention} attention`}
            </span>
            <span className="rounded-md border border-neutral-200 bg-neutral-100 px-2 py-0.5 text-neutral-700">
              {`${counts.background} background`}
            </span>
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-5">
        <div className="mx-auto max-w-4xl space-y-4">
          {state.modeUpdateError && (
            <p
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800"
            >
              {state.modeUpdateError}
            </p>
          )}

          {!state.connected ? (
            <div className="rounded-xl border border-dashed border-neutral-200 bg-white/70 px-4 py-8 text-center text-xs text-neutral-500">
              Connect with a Service token to view the Agent session tree.
            </div>
          ) : state.runtimeId === null ? (
            <div className="rounded-xl border border-dashed border-neutral-200 bg-white/70 px-4 py-8 text-center text-xs text-neutral-500">
              Select a Runtime to inspect its Agent topology.
            </div>
          ) : tree.length === 0 ? (
            <div className="rounded-xl border border-dashed border-neutral-200 bg-white/70 px-4 py-8 text-center text-xs text-neutral-500">
              No sessions in this Runtime yet.
            </div>
          ) : (
            <ul id="agent-tree" className="space-y-3">
              {tree.map((node) => (
                <AgentTreeBranch
                  key={node.session.session_id}
                  node={node}
                  state={state}
                  store={store}
                  onOpenSession={onOpenSession}
                />
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
