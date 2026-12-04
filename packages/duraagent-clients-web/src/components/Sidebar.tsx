import { AlertCircle, Plus, X } from "lucide-react";
import { useMemo } from "react";
import { formatModelSelector } from "../api/modelFormat";
import type { ModelResource, SessionExecutionState, SessionSummary } from "../api/types";
import {
  getSessionTitle,
  getSubagentMeta,
  groupSidebarSessions,
} from "../state/sessionTree";
import type { WebClientViewState } from "../state/WebClientStore";

interface SidebarProps {
  state: WebClientViewState;
  open: boolean;
  onNewSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onSelectAttentionSession: (sessionId: string) => void;
  onCloseMobile: () => void;
}

const EXEC_STATE_STYLE: Record<SessionExecutionState, string> = {
  running: "bg-emerald-50 text-emerald-700",
  waiting: "bg-amber-50 text-amber-700",
  idle: "bg-neutral-100 text-neutral-600",
};

function SidebarSessionRow({
  item,
  selected,
  modelResources,
  onSelect,
}: {
  item: SessionSummary;
  selected: boolean;
  modelResources: readonly ModelResource[];
  onSelect: (sessionId: string) => void;
}) {
  const title = getSessionTitle(item.metadata);
  const subagent = getSubagentMeta(item.metadata);

  return (
    <button
      type="button"
      data-session-item={item.session_id}
      aria-current={selected ? "true" : undefined}
      onClick={() => onSelect(item.session_id)}
      className={`flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors ${
        selected
          ? "bg-neutral-900 text-white"
          : "text-neutral-700 hover:bg-neutral-200/60"
      }`}
    >
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5">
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
            {[
              subagent?.name,
              item.model ? formatModelSelector(item.model, modelResources) : null,
            ]
              .filter(Boolean)
              .join(" · ")}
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
  );
}

export function Sidebar({
  state,
  open,
  onNewSession,
  onSelectSession,
  onSelectAttentionSession,
  onCloseMobile,
}: SidebarProps) {
  const groups = useMemo(() => groupSidebarSessions(state.sessions), [state.sessions]);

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

        <div className="flex-1 space-y-4 overflow-y-auto p-3">
          {state.connected && (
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
                No saved Sessions yet.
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
                            modelResources={state.creation?.modelResources ?? []}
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
                  <ul data-session-list="sessions" className="space-y-1">
                    {groups.foreground.map((node) => (
                      <li key={node.session.session_id}>
                        <SidebarSessionRow
                          item={node.session}
                          selected={node.session.session_id === state.sessionId}
                          modelResources={state.creation?.modelResources ?? []}
                          onSelect={(sid) => {
                            onSelectSession(sid);
                            onCloseMobile();
                          }}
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
