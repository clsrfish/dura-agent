import { Check, GitBranch, MessageSquareMore, ShieldAlert, X } from "lucide-react";
import type { FormEvent } from "react";
import { formatRequestDescriptor } from "../api/client";
import type { InquiryEntry } from "../api/types";
import type { InquiryActions } from "../state/actions";
import type { BubbledInquiryItem, WebClientViewState } from "../state/WebClientStore";

interface InquiryCardProps {
  entry: InquiryEntry;
  available: boolean;
  active: boolean;
  actions: InquiryActions;
  bubbled?: Pick<BubbledInquiryItem, "sessionId" | "sessionTitle" | "subagentName">;
  onInspectSession?: (sessionId: string) => void;
}

function InquiryCard({
  entry,
  available,
  active,
  actions,
  bubbled,
  onInspectSession,
}: InquiryCardProps) {
  const callId = entry.parameters.call;
  const targetSessionId = bubbled?.sessionId;
  const attempt = entry.attempt;
  const attemptState = attempt?.uncertain ? "unknown" : attempt?.state ?? "";
  const showRetry = Boolean(attempt && (attempt.state === "unknown" || attempt.state === "rejected"));
  const showEdit = Boolean(available && attempt?.state === "rejected" && !attempt.uncertain);
  const isApproval = entry.fact.origin !== null;

  const availabilityText = available
    ? active
      ? ""
      : "Refreshing this Session. You can keep editing; new answer submission waits for the resource."
    : attempt
      ? "Call is not currently answerable. Original submission status is retained below; inspect the resource and history."
      : "Call is not currently answerable. An unsent draft is not an admitted answer; inspect the resource and history.";

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    actions.submitAnswer(callId, targetSessionId);
  };

  return (
    <article
      className={`inquiry space-y-3 rounded-xl border bg-white p-4 shadow-xs ${
        isApproval ? "border-amber-300/90" : "border-neutral-200"
      }`}
      data-call-id={callId}
      data-kind={isApproval ? "approval" : "inquiry"}
      data-bubbled-inquiry-session={bubbled?.sessionId}
    >
      {bubbled && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-200/80 bg-sky-50/70 px-2.5 py-1.5 text-xs">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <GitBranch className="h-3.5 w-3.5 shrink-0 text-sky-700" aria-hidden="true" />
            <span className="font-medium text-sky-900">Background subagent</span>
            {bubbled.subagentName && (
              <span className="rounded border border-sky-200 bg-white px-1.5 py-0.5 text-[10px] font-medium text-sky-800">
                {bubbled.subagentName}
              </span>
            )}
            {bubbled.sessionTitle && (
              <span className="truncate font-medium text-neutral-800">{bubbled.sessionTitle}</span>
            )}
            <span className="font-mono-code truncate text-[10px] text-neutral-500">
              {bubbled.sessionId}
            </span>
          </div>
          {onInspectSession && (
            <button
              type="button"
              onClick={() => onInspectSession(bubbled.sessionId)}
              className="shrink-0 rounded-md border border-sky-200 bg-white px-2 py-0.5 text-[11px] font-medium text-sky-800 hover:bg-sky-50"
            >
              Inspect subagent
            </button>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          {isApproval ? (
            <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600" />
          ) : (
            <MessageSquareMore className="h-4 w-4 shrink-0 text-neutral-600" />
          )}
          <div className="min-w-0">
            <h4 className="truncate text-xs font-semibold text-neutral-900">
              {`Inquiry Call: ${callId}`}
            </h4>
            {entry.fact.origin && (
              <p className="font-mono-code truncate text-[11px] text-amber-800">
                {`Derived from call: ${entry.fact.origin.call_id} (${entry.fact.origin.point})`}
              </p>
            )}
          </div>
        </div>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
            isApproval
              ? "border-amber-200 bg-amber-50 text-amber-800"
              : "border-neutral-200 bg-neutral-100 text-neutral-600"
          }`}
        >
          {isApproval ? "Approval required" : "Inquiry"}
        </span>
      </div>

      <p className="text-sm leading-relaxed text-neutral-900 whitespace-pre-wrap break-words">
        {entry.fact.prompt}
      </p>

      {isApproval && available && !attempt && (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!active}
            onClick={() => actions.submitBoolean(callId, true, targetSessionId)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Check className="h-3.5 w-3.5" />
            Approve
          </button>
          <button
            type="button"
            disabled={!active}
            onClick={() => actions.submitValue(callId, "allow_session", targetSessionId)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Check className="h-3.5 w-3.5" />
            Allow for session
          </button>
          <button
            type="button"
            disabled={!active}
            onClick={() => actions.submitBoolean(callId, false, targetSessionId)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 px-3 py-1.5 text-xs font-medium text-red-700 hover:bg-red-100 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <X className="h-3.5 w-3.5" />
            Deny
          </button>
        </div>
      )}

      {availabilityText && (
        <p className="text-xs text-amber-800">{availabilityText}</p>
      )}

      <form hidden={!available || Boolean(attempt)} onSubmit={handleSubmit} className="space-y-2.5 border-t border-neutral-100 pt-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="flex items-center gap-1.5 text-xs font-medium text-neutral-700">
            Answer mode
            <select
              aria-label="Answer mode"
              value={entry.mode}
              onChange={(e) =>
                actions.setMode(callId, e.target.value as "text" | "json", targetSessionId)
              }
              className="h-7 rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none"
            >
              <option value="text">Text (string)</option>
              <option value="json">JSON value</option>
            </select>
          </label>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => actions.setBoolean(callId, true, targetSessionId)}
              className="rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50"
            >
              Use boolean true
            </button>
            <button
              type="button"
              onClick={() => actions.setBoolean(callId, false, targetSessionId)}
              className="rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50"
            >
              Use boolean false
            </button>
          </div>
        </div>

        <label className="block space-y-1 text-xs font-medium text-neutral-700">
          Answer
          <textarea
            aria-label="Answer"
            rows={2}
            value={entry.draft}
            onChange={(e) => actions.setDraft(callId, e.target.value, targetSessionId)}
            placeholder="Type an answer…"
            className="w-full rounded-lg border border-neutral-200 bg-neutral-50 px-2.5 py-1.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none"
          />
        </label>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11px] text-neutral-500">
            {'JSON true / false are booleans; "true" / "false" are strings. Text mode always sends a string.'}
          </p>
          <button
            type="submit"
            disabled={!active}
            className="rounded-lg bg-neutral-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Submit answer
          </button>
        </div>
      </form>

      <p
        className="answer-status text-xs leading-relaxed break-words text-neutral-700 empty:hidden"
        aria-live="polite"
        data-state={attemptState}
      >
        {entry.error || attempt?.message || ""}
      </p>

      <pre
        className="answer-payload font-mono-code max-h-36 overflow-auto rounded-md border border-neutral-200 bg-neutral-50 p-2 text-[11px] text-neutral-700"
        hidden={!attempt}
      >
        {attempt ? formatRequestDescriptor(attempt.request) : ""}
      </pre>

      <div className="flex flex-wrap gap-1.5">
        <button
          type="button"
          hidden={!showRetry}
          onClick={() => actions.retryAnswer(callId, targetSessionId)}
          className="rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
        >
          Retry original answer
        </button>
        <button
          type="button"
          hidden={!showEdit}
          onClick={() => actions.editAnswer(callId, targetSessionId)}
          className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
        >
          Edit rejected answer
        </button>
      </div>

      <details className="text-[11px] text-neutral-500">
        <summary className="cursor-pointer select-none hover:text-neutral-700">
          Protocol metadata
        </summary>
        <pre className="font-mono-code mt-1.5 max-h-32 overflow-auto rounded-md border border-neutral-100 bg-neutral-50 p-2 text-[11px] text-neutral-600">
          {JSON.stringify({ ...entry.parameters, origin: entry.fact.origin }, null, 2)}
        </pre>
      </details>
    </article>
  );
}

interface InquiryPanelProps {
  state: WebClientViewState;
  actions: InquiryActions;
  onInspectSession?: (sessionId: string) => void;
}

export function InquiryPanel({ state, actions, onInspectSession }: InquiryPanelProps) {
  const group = state.inquiryGroup;
  const entries = group ? Array.from(group.entries.values()) : [];
  const bubbled = state.bubbledInquiries;
  const hasAny = entries.length > 0 || bubbled.length > 0;

  return (
    <section
      id="inquiry-panel"
      hidden={!hasAny}
      aria-label="Inquiry answers"
      className="space-y-3"
    >
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-800">
          Action required
        </h3>
        <p id="inquiry-notice" className="text-[11px] text-neutral-500">
          {group?.notice ?? ""}
        </p>
      </div>
      <div id="inquiries" className="space-y-2.5">
        {bubbled.map((item) => (
          <InquiryCard
            key={`bubbled:${item.sessionId}:${item.callId}`}
            entry={item.entry}
            available={item.available}
            active={state.connected}
            actions={actions}
            bubbled={{
              sessionId: item.sessionId,
              sessionTitle: item.sessionTitle,
              subagentName: item.subagentName,
            }}
            onInspectSession={onInspectSession}
          />
        ))}
        {entries.map((entry) => {
          const callId = entry.parameters.call;
          const available =
            (state.inquiryActive || state.inquiryRefreshing) &&
            entry.available &&
            !(group?.closed.has(callId) ?? false);
          return (
            <InquiryCard
              key={callId}
              entry={entry}
              available={available}
              active={state.inquiryActive}
              actions={actions}
            />
          );
        })}
      </div>
    </section>
  );
}
