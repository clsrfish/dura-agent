import type { FormEvent } from "react";
import { formatRequestDescriptor } from "../api/client";
import type { InquiryEntry } from "../api/types";
import type { WebClientStore, WebClientViewState } from "../state/WebClientStore";

interface InquiryCardProps {
  entry: InquiryEntry;
  available: boolean;
  active: boolean;
  store: WebClientStore;
}

function InquiryCard({ entry, available, active, store }: InquiryCardProps) {
  const callId = entry.parameters.call;
  const attempt = entry.attempt;
  const attemptState = attempt?.uncertain ? "unknown" : attempt?.state ?? "";
  const showRetry = Boolean(attempt && (attempt.state === "unknown" || attempt.state === "rejected"));
  const showEdit = Boolean(available && attempt?.state === "rejected" && !attempt.uncertain);

  const availabilityText = available
    ? active
      ? ""
      : "Refreshing this Session. You can keep editing; new answer submission waits for the resource."
    : attempt
      ? "Call is not currently answerable. Original submission status is retained below; inspect the resource and history."
      : "Call is not currently answerable. An unsent draft is not an admitted answer; inspect the resource and history.";

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    store.submitInquiryAnswer(callId);
  };

  return (
    <article
      className="inquiry space-y-2.5 rounded-lg border border-amber-200/80 bg-white p-3.5 shadow-xs"
      data-call-id={callId}
    >
      <div className="space-y-1">
        <h4 className="text-xs font-semibold text-neutral-900">{`Inquiry Call: ${callId}`}</h4>
        <p className="text-sm text-neutral-800 whitespace-pre-wrap break-words">
          {entry.fact.prompt}
        </p>
      </div>

      <pre className="font-mono-code max-h-32 overflow-auto rounded-md border border-neutral-100 bg-neutral-50 p-2 text-[11px] text-neutral-600">
        {JSON.stringify({ ...entry.parameters, origin: entry.fact.origin }, null, 2)}
      </pre>

      {availabilityText && (
        <p className="text-xs text-amber-800">{availabilityText}</p>
      )}

      <form hidden={!available || Boolean(attempt)} onSubmit={handleSubmit} className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs font-medium text-neutral-700">
            Answer mode
            <select
              aria-label="Answer mode"
              value={entry.mode}
              onChange={(e) => store.setInquiryMode(callId, e.target.value as "text" | "json")}
              className="h-7 rounded-md border border-neutral-200 bg-neutral-50 px-2 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none"
            >
              <option value="text">Text (string)</option>
              <option value="json">JSON value</option>
            </select>
          </label>
        </div>

        <label className="block space-y-1 text-xs font-medium text-neutral-700">
          Answer
          <textarea
            aria-label="Answer"
            rows={3}
            value={entry.draft}
            onChange={(e) => store.setInquiryDraft(callId, e.target.value)}
            className="w-full rounded-md border border-neutral-200 bg-neutral-50 px-2.5 py-1.5 text-xs text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none"
          />
        </label>

        <p className="text-[11px] text-neutral-500">
          {'JSON true / false are booleans; "true" / "false" are strings. Text mode always sends a string.'}
        </p>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => store.setInquiryBoolean(callId, true)}
            className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            Use boolean true
          </button>
          <button
            type="button"
            onClick={() => store.setInquiryBoolean(callId, false)}
            className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            Use boolean false
          </button>
          <button
            type="submit"
            disabled={!active}
            className="rounded-md bg-neutral-900 px-3 py-1 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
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
          onClick={() => store.retryInquiryAnswer(callId)}
          className="rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
        >
          Retry original answer
        </button>
        <button
          type="button"
          hidden={!showEdit}
          onClick={() => store.editInquiryAnswer(callId)}
          className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
        >
          Edit rejected answer
        </button>
      </div>
    </article>
  );
}

interface InquiryPanelProps {
  state: WebClientViewState;
  store: WebClientStore;
}

export function InquiryPanel({ state, store }: InquiryPanelProps) {
  const group = state.inquiryGroup;
  const entries = group ? Array.from(group.entries.values()) : [];

  return (
    <section
      id="inquiry-panel"
      hidden={!group}
      aria-label="Inquiry answers"
      className="space-y-2.5 rounded-xl border border-neutral-200 bg-neutral-50/70 p-3.5"
    >
      <div className="space-y-0.5">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-700">
          Inquiry answers
        </h3>
        <p id="inquiry-notice" className="text-xs text-neutral-500">
          {group?.notice ?? ""}
        </p>
      </div>
      <div id="inquiries" className="space-y-2.5">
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
              store={store}
            />
          );
        })}
      </div>
    </section>
  );
}
