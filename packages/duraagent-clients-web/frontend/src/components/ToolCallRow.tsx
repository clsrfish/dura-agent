import { ChevronDown, ChevronRight, ShieldQuestion, Wrench } from "lucide-react";
import { useState } from "react";
import type { EphemeralDisplayEntry } from "../api/types";
import { type ConversationItem, formatArgPreview, type ToolCallStatus } from "../state/conversation";

type ToolConversationItem = Extract<ConversationItem, { kind: "tool" }>;

const STATUS_BADGE: Record<ToolCallStatus, string> = {
  running: "bg-sky-50 text-sky-700 border-sky-200",
  waiting: "bg-amber-50 text-amber-800 border-amber-200",
  succeeded: "bg-emerald-50 text-emerald-700 border-emerald-200",
  failed: "bg-red-50 text-red-700 border-red-200",
};

interface ToolCallRowProps {
  item: ToolConversationItem;
  progress?: EphemeralDisplayEntry;
}

export function ToolCallRow({ item, progress }: ToolCallRowProps) {
  const [expanded, setExpanded] = useState(false);
  const preview = formatArgPreview(item.arguments);
  const isInquiry = item.name === "inquire";

  return (
    <div
      data-tool-call-id={item.callId}
      data-tool-status={item.status}
      className="tool-call-row overflow-hidden rounded-lg border border-neutral-200/80 bg-white transition-colors hover:border-neutral-300"
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs transition-colors hover:bg-neutral-50/80"
      >
        {expanded ? (
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
        )}
        {isInquiry ? (
          <ShieldQuestion className="h-3.5 w-3.5 shrink-0 text-amber-600" />
        ) : (
          <Wrench className="h-3.5 w-3.5 shrink-0 text-neutral-500" />
        )}
        <span className="font-mono-code shrink-0 font-semibold text-neutral-800">
          {item.name}
        </span>
        <span className="font-mono-code min-w-0 flex-1 truncate text-[11px] text-neutral-500">
          {preview}
        </span>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${STATUS_BADGE[item.status]}`}
        >
          {item.status}
        </span>
      </button>

      {progress && !expanded && (
        <div className="border-t border-neutral-100 bg-neutral-50/60 px-3 py-1.5 text-[11px] text-neutral-600">
          <span className="font-mono-code break-words">{progress.text}</span>
        </div>
      )}

      {expanded && (
        <div className="space-y-2.5 border-t border-neutral-100 bg-neutral-50/70 p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-neutral-500">
            <span className="font-mono-code">Call ID: {item.callId}</span>
            {item.originCallId && (
              <span className="font-mono-code">Origin: {item.originCallId}</span>
            )}
          </div>

          <div className="space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-neutral-500">
              Arguments
            </div>
            <pre className="font-mono-code max-h-60 overflow-auto rounded-md border border-neutral-200/80 bg-white p-2.5 text-[11px] leading-relaxed text-neutral-800">
              {JSON.stringify(item.arguments, null, 2)}
            </pre>
          </div>

          {item.hasResult && (
            <div className="space-y-1">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-neutral-500">
                Result
              </div>
              <pre className="font-mono-code max-h-72 overflow-auto rounded-md border border-neutral-200/80 bg-white p-2.5 text-[11px] leading-relaxed text-neutral-800">
                {JSON.stringify(item.result, null, 2)}
              </pre>
            </div>
          )}

          {item.failureReason && (
            <div className="rounded-md border border-amber-200 bg-amber-50/80 px-2.5 py-1.5 text-[11px] text-amber-900">
              Attempt failed: {item.failureReason}
              {item.retryAt ? ` (retry scheduled: ${item.retryAt})` : ""}
            </div>
          )}

          {progress && (
            <div className="space-y-1">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-neutral-500">
                Live progress
              </div>
              <pre className="font-mono-code max-h-40 overflow-auto rounded-md border border-neutral-200/80 bg-white p-2.5 text-[11px] text-neutral-700">
                {[
                  progress.text,
                  progress.data !== null && progress.data !== undefined
                    ? JSON.stringify(progress.data, null, 2)
                    : "",
                ]
                  .filter(Boolean)
                  .join("\n")}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
