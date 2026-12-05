import {
  ChevronDown,
  ChevronRight,
  Code2,
  FileCode2,
  FileDiff,
  Search,
  ShieldQuestion,
  Terminal,
  Wrench,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { EphemeralDisplayEntry } from "../api/types";
import { type ConversationItem, formatArgPreview, type ToolCallStatus } from "../state/conversation";
import { classifyToolPreview, type DiffLine } from "../state/toolFormat";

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
  durationMs?: number;
}

function formatDurationMs(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function DiffLinesView({ lines }: { lines: DiffLine[] }) {
  return (
    <div
      data-tool-diff="true"
      className="font-mono-code max-h-72 overflow-auto rounded-md border border-neutral-200/80 bg-white text-[11px] leading-relaxed"
    >
      {lines.map((line, idx) => {
        if (line.kind === "header") {
          return (
            <div
              key={idx}
              className="border-b border-neutral-100 bg-neutral-100/80 px-2.5 py-0.5 font-semibold text-neutral-600 whitespace-pre"
            >
              {line.text}
            </div>
          );
        }
        if (line.kind === "hunk") {
          return (
            <div
              key={idx}
              className="bg-sky-50/80 px-2.5 py-0.5 text-sky-800 whitespace-pre"
            >
              {line.text}
            </div>
          );
        }
        const rowClass =
          line.kind === "added"
            ? "bg-emerald-50/90 text-emerald-950"
            : line.kind === "removed"
              ? "bg-red-50/90 text-red-950"
              : "text-neutral-700";
        const marker = line.kind === "added" ? "+" : line.kind === "removed" ? "-" : " ";
        const markerClass =
          line.kind === "added"
            ? "text-emerald-700"
            : line.kind === "removed"
              ? "text-red-700"
              : "text-neutral-400";
        return (
          <div
            key={idx}
            data-diff-line={line.kind}
            className={`flex min-w-max px-2 py-0.5 ${rowClass}`}
          >
            <span
              className={`mr-2 inline-block w-3 shrink-0 select-none font-semibold ${markerClass}`}
              aria-hidden="true"
            >
              {marker}
            </span>
            <span className="whitespace-pre">{line.text}</span>
          </div>
        );
      })}
    </div>
  );
}

export function ToolCallRow({ item, progress, durationMs }: ToolCallRowProps) {
  const [expanded, setExpanded] = useState(false);
  const [showRaw, setShowRaw] = useState(false);
  const preview = formatArgPreview(item.arguments);
  const isInquiry = item.name === "inquire";

  const structured = useMemo(
    () => classifyToolPreview(item.name, item.arguments, item.result, item.hasResult),
    [item.name, item.arguments, item.result, item.hasResult],
  );

  const rowIcon = isInquiry ? (
    <ShieldQuestion className="h-3.5 w-3.5 shrink-0 text-amber-600" />
  ) : structured.kind === "edit_diff" || structured.kind === "unified_diff" ? (
    <FileDiff className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
  ) : structured.kind === "shell" ? (
    <Terminal className="h-3.5 w-3.5 shrink-0 text-neutral-600" />
  ) : structured.kind === "file_view" ? (
    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-sky-600" />
  ) : structured.kind === "grep" ? (
    <Search className="h-3.5 w-3.5 shrink-0 text-neutral-500" />
  ) : (
    <Wrench className="h-3.5 w-3.5 shrink-0 text-neutral-500" />
  );

  return (
    <div
      data-tool-call-id={item.callId}
      data-tool-status={item.status}
      data-tool-preview={structured.kind}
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
        {rowIcon}
        <span className="font-mono-code shrink-0 font-semibold text-neutral-800">
          {item.name}
        </span>
        <span className="font-mono-code min-w-0 flex-1 truncate text-[11px] text-neutral-500">
          {preview}
        </span>
        {(structured.kind === "edit_diff" || structured.kind === "unified_diff") && (
          <span className="font-mono-code hidden shrink-0 items-center gap-1 text-[10px] sm:inline-flex">
            <span className="text-emerald-700">{`+${structured.additions}`}</span>
            <span className="text-red-700">{`-${structured.deletions}`}</span>
          </span>
        )}
        {durationMs !== undefined && (
          <span
            data-tool-duration-ms={durationMs}
            className="font-mono-code shrink-0 text-[10px] text-neutral-400"
          >
            {formatDurationMs(durationMs)}
          </span>
        )}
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
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono-code">Call ID: {item.callId}</span>
              {item.originCallId && (
                <span className="font-mono-code">Origin: {item.originCallId}</span>
              )}
            </div>
            {structured.kind !== "generic" && (
              <button
                type="button"
                onClick={() => setShowRaw((prev) => !prev)}
                className="inline-flex items-center gap-1 rounded border border-neutral-200 bg-white px-2 py-0.5 text-[10px] font-medium text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
              >
                <Code2 className="h-3 w-3" />
                <span>{showRaw ? "Formatted view" : "Raw JSON"}</span>
              </button>
            )}
          </div>

          {!showRaw && structured.kind === "edit_diff" && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-mono-code truncate font-medium text-neutral-800">
                  {structured.path}
                </span>
                <div className="flex shrink-0 items-center gap-2 font-mono-code text-[10px]">
                  <span className="text-emerald-700">{`+${structured.additions}`}</span>
                  <span className="text-red-700">{`-${structured.deletions}`}</span>
                  {structured.replacements !== null && (
                    <span className="rounded bg-neutral-200/70 px-1.5 py-0.5 text-neutral-700">
                      {`${structured.replacements} replaced`}
                    </span>
                  )}
                </div>
              </div>
              <DiffLinesView lines={structured.lines} />
            </div>
          )}

          {!showRaw && structured.kind === "unified_diff" && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-mono-code truncate font-medium text-neutral-800">
                  {structured.title}
                </span>
                <div className="flex shrink-0 items-center gap-2 font-mono-code text-[10px]">
                  <span className="text-emerald-700">{`+${structured.additions}`}</span>
                  <span className="text-red-700">{`-${structured.deletions}`}</span>
                </div>
              </div>
              <DiffLinesView lines={structured.lines} />
            </div>
          )}

          {!showRaw && structured.kind === "shell" && (
            <div data-tool-shell="true" className="space-y-2">
              <div className="overflow-hidden rounded-md border border-neutral-200/80 bg-neutral-900 text-neutral-100">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-800 px-2.5 py-1.5 text-[11px]">
                  <span className="font-mono-code min-w-0 flex-1 break-all text-neutral-100">
                    {`$ ${structured.command}`}
                  </span>
                  <div className="flex shrink-0 items-center gap-1.5 text-[10px]">
                    {structured.cwd && (
                      <span className="font-mono-code text-neutral-400">{structured.cwd}</span>
                    )}
                    {structured.exitCode !== null && (
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono-code font-medium ${
                          structured.exitCode === 0
                            ? "bg-emerald-900/70 text-emerald-200"
                            : "bg-red-900/70 text-red-200"
                        }`}
                      >
                        {`exit ${structured.exitCode}`}
                      </span>
                    )}
                    {structured.timedOut && (
                      <span className="rounded bg-amber-900/70 px-1.5 py-0.5 font-medium text-amber-200">
                        timed out
                      </span>
                    )}
                  </div>
                </div>
                {structured.stdout && (
                  <pre className="font-mono-code max-h-60 overflow-auto p-2.5 text-[11px] leading-relaxed text-neutral-100">
                    {structured.stdout}
                  </pre>
                )}
                {structured.stderr && (
                  <pre className="font-mono-code max-h-48 overflow-auto border-t border-neutral-800 bg-red-950/40 p-2.5 text-[11px] leading-relaxed text-red-200">
                    {structured.stderr}
                  </pre>
                )}
                {!structured.stdout && !structured.stderr && item.hasResult && (
                  <div className="px-2.5 py-2 font-mono-code text-[11px] text-neutral-400">
                    (no output)
                  </div>
                )}
              </div>
              {structured.truncated && (
                <p className="text-[11px] text-neutral-500">Output truncated.</p>
              )}
            </div>
          )}

          {!showRaw && structured.kind === "file_view" && (
            <div data-tool-file={structured.mode} className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-mono-code truncate font-medium text-neutral-800">
                  {structured.path}
                </span>
                {structured.meta && (
                  <span className="shrink-0 text-[10px] text-neutral-500">{structured.meta}</span>
                )}
              </div>
              <pre className="font-mono-code max-h-72 overflow-auto rounded-md border border-neutral-200/80 bg-white p-2.5 text-[11px] leading-relaxed text-neutral-800">
                {structured.content}
              </pre>
            </div>
          )}

          {!showRaw && structured.kind === "grep" && (
            <div data-tool-grep="true" className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-mono-code truncate font-medium text-neutral-800">
                  {`/${structured.pattern}/`}
                </span>
                <span className="shrink-0 text-[10px] text-neutral-500">
                  {structured.matches.length === 1
                    ? "1 match"
                    : `${structured.matches.length} matches`}
                  {structured.truncated ? " (truncated)" : ""}
                </span>
              </div>
              {structured.matches.length === 0 ? (
                <p className="rounded-md border border-neutral-200/80 bg-white px-2.5 py-2 text-[11px] text-neutral-500">
                  No matches found.
                </p>
              ) : (
                <div className="font-mono-code max-h-64 overflow-auto rounded-md border border-neutral-200/80 bg-white divide-y divide-neutral-100 text-[11px]">
                  {structured.matches.map((match, idx) => (
                    <div key={idx} className="px-2.5 py-1.5">
                      <span className="font-medium text-sky-700">
                        {match.line !== null ? `${match.path}:${match.line}` : match.path}
                      </span>
                      <div className="mt-0.5 whitespace-pre-wrap break-words text-neutral-800">
                        {match.text}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {(showRaw || structured.kind === "generic") && (
            <>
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
            </>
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
