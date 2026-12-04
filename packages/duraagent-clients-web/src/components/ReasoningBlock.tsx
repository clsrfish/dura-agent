import { Brain, ChevronDown, ChevronRight } from "lucide-react";

interface ReasoningBlockProps {
  callId: string;
  reasoning: string;
  streaming?: boolean;
  expanded: boolean;
  onToggle: (callId: string) => void;
}

export function ReasoningBlock({
  callId,
  reasoning,
  streaming = false,
  expanded,
  onToggle,
}: ReasoningBlockProps) {
  const lineCount = reasoning ? reasoning.split("\n").length : 0;

  return (
    <div
      data-reasoning-block={callId}
      data-reasoning-expanded={expanded ? "true" : "false"}
      className="mb-2.5 overflow-hidden rounded-lg border border-neutral-200/80 bg-neutral-50/70"
    >
      <button
        type="button"
        data-reasoning-toggle={callId}
        aria-expanded={expanded}
        onClick={() => onToggle(callId)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs text-neutral-600 transition-colors hover:bg-neutral-100/80 hover:text-neutral-900"
      >
        {expanded ? (
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
        )}
        <Brain
          className={`h-3.5 w-3.5 shrink-0 ${
            streaming ? "animate-pulse text-amber-500" : "text-neutral-400"
          }`}
        />
        <span className="font-medium text-neutral-700">
          {streaming ? "Thinking…" : "Reasoning"}
        </span>
        {lineCount > 0 && (
          <span className="ml-auto shrink-0 text-[10px] text-neutral-400">
            {lineCount === 1 ? "1 line" : `${lineCount} lines`}
          </span>
        )}
      </button>

      {expanded && (
        <div
          data-reasoning-content={callId}
          className="max-h-64 overflow-y-auto border-t border-neutral-200/70 bg-white/70 px-3 py-2 text-xs leading-relaxed text-neutral-600"
        >
          <pre className="font-mono-code whitespace-pre-wrap break-words text-[11px] leading-relaxed text-neutral-600">
            {reasoning}
          </pre>
        </div>
      )}
    </div>
  );
}
