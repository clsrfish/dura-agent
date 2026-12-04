import type { JsonObject, JsonValue } from "../api/types";
import { isObject, isString } from "../api/validators";

export interface DiffLine {
  kind: "context" | "removed" | "added" | "hunk" | "header";
  text: string;
  oldLine?: number | null;
  newLine?: number | null;
}

export type ToolPreview =
  | {
      kind: "edit_diff";
      path: string;
      lines: DiffLine[];
      additions: number;
      deletions: number;
      replacements: number | null;
    }
  | {
      kind: "unified_diff";
      title: string;
      lines: DiffLine[];
      additions: number;
      deletions: number;
    }
  | {
      kind: "shell";
      command: string;
      cwd: string | null;
      exitCode: number | null;
      timedOut: boolean;
      stdout: string;
      stderr: string;
      truncated: boolean;
    }
  | {
      kind: "file_view";
      mode: "read" | "write";
      path: string;
      content: string;
      meta: string;
    }
  | {
      kind: "grep";
      pattern: string;
      matches: Array<{ path: string; line: number | null; text: string }>;
      truncated: boolean;
    }
  | {
      kind: "generic";
    };

/**
 * Unwrap codec.py's `{"object": {...}}` / `{"tuple": [...]}` wrappers so
 * structured tool args and results can be inspected cleanly.
 */
export function unwrapEncodedJson(value: JsonValue | undefined): JsonValue | undefined {
  if (value === undefined || value === null || typeof value !== "object") {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => unwrapEncodedJson(item) ?? null);
  }
  const keys = Object.keys(value);
  if (keys.length === 1 && keys[0] === "object" && isObject(value.object)) {
    return unwrapEncodedJson(value.object);
  }
  if (keys.length === 1 && keys[0] === "tuple" && Array.isArray(value.tuple)) {
    return value.tuple.map((item) => unwrapEncodedJson(item) ?? null);
  }
  const out: JsonObject = {};
  for (const [k, v] of Object.entries(value)) {
    out[k] = unwrapEncodedJson(v) ?? null;
  }
  return out;
}

function asPlainObject(value: JsonValue | undefined): JsonObject | null {
  const unwrapped = unwrapEncodedJson(value);
  return isObject(unwrapped) ? unwrapped : null;
}

const MAX_LCS_LINES = 300;

export function computeLineDiff(oldText: string, newText: string): {
  lines: DiffLine[];
  additions: number;
  deletions: number;
} {
  const oldLines = oldText.length === 0 ? [] : oldText.split("\n");
  const newLines = newText.length === 0 ? [] : newText.split("\n");

  if (oldLines.length > MAX_LCS_LINES || newLines.length > MAX_LCS_LINES) {
    const lines: DiffLine[] = [
      ...oldLines.map((text, idx) => ({
        kind: "removed" as const,
        text,
        oldLine: idx + 1,
        newLine: null,
      })),
      ...newLines.map((text, idx) => ({
        kind: "added" as const,
        text,
        oldLine: null,
        newLine: idx + 1,
      })),
    ];
    return { lines, additions: newLines.length, deletions: oldLines.length };
  }

  const m = oldLines.length;
  const n = newLines.length;
  const stride = n + 1;
  const dp = new Uint16Array((m + 1) * stride);

  for (let i = m - 1; i >= 0; i--) {
    const oldLine = oldLines[i] ?? "";
    const rowOffset = i * stride;
    const nextRowOffset = (i + 1) * stride;
    for (let j = n - 1; j >= 0; j--) {
      if (oldLine === (newLines[j] ?? "")) {
        dp[rowOffset + j] = (dp[nextRowOffset + j + 1] ?? 0) + 1;
      } else {
        const down = dp[nextRowOffset + j] ?? 0;
        const right = dp[rowOffset + j + 1] ?? 0;
        dp[rowOffset + j] = down >= right ? down : right;
      }
    }
  }

  const lines: DiffLine[] = [];
  let i = 0;
  let j = 0;
  let additions = 0;
  let deletions = 0;

  while (i < m && j < n) {
    const oldLine = oldLines[i] ?? "";
    const newLine = newLines[j] ?? "";
    if (oldLine === newLine) {
      lines.push({ kind: "context", text: oldLine, oldLine: i + 1, newLine: j + 1 });
      i++;
      j++;
    } else if ((dp[(i + 1) * stride + j] ?? 0) >= (dp[i * stride + j + 1] ?? 0)) {
      lines.push({ kind: "removed", text: oldLine, oldLine: i + 1, newLine: null });
      deletions++;
      i++;
    } else {
      lines.push({ kind: "added", text: newLine, oldLine: null, newLine: j + 1 });
      additions++;
      j++;
    }
  }
  while (i < m) {
    lines.push({ kind: "removed", text: oldLines[i] ?? "", oldLine: i + 1, newLine: null });
    deletions++;
    i++;
  }
  while (j < n) {
    lines.push({ kind: "added", text: newLines[j] ?? "", oldLine: null, newLine: j + 1 });
    additions++;
    j++;
  }

  return { lines, additions, deletions };
}

export function looksLikeUnifiedDiff(text: string): boolean {
  if (!text.includes("\n")) return false;
  return (
    (/^---\s+\S+/m.test(text) && /^\+\+\+\s+\S+/m.test(text)) ||
    /^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@/m.test(text) ||
    /^diff --git\s+/m.test(text)
  );
}

export function parseUnifiedDiff(text: string): {
  lines: DiffLine[];
  additions: number;
  deletions: number;
} {
  const rawLines = text.split("\n");
  const lines: DiffLine[] = [];
  let additions = 0;
  let deletions = 0;

  for (const line of rawLines) {
    if (line.startsWith("@@")) {
      lines.push({ kind: "hunk", text: line });
    } else if (
      line.startsWith("diff --git") ||
      line.startsWith("--- ") ||
      line.startsWith("+++ ") ||
      line.startsWith("index ")
    ) {
      lines.push({ kind: "header", text: line });
    } else if (line.startsWith("+")) {
      additions++;
      lines.push({ kind: "added", text: line.slice(1) });
    } else if (line.startsWith("-")) {
      deletions++;
      lines.push({ kind: "removed", text: line.slice(1) });
    } else {
      lines.push({ kind: "context", text: line.startsWith(" ") ? line.slice(1) : line });
    }
  }
  return { lines, additions, deletions };
}

export function classifyToolPreview(
  name: string,
  rawArgs: JsonObject,
  rawResult: JsonValue | undefined,
  hasResult: boolean,
): ToolPreview {
  const args = asPlainObject(rawArgs) ?? {};
  const result = hasResult ? asPlainObject(rawResult) : null;

  // 1. edit_file / structured old_str -> new_str diff
  if (
    isString(args.old_str) &&
    isString(args.new_str) &&
    (name === "edit_file" || isString(args.path))
  ) {
    const path = isString(args.path) ? args.path : name;
    const diff = computeLineDiff(args.old_str, args.new_str);
    const replacements =
      result && typeof result.replacements === "number" ? result.replacements : null;
    return {
      kind: "edit_diff",
      path,
      lines: diff.lines,
      additions: diff.additions,
      deletions: diff.deletions,
      replacements,
    };
  }

  // 2. Unified diff / patch in args or result
  const diffCandidates: Array<{ label: string; value: JsonValue | undefined }> = [
    { label: isString(args.path) ? args.path : name, value: args.diff },
    { label: isString(args.path) ? args.path : name, value: args.patch },
    { label: name, value: result?.diff },
    { label: name, value: result?.patch },
    { label: name, value: hasResult && isString(rawResult) ? rawResult : undefined },
  ];
  for (const candidate of diffCandidates) {
    if (isString(candidate.value) && looksLikeUnifiedDiff(candidate.value)) {
      const parsed = parseUnifiedDiff(candidate.value);
      return {
        kind: "unified_diff",
        title: candidate.label,
        lines: parsed.lines,
        additions: parsed.additions,
        deletions: parsed.deletions,
      };
    }
  }

  // 3. run_shell / command execution
  if (name === "run_shell" || (isString(args.command) && result !== null && "exit_code" in result)) {
    const command = isString(args.command)
      ? args.command
      : result && isString(result.command)
        ? result.command
        : "";
    const cwd =
      result && isString(result.cwd)
        ? result.cwd
        : isString(args.cwd)
          ? args.cwd
          : null;
    const exitCode = result && typeof result.exit_code === "number" ? result.exit_code : null;
    const timedOut = Boolean(result && result.timed_out === true);
    const stdout = result && isString(result.stdout) ? result.stdout : "";
    const stderr = result && isString(result.stderr) ? result.stderr : "";
    const truncated = Boolean(result && result.truncated === true);
    return {
      kind: "shell",
      command,
      cwd,
      exitCode,
      timedOut,
      stdout,
      stderr,
      truncated,
    };
  }

  // 4. write_file
  if (name === "write_file" && isString(args.path) && isString(args.content)) {
    const bytes = result && typeof result.bytes_written === "number" ? result.bytes_written : null;
    const created = result && typeof result.created === "boolean" ? result.created : null;
    const metaParts: string[] = [];
    if (created !== null) metaParts.push(created ? "created" : "overwritten");
    if (bytes !== null) metaParts.push(`${bytes} bytes`);
    return {
      kind: "file_view",
      mode: "write",
      path: args.path,
      content: args.content,
      meta: metaParts.join(" · "),
    };
  }

  // 5. read_file
  if (name === "read_file" && result && isString(result.content)) {
    const path = isString(result.path)
      ? result.path
      : isString(args.path)
        ? args.path
        : "file";
    const metaParts: string[] = [];
    if (typeof result.lines_returned === "number" && typeof result.total_lines === "number") {
      metaParts.push(`${result.lines_returned}/${result.total_lines} lines`);
    }
    if (result.truncated === true) metaParts.push("truncated");
    return {
      kind: "file_view",
      mode: "read",
      path,
      content: result.content,
      meta: metaParts.join(" · "),
    };
  }

  // 6. grep_text
  if (name === "grep_text" && result && Array.isArray(result.matches)) {
    const pattern = isString(result.pattern)
      ? result.pattern
      : isString(args.pattern)
        ? args.pattern
        : "";
    const matches: Array<{ path: string; line: number | null; text: string }> = [];
    for (const entry of result.matches) {
      if (isObject(entry) && isString(entry.path) && isString(entry.text)) {
        matches.push({
          path: entry.path,
          line: typeof entry.line === "number" ? entry.line : null,
          text: entry.text,
        });
      }
    }
    return {
      kind: "grep",
      pattern,
      matches,
      truncated: result.truncated === true,
    };
  }

  return { kind: "generic" };
}
