import type { JsonValue } from "../api/types";
import { isObject, isString } from "../api/validators";

export interface ExtractedReasoning {
  reasoning: string;
  content: string;
  isStreamingReasoning: boolean;
}

export interface DeltaReasoningPayload {
  reasoningDelta: string;
  contentDelta: string;
}

/**
 * Inspect an ephemeral `model_delta` frame and split any reasoning channel
 * payload from normal assistant text.
 */
export function extractModelDeltaChannels(
  text: string | null,
  data: JsonValue,
): DeltaReasoningPayload {
  const chunk = text ?? "";
  if (isObject(data)) {
    const channel = isString(data.channel) ? data.channel.toLowerCase() : "";
    const kind = isString(data.type) ? data.type.toLowerCase() : "";
    if (
      channel === "reasoning" ||
      channel === "thinking" ||
      kind === "reasoning" ||
      kind === "thinking"
    ) {
      const extra = isString(data.reasoning)
        ? data.reasoning
        : isString(data.thinking)
          ? data.thinking
          : "";
      return { reasoningDelta: chunk || extra, contentDelta: "" };
    }
    if (isString(data.reasoning) && data.reasoning.length > 0) {
      return { reasoningDelta: data.reasoning, contentDelta: chunk };
    }
    if (isString(data.thinking) && data.thinking.length > 0) {
      return { reasoningDelta: data.thinking, contentDelta: chunk };
    }
  }
  return { reasoningDelta: "", contentDelta: chunk };
}

const OPEN_TAG_RE = /<(think|thinking)>/gi;

/**
 * Extract `<think>...</think>` / `<thinking>...</thinking>` blocks from
 * assistant text (ignoring fenced code blocks) and combine with any explicit
 * reasoning text provided separately.
 */
export function splitReasoningContent(
  rawText: string,
  explicitReasoning?: string | null,
): ExtractedReasoning {
  const reasoningParts: string[] = [];
  if (explicitReasoning && explicitReasoning.trim().length > 0) {
    reasoningParts.push(explicitReasoning.trim());
  }

  if (!rawText || !/<(?:think|thinking)>/i.test(rawText)) {
    return {
      reasoning: reasoningParts.join("\n\n"),
      content: rawText,
      isStreamingReasoning: false,
    };
  }

  // Split around fenced code blocks so literal `<think>` examples in code stay untouched.
  const segments = rawText.split(/(```[\s\S]*?```)/g);
  const contentParts: string[] = [];
  let isStreamingReasoning = false;

  for (const segment of segments) {
    if (segment.startsWith("```") && segment.endsWith("```") && segment.length >= 6) {
      contentParts.push(segment);
      continue;
    }

    let cursor = 0;
    OPEN_TAG_RE.lastIndex = 0;
    let match = OPEN_TAG_RE.exec(segment);
    while (match !== null) {
      const openStart = match.index;
      const openEnd = openStart + match[0].length;
      const tagName = (match[1] ?? "think").toLowerCase();
      const closeTag = `</${tagName}>`;

      if (openStart > cursor) {
        contentParts.push(segment.slice(cursor, openStart));
      }

      const lowerRest = segment.slice(openEnd).toLowerCase();
      const closeRelIdx = lowerRest.indexOf(closeTag);
      if (closeRelIdx === -1) {
        // Unclosed reasoning tag during live streaming.
        const inner = segment.slice(openEnd);
        if (inner.length > 0) {
          reasoningParts.push(inner);
        }
        isStreamingReasoning = true;
        cursor = segment.length;
        break;
      }

      const inner = segment.slice(openEnd, openEnd + closeRelIdx).trim();
      if (inner.length > 0) {
        reasoningParts.push(inner);
      }
      cursor = openEnd + closeRelIdx + closeTag.length;
      OPEN_TAG_RE.lastIndex = cursor;
      match = OPEN_TAG_RE.exec(segment);
    }

    if (cursor < segment.length) {
      contentParts.push(segment.slice(cursor));
    }
  }

  return {
    reasoning: reasoningParts.join("\n\n").trim(),
    content: contentParts.join("").replace(/^\n+/, ""),
    isStreamingReasoning,
  };
}
