import type {
  CallResource,
  ContentBlockInput,
  HistoryItem,
  InboxDisposition,
  JsonObject,
  JsonValue,
  SessionResource,
} from "../api/types";
import { isObject, isString } from "../api/validators";
import { decodeHistoryContentBlocks } from "./attachments";
import { splitReasoningContent } from "./reasoning";

export type ToolCallStatus = "running" | "waiting" | "succeeded" | "failed";

export type ConversationItem =
  | {
      kind: "user";
      id: string;
      eventId: string;
      content: string;
      attachments: ContentBlockInput[];
      disposition: InboxDisposition | null;
      recordedAt: string;
    }
  | {
      kind: "assistant";
      id: string;
      callId: string;
      content: string;
      reasoning: string;
      outcome: "succeeded" | "failed";
      error: string | null;
      historyIndex: number;
      canForkHere: boolean;
      recordedAt: string;
    }
  | {
      kind: "tool";
      id: string;
      callId: string;
      name: string;
      arguments: JsonObject;
      status: ToolCallStatus;
      result: JsonValue | undefined;
      hasResult: boolean;
      failureReason: string | null;
      retryAt: string | null;
      originCallId: string | null;
      recordedAt: string;
    }
  | {
      kind: "turn_limit";
      id: string;
      limit: number | null;
      operations: number | null;
      recordedAt: string;
    }
  | {
      kind: "cancelled";
      id: string;
      reason: string;
      cancelledCallIds: string[];
      recordedAt: string;
    }
  | {
      kind: "external";
      id: string;
      source: string;
      name: string;
      value: JsonValue;
      recordedAt: string;
    }
  | {
      kind: "model_retry";
      id: string;
      callId: string;
      reason: string;
      recordedAt: string;
    }
  | {
      kind: "config_updated";
      id: string;
      modelName: string | null;
      reasoningEffort: string | null;
      contextWindowTokens: number | null;
      maxOperationsPerRun: number | null;
      recordedAt: string;
    }
  | {
      kind: "binding_updated";
      id: string;
      extensionIds: string[];
      recordedAt: string;
    };

export function extractEvent(item: HistoryItem): { type: string; fields: JsonObject } | null {
  if (item.event.version !== 1 || !isObject(item.event.record)) return null;
  const record = item.event.record;
  if (!isString(record.type) || !isObject(record.fields)) return null;
  return { type: record.type, fields: record.fields };
}

export function formatArgPreview(args: JsonObject): string {
  const source =
    Object.keys(args).length === 1 && isObject(args.object) ? args.object : args;
  const entries = Object.entries(source);
  if (entries.length === 0) return "{}";
  const parts = entries.map(([key, value]) => {
    const rendered =
      typeof value === "string"
        ? JSON.stringify(value.length > 48 ? `${value.slice(0, 48)}…` : value)
        : JSON.stringify(value);
    return `${key}: ${rendered}`;
  });
  const joined = parts.join(", ");
  return joined.length > 120 ? `${joined.slice(0, 120)}…` : joined;
}

export function buildConversationItems(
  history: HistoryItem[],
  snapshot: SessionResource | null,
): ConversationItem[] {
  const items: ConversationItem[] = [];
  const toolIndexByCallId = new Map<string, number>();
  const callsById = new Map<string, CallResource>(
    (snapshot?.calls ?? []).map((call) => [call.call_id, call]),
  );
  const pendingByEventId = new Map<string, InboxDisposition>(
    (snapshot?.pending_inputs ?? []).map((ref) => [ref.event_id, ref.disposition]),
  );

  for (const entry of history) {
    const parsed = extractEvent(entry);
    if (!parsed) continue;
    const { type, fields } = parsed;
    const eventId = isString(fields.event_id) ? fields.event_id : `idx-${entry.index}`;

    if (type === "UserInputEvent" && isString(fields.content)) {
      items.push({
        kind: "user",
        id: `user-${eventId}`,
        eventId,
        content: fields.content,
        attachments: decodeHistoryContentBlocks(fields.content_blocks),
        disposition: pendingByEventId.get(eventId) ?? null,
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "ModelResultEvent" && isString(fields.call_id)) {
      const outcome = fields.outcome === "failed" ? "failed" : "succeeded";
      const rawContent = isString(fields.content) ? fields.content : "";
      const explicitReasoning = isString(fields.reasoning) ? fields.reasoning : null;
      const split = splitReasoningContent(rawContent, explicitReasoning);
      const error = isString(fields.error) ? fields.error : null;
      const toolCalls = Array.isArray(fields.tool_calls) ? fields.tool_calls : [];
      // Omit empty successful model responses that only triggered tool calls.
      if (outcome === "succeeded" && split.content.trim() === "" && split.reasoning.trim() === "") {
        continue;
      }
      items.push({
        kind: "assistant",
        id: `assistant-${eventId}`,
        callId: fields.call_id,
        content: split.content,
        reasoning: split.reasoning,
        outcome,
        error,
        historyIndex: entry.index,
        canForkHere: toolCalls.length === 0,
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "ToolCallRequestEvent" && isString(fields.call_id) && isString(fields.name)) {
      const callId = fields.call_id;
      const args = isObject(fields.arguments) ? fields.arguments : {};
      const origin = isObject(fields.origin) && isString(fields.origin.call_id)
        ? fields.origin.call_id
        : null;
      const liveCall = callsById.get(callId);
      const initialStatus: ToolCallStatus = liveCall?.waiting ? "waiting" : "running";
      const toolItem: Extract<ConversationItem, { kind: "tool" }> = {
        kind: "tool",
        id: `tool-${callId}`,
        callId,
        name: fields.name,
        arguments: args,
        status: initialStatus,
        result: undefined,
        hasResult: false,
        failureReason: null,
        retryAt: null,
        originCallId: origin,
        recordedAt: entry.recorded_at,
      };
      toolIndexByCallId.set(callId, items.length);
      items.push(toolItem);
      continue;
    }

    if (type === "CallStartedEvent" && isString(fields.call_id)) {
      const idx = toolIndexByCallId.get(fields.call_id);
      if (idx !== undefined) {
        const existing = items[idx];
        if (existing?.kind === "tool" && isObject(fields.arguments)) {
          existing.arguments = fields.arguments;
        }
      }
      continue;
    }

    if (type === "ToolResultEvent" && isString(fields.call_id)) {
      const idx = toolIndexByCallId.get(fields.call_id);
      if (idx !== undefined) {
        const existing = items[idx];
        if (existing?.kind === "tool") {
          existing.status = fields.outcome === "failed" ? "failed" : "succeeded";
          existing.result = fields.result;
          existing.hasResult = true;
        }
      }
      continue;
    }

    if (type === "CallAttemptFailedEvent" && isString(fields.call_id) && isString(fields.reason)) {
      const idx = toolIndexByCallId.get(fields.call_id);
      if (idx !== undefined) {
        const existing = items[idx];
        if (existing?.kind === "tool") {
          existing.failureReason = fields.reason;
        }
      } else {
        items.push({
          kind: "model_retry",
          id: `retry-${eventId}`,
          callId: fields.call_id,
          reason: fields.reason,
          recordedAt: entry.recorded_at,
        });
      }
      continue;
    }

    if (type === "CallRetryScheduledEvent" && isString(fields.call_id) && isString(fields.retry_at)) {
      const idx = toolIndexByCallId.get(fields.call_id);
      if (idx !== undefined) {
        const existing = items[idx];
        if (existing?.kind === "tool") {
          existing.retryAt = fields.retry_at;
        }
      }
      continue;
    }

    if (type === "TurnLimitReachedEvent") {
      items.push({
        kind: "turn_limit",
        id: `turn-limit-${eventId}`,
        limit: typeof fields.limit === "number" ? fields.limit : null,
        operations: typeof fields.operations === "number" ? fields.operations : null,
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "TurnCancelledEvent") {
      const rawIds = fields.cancelled_call_ids;
      const ids =
        isObject(rawIds) && Array.isArray(rawIds.tuple)
          ? rawIds.tuple.filter((item): item is string => isString(item))
          : Array.isArray(rawIds)
            ? rawIds.filter((item): item is string => isString(item))
            : [];
      items.push({
        kind: "cancelled",
        id: `cancelled-${eventId}`,
        reason: isString(fields.reason) ? fields.reason : "Cancelled by user",
        cancelledCallIds: ids,
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "SessionConfigUpdatedEvent") {
      let modelName: string | null = null;
      let reasoningEffort: string | null = null;
      let contextWindowTokens: number | null = null;
      const rawModel = fields.model;
      if (isObject(rawModel) && rawModel.type === "ModelSettings" && isObject(rawModel.fields)) {
        const mf = rawModel.fields;
        modelName = isString(mf.name) ? mf.name : null;
        reasoningEffort = isString(mf.reasoning_effort) ? mf.reasoning_effort : null;
        contextWindowTokens =
          typeof mf.context_window_tokens === "number" ? mf.context_window_tokens : null;
      }
      const maxOperationsPerRun =
        typeof fields.max_operations_per_run === "number" ? fields.max_operations_per_run : null;
      items.push({
        kind: "config_updated",
        id: `config-${eventId}`,
        modelName,
        reasoningEffort,
        contextWindowTokens,
        maxOperationsPerRun,
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "SessionBindingUpdatedEvent") {
      const rawCfg = fields.extension_config;
      const cfgObj =
        isObject(rawCfg) && isObject(rawCfg.object) && Object.keys(rawCfg).length === 1
          ? rawCfg.object
          : isObject(rawCfg)
            ? rawCfg
            : {};
      items.push({
        kind: "binding_updated",
        id: `binding-${eventId}`,
        extensionIds: Object.keys(cfgObj).sort(),
        recordedAt: entry.recorded_at,
      });
      continue;
    }

    if (type === "ExternalInputEvent" && isString(fields.source) && isString(fields.name)) {
      items.push({
        kind: "external",
        id: `external-${eventId}`,
        source: fields.source,
        name: fields.name,
        value: fields.value ?? null,
        recordedAt: entry.recorded_at,
      });
    }
  }

  return items;
}
