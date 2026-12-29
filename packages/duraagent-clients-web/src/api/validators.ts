import * as v from "valibot";
import type {
  CallResource,
  EphemeralUpdateItem,
  HistoryItem,
  InquiryFact,
  InquiryOrigin,
  JsonObject,
  JsonValue,
  ModelResource,
  RuntimeObservationItem,
  SessionResource,
  SessionSummary,
} from "./types";

const NonBlankStringSchema = v.pipe(
  v.string(),
  v.check((value) => value.trim().length > 0),
);

const NonNegativeSafeIntSchema = v.pipe(v.number(), v.safeInteger(), v.minValue(0));

const PositiveIntSchema = v.pipe(v.number(), v.integer(), v.minValue(1));

const PlainObjectSchema = v.custom<JsonObject>(
  (value) => value !== null && typeof value === "object" && !Array.isArray(value),
);

export const isObject = (value: unknown): value is JsonObject =>
  v.is(PlainObjectSchema, value);

export const isString = (value: unknown): value is string => typeof value === "string";

export const isNonBlank = (value: unknown): value is string =>
  v.is(NonBlankStringSchema, value);

const hasExactKeys = (value: unknown, keys: readonly string[]): value is JsonObject =>
  isObject(value) &&
  Object.keys(value).sort().join(",") === [...keys].sort().join(",");

export function sameJSON(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (Array.isArray(left)) {
    return (
      Array.isArray(right) &&
      left.length === right.length &&
      left.every((item, index) => sameJSON(item, right[index]))
    );
  }
  return (
    isObject(left) &&
    isObject(right) &&
    Object.keys(left).length === Object.keys(right).length &&
    Object.keys(left).every((key) => Object.hasOwn(right, key) && sameJSON(left[key], right[key]))
  );
}

function recordFields(value: unknown, type: string): JsonObject | null {
  return hasExactKeys(value, ["type", "fields"]) &&
    value.type === type &&
    isObject(value.fields)
    ? value.fields
    : null;
}

export function eventFields(value: unknown, type: string): JsonObject | null {
  if (!hasExactKeys(value, ["version", "record"]) || value.version !== 1) return null;
  const fields = recordFields(value.record, type);
  return fields && isNonBlank(fields.event_id) && isNonBlank(fields.session_id) ? fields : null;
}

function decodedJSON(value: unknown): JsonValue {
  if (
    value === null ||
    isString(value) ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  ) {
    return value;
  }
  if (Array.isArray(value)) return value.map(decodedJSON);
  if (hasExactKeys(value, ["object"]) && isObject(value.object)) {
    return Object.fromEntries(
      Object.entries(value.object).map(([key, item]) => [key, decodedJSON(item)]),
    );
  }
  throw new Error("Unsupported JSON fact encoding");
}

const InputReferenceSchema = v.looseObject({
  event_id: v.string(),
  type: v.string(),
  disposition: v.picklist(["queued", "pending"]),
});

const CallResourceSchema = v.looseObject({
  call_id: v.string(),
  kind: v.string(),
  status: v.picklist(["before", "executing", "completed"]),
  waiting: v.boolean(),
  awaiting_external_result: v.boolean(),
  request: PlainObjectSchema,
  start: v.nullable(PlainObjectSchema),
  result: v.nullable(PlainObjectSchema),
  attempt_failure: v.nullable(PlainObjectSchema),
  retry: v.nullable(PlainObjectSchema),
});

const SessionConfigurationSchema = v.looseObject({
  system_prompt: v.string(),
  max_operations_per_run: NonNegativeSafeIntSchema,
  tools: v.nullable(v.array(v.string())),
  model: v.looseObject({
    name: v.string(),
    reasoning_effort: v.nullable(v.string()),
    context_window_tokens: v.nullable(NonNegativeSafeIntSchema),
  }),
  extension_config: v.record(v.string(), PlainObjectSchema),
});

const SessionUsageMetricsSchema = v.looseObject({
  input_tokens: NonNegativeSafeIntSchema,
  output_tokens: NonNegativeSafeIntSchema,
  total_tokens: NonNegativeSafeIntSchema,
  latest_input_tokens: v.nullable(NonNegativeSafeIntSchema),
  context_window_tokens: v.nullable(NonNegativeSafeIntSchema),
  model_call_count: NonNegativeSafeIntSchema,
  tool_call_count: NonNegativeSafeIntSchema,
  compaction_count: NonNegativeSafeIntSchema,
  tool_durations_ms: v.record(v.string(), NonNegativeSafeIntSchema),
});

const SessionResourceSchema = v.looseObject({
  session_id: v.string(),
  version: NonNegativeSafeIntSchema,
  config: SessionConfigurationSchema,
  metadata: PlainObjectSchema,
  pending_inputs: v.array(InputReferenceSchema),
  calls: v.array(CallResourceSchema),
  usage: v.optional(SessionUsageMetricsSchema),
});

const HistoryItemSchema = v.looseObject({
  index: NonNegativeSafeIntSchema,
  recorded_at: v.string(),
  event: PlainObjectSchema,
});

const HistorySchema = v.pipe(
  v.array(HistoryItemSchema),
  v.check((items) => items.every((item, index) => item.index === index)),
);

const EphemeralUpdateItemSchema = v.pipe(
  v.strictObject({
    session_id: NonBlankStringSchema,
    call_id: NonBlankStringSchema,
    kind: v.picklist(["model_delta", "tool_progress"]),
    text: v.nullable(v.string()),
    data: v.unknown(),
    timestamp: NonBlankStringSchema,
  }),
  v.check((item) => Object.hasOwn(item, "data")),
);

const SessionsSchema = v.pipe(
  v.array(v.looseObject({ session_id: v.string() })),
  v.check((items) => new Set(items.map((item) => item.session_id)).size === items.length),
);

const ModelResourceSchema = v.looseObject({
  name: NonBlankStringSchema,
  provider_id: v.string(),
  provider_type: v.string(),
  vendor: v.string(),
  model_id: v.string(),
  display_name: v.optional(NonBlankStringSchema),
  reasoning_efforts: v.optional(
    v.pipe(
      v.array(NonBlankStringSchema),
      v.check((efforts) => new Set(efforts).size === efforts.length),
    ),
  ),
  max_context_window_tokens: v.optional(PositiveIntSchema),
  max_output_tokens: v.optional(PositiveIntSchema),
});

const ModelsSchema = v.pipe(
  v.array(ModelResourceSchema),
  v.check((items) => new Set(items.map((item) => item.name)).size === items.length),
);

const RuntimeObservationItemSchema = v.looseObject({
  kind: v.picklist([
    "session_created",
    "session_metadata_updated",
    "session_config_updated",
    "session_state_changed",
  ]),
  session_id: v.string(),
  summary: v.looseObject({ session_id: v.string() }),
  timestamp: v.string(),
});

export const validateSessionResource = (value: unknown): value is SessionResource =>
  v.is(SessionResourceSchema, value);

export const validateHistoryItem = (item: unknown): item is HistoryItem =>
  v.is(HistoryItemSchema, item);

export const validateHistory = (value: unknown): value is HistoryItem[] =>
  v.is(HistorySchema, value);

export const validateEphemeralItem = (item: unknown): item is EphemeralUpdateItem =>
  v.is(EphemeralUpdateItemSchema, item);

export const validateSessions = (value: unknown): value is SessionSummary[] =>
  v.is(SessionsSchema, value);

export const validateModels = (value: unknown): value is ModelResource[] =>
  v.is(ModelsSchema, value);

export const validateRuntimeObservationItem = (item: unknown): item is RuntimeObservationItem =>
  v.is(RuntimeObservationItemSchema, item);

export function extractInquiryFact(value: CallResource, identity: string): InquiryFact | null {
  const request = eventFields(value.request, "ToolCallRequestEvent");
  const start = eventFields(value.start, "CallStartedEvent");
  if (
    !value.awaiting_external_result ||
    value.kind !== "tool" ||
    value.status !== "executing" ||
    value.result !== null ||
    !isNonBlank(value.call_id) ||
    request?.name !== "inquire" ||
    request.session_id !== identity ||
    start?.session_id !== identity ||
    request.call_id !== value.call_id ||
    start.call_id !== value.call_id ||
    request.event_id === start.event_id
  ) {
    return null;
  }
  const args = decodedJSON(request.arguments);
  const spec = recordFields(start.result_spec, "ToolResultSpec");
  if (
    !hasExactKeys(args, ["prompt"]) ||
    !isString(args.prompt) ||
    !spec ||
    spec.expires_at !== null ||
    !sameJSON(decodedJSON(spec.result_schema), {
      type: "object",
      properties: { answer: {} },
      required: ["answer"],
      additionalProperties: false,
    })
  ) {
    return null;
  }
  const rawOrigin =
    request.origin === null ? null : recordFields(request.origin, "CallOrigin");
  if (
    request.origin !== null &&
    (!rawOrigin ||
      !(["call_id", "point", "key"] as const).every((key) => isNonBlank(rawOrigin[key])) ||
      !(
        rawOrigin.status === "before" ||
        rawOrigin.status === "executing" ||
        rawOrigin.status === "completed"
      ) ||
      rawOrigin.call_id === value.call_id)
  ) {
    return null;
  }
  const origin: InquiryOrigin | null = rawOrigin
    ? {
        call_id: rawOrigin.call_id as string,
        point: rawOrigin.point as string,
        key: rawOrigin.key as string,
        status: rawOrigin.status as InquiryOrigin["status"],
      }
    : null;
  return { prompt: args.prompt, origin };
}

export function validateFiniteExactJson(value: unknown): void {
  JSON.stringify(value, (_key, item: unknown) => {
    if (typeof item === "number" && !Number.isFinite(item)) {
      throw new Error("Use finite JSON numbers");
    }
    if (typeof item === "number" && Number.isInteger(item) && !Number.isSafeInteger(item)) {
      throw new Error("Integer exceeds the browser's exact range; use a string if appropriate");
    }
    return item;
  });
}
