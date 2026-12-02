import type {
  CallResource,
  EphemeralUpdateItem,
  HistoryItem,
  InquiryFact,
  InquiryOrigin,
  InputReference,
  JsonObject,
  JsonValue,
  ModelResource,
  RuntimeList,
  RuntimeObservationItem,
  SessionConfiguration,
  SessionResource,
  SessionSummary,
} from "./types";

export const isObject = (value: unknown): value is JsonObject =>
  value !== null && typeof value === "object" && !Array.isArray(value);

export const isString = (value: unknown): value is string => typeof value === "string";

export const isNonBlank = (value: unknown): value is string =>
  isString(value) && value.trim().length > 0;

export const isNonNegativeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

export const isNullable = <T>(
  value: unknown,
  check: (item: unknown) => item is T,
): value is T | null => value === null || check(value);

export const isArrayOf = <T>(
  value: unknown,
  check: (item: unknown) => item is T,
): value is T[] => Array.isArray(value) && value.every(check);

export const hasExactKeys = (value: unknown, keys: readonly string[]): value is JsonObject =>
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

export function recordFields(value: unknown, type: string): JsonObject | null {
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

export function decodedJSON(value: unknown): JsonValue {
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

const isReference = (value: unknown): value is InputReference =>
  isObject(value) && isString(value.event_id) && isString(value.type);

const isCall = (value: unknown): value is CallResource =>
  isObject(value) &&
  isString(value.call_id) &&
  isString(value.kind) &&
  (value.status === "before" || value.status === "executing" || value.status === "completed") &&
  typeof value.waiting === "boolean" &&
  isObject(value.request) &&
  (["start", "result", "attempt_failure", "retry"] as const).every((key) =>
    isNullable(value[key], isObject),
  );

const isConfiguration = (value: unknown): value is SessionConfiguration =>
  isObject(value) &&
  isString(value.system_prompt) &&
  isNonNegativeInt(value.max_operations_per_run) &&
  isNullable(value.tools, (v): v is string[] => isArrayOf(v, isString)) &&
  isObject(value.model) &&
  isString(value.model.name) &&
  isNullable(value.model.reasoning_effort, isString) &&
  isNullable(value.model.context_window_tokens, isNonNegativeInt) &&
  isObject(value.extension_config) &&
  Object.values(value.extension_config).every(isObject);

export const validateSessionResource = (value: unknown): value is SessionResource =>
  isObject(value) &&
  isString(value.session_id) &&
  isNonNegativeInt(value.version) &&
  isConfiguration(value.config) &&
  isObject(value.metadata) &&
  isArrayOf(value.pending_inputs, isReference) &&
  isArrayOf(value.calls, isCall);

export const validateHistoryItem = (item: unknown): item is HistoryItem =>
  isObject(item) &&
  isNonNegativeInt(item.index) &&
  isString(item.recorded_at) &&
  isObject(item.event);

export const validateHistory = (value: unknown): value is HistoryItem[] =>
  isArrayOf(value, validateHistoryItem) && value.every((item, index) => item.index === index);

export const validateEphemeralItem = (item: unknown): item is EphemeralUpdateItem =>
  isObject(item) &&
  Object.keys(item).sort().join(",") === "call_id,data,kind,session_id,text,timestamp" &&
  isNonBlank(item.session_id) &&
  isNonBlank(item.call_id) &&
  (item.kind === "model_delta" || item.kind === "tool_progress") &&
  isNullable(item.text, isString) &&
  isNonBlank(item.timestamp);

export const validateSessions = (value: unknown): value is SessionSummary[] =>
  isArrayOf(value, (item): item is SessionSummary => isObject(item) && isString(item.session_id)) &&
  new Set(value.map((item) => item.session_id)).size === value.length;

export const validateRuntimes = (value: unknown): value is RuntimeList =>
  isObject(value) &&
  isArrayOf(value.runtimes, isString) &&
  new Set(value.runtimes).size === value.runtimes.length;

export const validateModels = (value: unknown): value is ModelResource[] =>
  isArrayOf(
    value,
    (item): item is ModelResource =>
      isObject(item) &&
      (["name", "provider_id", "provider_type", "vendor", "model_id"] as const).every((key) =>
        isString(item[key]),
      ) &&
      isNonBlank(item.name),
  ) && new Set(value.map((item) => item.name)).size === value.length;

export const validateRuntimeObservationItem = (item: unknown): item is RuntimeObservationItem =>
  isObject(item) &&
  (item.kind === "session_created" ||
    item.kind === "session_metadata_updated" ||
    item.kind === "session_state_changed") &&
  isString(item.session_id) &&
  isObject(item.summary) &&
  isString(item.summary.session_id) &&
  isString(item.timestamp);

export function extractInquiryFact(value: CallResource, identity: string): InquiryFact | null {
  const request = eventFields(value.request, "ToolCallRequestEvent");
  const start = eventFields(value.start, "CallStartedEvent");
  if (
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

const ALLOWED_OVERRIDE_FIELDS = [
  "extension_config",
  "tools",
  "max_operations_per_run",
  "context_window_tokens",
  "system_prompt",
  "reasoning_effort",
  "metadata",
] as const;

export function parseCreationOverrides(draft: string): { value: JsonObject; source: string } {
  if (!draft.trim()) return { value: {}, source: "{}" };
  const value: unknown = JSON.parse(draft);
  if (!isObject(value)) {
    throw new Error("Configuration overrides must be a JSON object");
  }
  const tokens =
    draft.match(/"(?:\\[\s\S]|[^"\\])*"|[{}[\]:]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g) ?? [];
  const keys: (Set<string> | null)[] = [];
  for (let index = 0; index < tokens.length; index += 1) {
    const item = tokens[index]!;
    if (item === "{") {
      keys.push(new Set());
    } else if (item === "[") {
      keys.push(null);
    } else if (item === "}" || item === "]") {
      keys.pop();
    } else if (item.startsWith('"') && tokens[index + 1] === ":") {
      const name = JSON.parse(item) as string;
      const top = keys.at(-1);
      if (top && top.has(name)) {
        throw new Error(`Duplicate configuration field: ${name}`);
      }
      top?.add(name);
    } else if (/^-?\d/.test(item)) {
      if (!Number.isFinite(Number(item))) {
        throw new Error("Use finite JSON numbers");
      }
      if (!/[.eE]/.test(item) && !Number.isSafeInteger(Number(item))) {
        throw new Error("Use integers within the browser's exact range");
      }
    }
  }
  if (
    Object.keys(value).some(
      (key) => !(ALLOWED_OVERRIDE_FIELDS as readonly string[]).includes(key),
    )
  ) {
    throw new Error("Unknown configuration override field");
  }
  return { value, source: draft.trim() };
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
