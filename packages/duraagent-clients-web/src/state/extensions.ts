import { makeWriteDescriptor, readResource, sendWriteRequest } from "../api/client";
import type {
  ExtensionListResponse,
  ExtensionResource,
  InvokeExtensionActionResult,
  JsonObject,
  JsonSchemaProperty,
  JsonValue,
  UpdateExtensionResult,
} from "../api/types";
import { isObject, isString } from "../api/validators";

export type SchemaControlKind =
  | "boolean"
  | "enum"
  | "number"
  | "string"
  | "string_array"
  | "object_array"
  | "object"
  | "record"
  | "json";

export function isNullableSchema(prop: JsonSchemaProperty): boolean {
  if (Array.isArray(prop.type) && prop.type.includes("null")) return true;
  if (Array.isArray(prop.anyOf)) {
    return prop.anyOf.some((branch) => branch.type === "null");
  }
  return false;
}

export function primarySchemaType(prop: JsonSchemaProperty): string | undefined {
  if (typeof prop.type === "string") return prop.type;
  if (Array.isArray(prop.type)) {
    return prop.type.find((item) => item !== "null");
  }
  if (Array.isArray(prop.anyOf) && prop.anyOf.length > 0) {
    const nonNull = prop.anyOf.filter((branch) => branch.type !== "null");
    if (nonNull.length === 0) return undefined;
    if (nonNull.every((branch) => branch.type === "number" || branch.type === "integer")) {
      return "number";
    }
    if (nonNull.length === 1 && nonNull[0]) {
      return primarySchemaType(nonNull[0]);
    }
  }
  return undefined;
}

export function resolveSchemaControlKind(prop: JsonSchemaProperty): SchemaControlKind {
  if (Array.isArray(prop.enum) && prop.enum.length > 0) {
    return "enum";
  }
  const primary = primarySchemaType(prop);
  if (primary === "boolean") return "boolean";
  if (primary === "integer" || primary === "number") return "number";
  if (primary === "string") return "string";
  if (primary === "array" && prop.items) {
    const itemType = primarySchemaType(prop.items);
    if (itemType === "string") return "string_array";
    if (
      itemType === "object" &&
      prop.items.properties &&
      Object.keys(prop.items.properties).length > 0
    ) {
      return "object_array";
    }
  }
  if (primary === "object") {
    if (prop.properties && Object.keys(prop.properties).length > 0) {
      return "object";
    }
    return "record";
  }
  return "json";
}

export function buildDefaultObjectFromSchema(schema: JsonSchemaProperty): JsonObject {
  const result: JsonObject = {};
  const properties = schema.properties ?? {};
  for (const [key, prop] of Object.entries(properties)) {
    if (prop.default !== undefined) {
      result[key] = structuredClone(prop.default);
      continue;
    }
    const kind = resolveSchemaControlKind(prop);
    switch (kind) {
      case "boolean":
        result[key] = false;
        break;
      case "enum":
        result[key] = (prop.enum?.[0] ?? "") as JsonValue;
        break;
      case "number":
        result[key] = 0;
        break;
      case "string":
        result[key] = isNullableSchema(prop) ? null : "";
        break;
      case "string_array":
      case "object_array":
        result[key] = [];
        break;
      case "object":
        result[key] = buildDefaultObjectFromSchema(prop);
        break;
      case "record":
        result[key] = {};
        break;
      default:
        result[key] = null;
        break;
    }
  }
  return result;
}

function isExtensionResource(value: unknown): value is ExtensionResource {
  if (!isObject(value)) return false;
  return (
    isString(value.id) &&
    (value.version === null || isString(value.version)) &&
    (value.status === "active" || value.status === "disabled" || value.status === "missing") &&
    typeof value.enabled === "boolean" &&
    isObject(value.config_schema) &&
    isObject(value.defaults) &&
    isObject(value.config) &&
    (value.reload_policy === "immediate" || value.reload_policy === "restart_required")
  );
}

export function isExtensionListResponse(value: unknown): value is ExtensionListResponse {
  return (
    isObject(value) &&
    Array.isArray(value.extensions) &&
    value.extensions.every((item) => isExtensionResource(item))
  );
}

export function isUpdateExtensionResult(value: unknown): value is UpdateExtensionResult {
  if (!isObject(value)) return false;
  return (
    (value.extension === null || isExtensionResource(value.extension)) &&
    typeof value.removed === "boolean" &&
    typeof value.restart_required === "boolean"
  );
}

export async function fetchExtensionsList(
  serviceUrl: string,
  token: string,
  signal: AbortSignal,
): Promise<ExtensionResource[]> {
  const response = await readResource(
    serviceUrl,
    "extensions",
    {},
    token,
    isExtensionListResponse,
    signal,
  );
  return response.extensions;
}

export async function updateExtensionConfig(
  serviceUrl: string,
  token: string,
  extensionId: string,
  payload: { enabled?: boolean; config?: JsonObject },
  signal: AbortSignal,
): Promise<UpdateExtensionResult> {
  const descriptor = makeWriteDescriptor(
    "update_extension",
    { extension: extensionId },
    JSON.stringify(payload),
  );
  const response = await sendWriteRequest(serviceUrl, descriptor, token, signal);
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new Error(`Invalid response (HTTP ${response.status})`);
  }
  if (!response.ok) {
    const errObj = isObject(body) && isObject(body.error) ? body.error : null;
    const message = errObj && isString(errObj.message) ? errObj.message : `HTTP ${response.status}`;
    throw new Error(message);
  }
  if (!isUpdateExtensionResult(body)) {
    throw new Error("Invalid extension update response from Service.");
  }
  return body;
}

export async function invokeExtensionActionRequest(
  serviceUrl: string,
  token: string,
  extensionId: string,
  action: string,
  args: JsonObject,
  signal: AbortSignal,
): Promise<InvokeExtensionActionResult> {
  const descriptor = makeWriteDescriptor(
    "invoke_extension_action",
    { extension: extensionId, action },
    JSON.stringify({ arguments: args }),
  );
  const response = await sendWriteRequest(serviceUrl, descriptor, token, signal);
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new Error(`Invalid response (HTTP ${response.status})`);
  }
  if (!response.ok) {
    const errObj = isObject(body) && isObject(body.error) ? body.error : null;
    const message = errObj && isString(errObj.message) ? errObj.message : `HTTP ${response.status}`;
    throw new Error(message);
  }
  if (
    !isObject(body) ||
    !isString(body.extension_id) ||
    !isString(body.action) ||
    !("result" in body)
  ) {
    throw new Error("Invalid extension action response from Service.");
  }
  return body as unknown as InvokeExtensionActionResult;
}
