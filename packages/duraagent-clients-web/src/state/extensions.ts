import { makeWriteDescriptor, readResource, sendWriteRequest } from "../api/client";
import type {
  ExtensionListResponse,
  ExtensionResource,
  JsonObject,
  JsonSchemaProperty,
  UpdateExtensionResult,
} from "../api/types";
import { isObject, isString } from "../api/validators";

export type SchemaControlKind =
  | "boolean"
  | "enum"
  | "number"
  | "string"
  | "string_array"
  | "json";

export function isNullableSchema(prop: JsonSchemaProperty): boolean {
  return Array.isArray(prop.type) && prop.type.includes("null");
}

export function primarySchemaType(prop: JsonSchemaProperty): string | undefined {
  if (typeof prop.type === "string") return prop.type;
  if (Array.isArray(prop.type)) {
    return prop.type.find((item) => item !== "null");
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
  if (primary === "array" && prop.items && primarySchemaType(prop.items) === "string") {
    return "string_array";
  }
  return "json";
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
