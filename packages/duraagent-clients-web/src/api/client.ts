import type { StatusState, WriteOperation, WriteRequestDescriptor } from "./types";
import { isObject, isString } from "./validators";

export type ReadOperation = "models" | "sessions" | "session" | "history" | "extensions";

export const DEFAULT_SERVICE_URL: string =
  (import.meta.env.VITE_SERVICE_URL as string | undefined)?.trim() || "http://127.0.0.1:8765";

export function normalizeServiceUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error("Service URL is required.");
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Invalid Service URL: expected an HTTP(S) origin such as http://127.0.0.1:8765.");
  }
  const schemeSeparator = trimmed.indexOf("://");
  const authority = schemeSeparator >= 0 ? trimmed.slice(schemeSeparator + 3) : "";
  if (
    (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
    !parsed.hostname ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    authority.includes("@") ||
    (parsed.pathname !== "/" && parsed.pathname !== "") ||
    parsed.search !== "" ||
    parsed.hash !== ""
  ) {
    throw new Error(
      "Invalid Service URL: must be an HTTP(S) origin without credentials, path, query, or fragment.",
    );
  }
  return parsed.origin;
}

export function encodePathComponent(value: string): string {
  return encodeURIComponent(value).replaceAll(".", "%2E");
}

function requireParam(parameters: Readonly<Record<string, string>>, key: string): string {
  const value = parameters[key];
  if (value === undefined) {
    throw new Error(`Missing required path parameter: ${key}`);
  }
  return encodePathComponent(value);
}

export function buildReadUrl(
  serviceUrl: string,
  operation: ReadOperation,
  parameters: Readonly<Record<string, string>>,
): string {
  const origin = normalizeServiceUrl(serviceUrl);
  switch (operation) {
    case "models":
      return `${origin}/v1/models`;
    case "sessions": {
      const params = new URLSearchParams();
      if (parameters.include_archived === "true") {
        params.set("include_archived", "true");
      }
      if (parameters.query && parameters.query.trim()) {
        params.set("query", parameters.query.trim());
      }
      const qs = params.toString();
      return qs ? `${origin}/v1/sessions?${qs}` : `${origin}/v1/sessions`;
    }
    case "session":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}`;
    case "history":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/history`;
    case "extensions":
      return `${origin}/v1/extensions`;
  }
}

export function buildWriteUrl(
  serviceUrl: string,
  operation: WriteOperation,
  parameters: Readonly<Record<string, string>>,
): string {
  const origin = normalizeServiceUrl(serviceUrl);
  switch (operation) {
    case "create":
      return `${origin}/v1/sessions`;
    case "send":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/messages`;
    case "resume":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/continuations`;
    case "cancel":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/cancel`;
    case "answer":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/calls/${requireParam(parameters, "call")}/receipts`;
    case "rename":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/title`;
    case "archive":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/archive`;
    case "unarchive":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/unarchive`;
    case "fork":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/fork`;
    case "update_config":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/config`;
    case "update_binding":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/binding`;
    case "update_extension":
      return `${origin}/v1/extensions/${requireParam(parameters, "extension")}`;
    case "invoke_extension_action":
      return `${origin}/v1/extensions/${requireParam(parameters, "extension")}/actions/${requireParam(parameters, "action")}`;
    case "update_pending_input":
    case "delete_pending_input":
      return `${origin}/v1/sessions/${requireParam(parameters, "session")}/inbox/${requireParam(parameters, "event")}`;
  }
}

export class ReadError extends Error {
  readonly state: StatusState;

  constructor(state: StatusState, message: string) {
    super(message);
    this.name = "ReadError";
    this.state = state;
  }
}

export async function readResource<T>(
  serviceUrl: string,
  operation: ReadOperation,
  parameters: Record<string, string>,
  token: string,
  validate: (value: unknown) => value is T,
  signal: AbortSignal,
): Promise<T> {
  let response: Response;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  try {
    response = await fetch(buildReadUrl(serviceUrl, operation, parameters), {
      headers,
      signal,
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ReadError(
      "unavailable",
      "Service unavailable. Check the Service URL and local process, then refresh.",
    );
  }
  let value: unknown;
  try {
    value = await response.json();
  } catch {
    throw new ReadError("invalid-response", "Invalid response: expected JSON.");
  }
  if (!response.ok) {
    const errObj = isObject(value) && isObject(value.error) ? value.error : null;
    const code = errObj && isString(errObj.code) ? errObj.code : null;
    const message = errObj && isString(errObj.message) ? errObj.message : `HTTP ${response.status}`;
    const state: StatusState =
      response.status === 401
        ? "unauthorized"
        : code === "invalid_response"
          ? "invalid-response"
          : response.status >= 500
            ? "unavailable"
            : "error";
    throw new ReadError(
      state,
      `${state === "unauthorized" ? "Unauthorized" : "Request failed"}: ${message}`,
    );
  }
  if (!validate(value)) {
    throw new ReadError(
      "invalid-response",
      "Invalid response: resource shape or history order does not match the Service contract.",
    );
  }
  return value;
}

export async function sendWriteRequest(
  serviceUrl: string,
  descriptor: WriteRequestDescriptor,
  token: string,
  signal: AbortSignal,
): Promise<Response> {
  const isDelete = descriptor.operation === "delete_pending_input";
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...(isDelete ? {} : { "Content-Type": "application/json" }),
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const method = isDelete
    ? "DELETE"
    : descriptor.operation === "rename" ||
        descriptor.operation === "update_config" ||
        descriptor.operation === "update_binding" ||
        descriptor.operation === "update_extension" ||
        descriptor.operation === "update_pending_input"
      ? "PATCH"
      : "POST";
  return fetch(buildWriteUrl(serviceUrl, descriptor.operation, descriptor.parameters), {
    method,
    headers,
    ...(isDelete ? {} : { body: descriptor.body }),
    signal,
    cache: "no-store",
    credentials: "omit",
    redirect: "error",
  });
}

export function formatRequestDescriptor({
  operation,
  parameters,
  body,
}: WriteRequestDescriptor): string {
  return `{\n  "operation": ${JSON.stringify(operation)},\n  "parameters": ${JSON.stringify(parameters)},\n  "payload": ${body}\n}`;
}

export function makeWriteDescriptor(
  operation: WriteOperation,
  parameters: Record<string, string>,
  body: string,
): WriteRequestDescriptor {
  return Object.freeze({
    operation,
    parameters: Object.freeze({ ...parameters }),
    body,
  });
}

export function buildWebSocketUrl(
  serviceUrl: string,
  kind: "runtime-events" | "events",
  parameters: Record<string, string>,
): string {
  const origin = normalizeServiceUrl(serviceUrl);
  const wsOrigin = origin.startsWith("https://")
    ? `wss://${origin.slice("https://".length)}`
    : `ws://${origin.slice("http://".length)}`;
  if (kind === "runtime-events") {
    return `${wsOrigin}/v1/events`;
  }
  return `${wsOrigin}/v1/sessions/${requireParam(parameters, "session")}/events`;
}
