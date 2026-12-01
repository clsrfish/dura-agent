import type { StatusState, WriteOperation, WriteRequestDescriptor } from "./types";
import { isObject, isString } from "./validators";

export class ReadError extends Error {
  readonly state: StatusState;

  constructor(state: StatusState, message: string) {
    super(message);
    this.name = "ReadError";
    this.state = state;
  }
}

export async function readResource<T>(
  operation: "runtimes" | "models" | "sessions" | "session" | "history",
  parameters: Record<string, string>,
  token: string,
  validate: (value: unknown) => value is T,
  signal: AbortSignal,
): Promise<T> {
  const query = new URLSearchParams(parameters).toString();
  let response: Response;
  try {
    response = await fetch(`/api/${operation}${query ? `?${query}` : ""}`, {
      headers: { Authorization: `Bearer ${token}` },
      signal,
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ReadError(
      "unavailable",
      "Web host unavailable. Check the local process and refresh.",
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
  descriptor: WriteRequestDescriptor,
  token: string,
  signal: AbortSignal,
): Promise<Response> {
  const method = descriptor.operation === "metadata" ? "PATCH" : "POST";
  return fetch(`/api/${descriptor.operation}?${new URLSearchParams(descriptor.parameters)}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: descriptor.body,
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

export function buildWebSocketUrl(path: string, parameters: Record<string, string>): URL {
  const url = new URL(path, window.location.href);
  url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  url.search = new URLSearchParams(parameters).toString();
  return url;
}
