import { describe, expect, it } from "vitest";
import {
  buildDefaultObjectFromSchema,
  isExtensionListResponse,
  isNullableSchema,
  isUpdateExtensionResult,
  resolveSchemaControlKind,
} from "../state/extensions";

describe("extension schema helpers and validators", () => {
  it("resolves control kinds from JSON Schema properties", () => {
    expect(resolveSchemaControlKind({ type: "boolean" })).toBe("boolean");
    expect(resolveSchemaControlKind({ type: "string", enum: ["strict", "relaxed"] })).toBe("enum");
    expect(resolveSchemaControlKind({ type: "integer" })).toBe("number");
    expect(resolveSchemaControlKind({ anyOf: [{ type: "number" }, { type: "integer" }] })).toBe(
      "number",
    );
    expect(resolveSchemaControlKind({ type: ["string", "null"] })).toBe("string");
    expect(resolveSchemaControlKind({ type: "array", items: { type: "string" } })).toBe(
      "string_array",
    );
    expect(
      resolveSchemaControlKind({
        type: "array",
        items: { type: "object", properties: { name: { type: "string" } } },
      }),
    ).toBe("object_array");
    expect(
      resolveSchemaControlKind({
        type: "object",
        properties: { host: { type: "string" } },
      }),
    ).toBe("object");
    expect(
      resolveSchemaControlKind({
        type: "object",
        additionalProperties: { type: "string" },
      }),
    ).toBe("record");
    expect(resolveSchemaControlKind({ type: "object" })).toBe("record");
    expect(resolveSchemaControlKind({})).toBe("json");
    expect(isNullableSchema({ type: ["integer", "null"] })).toBe(true);
    expect(isNullableSchema({ anyOf: [{ type: "string" }, { type: "null" }] })).toBe(true);
    expect(isNullableSchema({ type: "integer" })).toBe(false);
  });

  it("builds default objects from JSON Schema properties", () => {
    expect(
      buildDefaultObjectFromSchema({
        type: "object",
        properties: {
          action: { type: "string", enum: ["allow", "deny"], default: "deny" },
          tool: { type: "string" },
          enabled: { type: "boolean" },
          match: { type: "object", additionalProperties: { type: "string" } },
          reason: { type: ["string", "null"] },
        },
      }),
    ).toEqual({
      action: "deny",
      tool: "",
      enabled: false,
      match: {},
      reason: null,
    });
  });

  it("validates ExtensionListResponse and UpdateExtensionResult payloads", () => {
    const ext = {
      id: "policy",
      version: "1",
      status: "active",
      enabled: true,
      config_schema: { type: "object", properties: {} },
      defaults: {},
      config: { mode: "strict" },
      reload_policy: "restart_required",
      pending_restart: true,
    };
    expect(isExtensionListResponse({ extensions: [ext] })).toBe(true);
    expect(isExtensionListResponse({ extensions: [{ id: 123 }] })).toBe(false);
    expect(
      isUpdateExtensionResult({ extension: ext, removed: false, restart_required: true }),
    ).toBe(true);
    expect(
      isUpdateExtensionResult({ extension: null, removed: true, restart_required: false }),
    ).toBe(true);
  });
});
