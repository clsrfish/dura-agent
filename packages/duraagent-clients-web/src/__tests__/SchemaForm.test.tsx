import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { JsonSchemaProperty } from "../api/types";
import { SchemaForm } from "../components/SchemaForm";

afterEach(cleanup);

describe("SchemaForm", () => {
  it("renders typed controls from JSON Schema and emits updated config values", () => {
    const schema: JsonSchemaProperty = {
      type: "object",
      properties: {
        mode: { type: "string", title: "Policy Mode", enum: ["strict", "relaxed"] },
        max_retries: { type: "integer", title: "Max Retries", minimum: 0, maximum: 10 },
        audit: { type: "boolean", title: "Audit Logging" },
      },
    };
    const onChange = vi.fn();

    render(
      <SchemaForm
        schema={schema}
        value={{ mode: "strict", max_retries: 3, audit: false }}
        onChange={onChange}
      />,
    );

    fireEvent.change(screen.getByLabelText("Policy Mode"), { target: { value: "relaxed" } });
    expect(onChange).toHaveBeenLastCalledWith({ mode: "relaxed", max_retries: 3, audit: false });

    fireEvent.change(screen.getByLabelText("Max Retries"), { target: { value: "7" } });
    expect(onChange).toHaveBeenLastCalledWith({ mode: "strict", max_retries: 7, audit: false });

    fireEvent.click(screen.getByRole("checkbox"));
    expect(onChange).toHaveBeenLastCalledWith({ mode: "strict", max_retries: 3, audit: true });
  });
});
