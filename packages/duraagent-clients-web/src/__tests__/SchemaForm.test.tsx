import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, vi } from "vitest";
import type { JsonSchemaProperty } from "../api/types";
import { SchemaForm } from "../components/SchemaForm";
import { spec } from "./spec";

afterEach(cleanup);

describe("Schema-driven configuration form", () => {
  spec(
    {
      given: "a SchemaForm with enum, integer, and boolean JSON Schema properties",
      when: "the user updates each rendered control",
      then: "it emits the updated configuration object with typed values via onChange",
    },
    () => {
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
    },
  );

  spec(
    {
      given: "a SchemaForm with an array of structured objects containing a key-value record",
      when: "the form renders and the user clicks Add",
      then: [
        "it renders structured controls without falling back to a JSON textarea",
        "it appends a default-populated item via onChange",
      ],
    },
    () => {
      const schema: JsonSchemaProperty = {
        type: "object",
        properties: {
          rules: {
            type: "array",
            title: "Approval Rules",
            items: {
              type: "object",
              properties: {
                action: { type: "string", title: "Action", enum: ["allow", "ask", "deny"] },
                tool: { type: "string", title: "Tool" },
                match: {
                  type: "object",
                  title: "Match",
                  additionalProperties: { type: "string" },
                },
              },
            },
          },
        },
      };
      const onChange = vi.fn();

      render(<SchemaForm schema={schema} value={{ rules: [] }} onChange={onChange} />);

      // No raw JSON textarea should exist for structured object arrays.
      expect(screen.queryByRole("textbox")).toBeNull();

      fireEvent.click(screen.getByRole("button", { name: /Add/i }));
      expect(onChange).toHaveBeenLastCalledWith({
        rules: [{ action: "allow", tool: "", match: {} }],
      });
    },
  );
});
