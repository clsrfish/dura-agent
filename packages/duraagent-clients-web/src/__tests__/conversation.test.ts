import { describe, expect } from "vitest";
import type { HistoryItem, SessionResource } from "../api/types";
import { buildConversationItems } from "../state/conversation";
import { spec } from "./spec";

function makeEvent(
  index: number,
  type: string,
  fields: Record<string, unknown>,
): HistoryItem {
  return {
    index,
    recorded_at: `2026-12-05T00:00:0${index}Z`,
    event: {
      version: 1,
      record: { type, fields: fields as never },
    },
  };
}

function makeSnapshot(overrides: Partial<SessionResource> = {}): SessionResource {
  return {
    session_id: "s1",
    version: 1,
    config: {
      system_prompt: "",
      model: { name: "mock/test/m1", reasoning_effort: null, context_window_tokens: null },
      max_operations_per_run: 25,
      tools: null,
      extension_config: {},
    },
    metadata: {},
    pending_inputs: [],
    calls: [],
    ...overrides,
  };
}

describe("Conversation timeline projection", () => {
  spec(
    {
      given: "session history with user input events and snapshot pending_inputs entries",
      when: "buildConversationItems projects the timeline",
      then: "it tags queued and pending user messages with their disposition while leaving completed inputs untagged",
    },
    () => {
      const history: HistoryItem[] = [
        makeEvent(0, "UserInputEvent", { event_id: "ev-done", content: "initial prompt" }),
        makeEvent(1, "UserInputEvent", { event_id: "ev-queued", content: "steering note" }),
        makeEvent(2, "UserInputEvent", { event_id: "ev-pending", content: "next turn note" }),
      ];
      const snapshot = makeSnapshot({
        pending_inputs: [
          { event_id: "ev-queued", type: "UserInputEvent", disposition: "queued" },
          { event_id: "ev-pending", type: "UserInputEvent", disposition: "pending" },
        ],
      });

      const items = buildConversationItems(history, snapshot);
      expect(items).toHaveLength(3);
      expect(items[0]).toMatchObject({ kind: "user", eventId: "ev-done", disposition: null });
      expect(items[1]).toMatchObject({ kind: "user", eventId: "ev-queued", disposition: "queued" });
      expect(items[2]).toMatchObject({ kind: "user", eventId: "ev-pending", disposition: "pending" });
    },
  );

  spec(
    {
      given: "session history containing SessionConfigUpdatedEvent and SessionBindingUpdatedEvent records",
      when: "buildConversationItems projects the timeline",
      then: "it emits config_updated and binding_updated items with extracted model settings and sorted extension IDs",
    },
    () => {
      const history: HistoryItem[] = [
        makeEvent(0, "SessionConfigUpdatedEvent", {
          event_id: "cfg-1",
          model: {
            type: "ModelSettings",
            fields: {
              name: "openai/gpt/gpt-5",
              reasoning_effort: "high",
              context_window_tokens: 128000,
            },
          },
          max_operations_per_run: 40,
        }),
        makeEvent(1, "SessionBindingUpdatedEvent", {
          event_id: "bind-1",
          extension_config: {
            object: {
              workspace: { root: "/tmp" },
              builtin: { require_approval: [] },
            },
          },
        }),
      ];

      const items = buildConversationItems(history, makeSnapshot());
      expect(items).toHaveLength(2);
      expect(items[0]).toMatchObject({
        kind: "config_updated",
        modelName: "openai/gpt/gpt-5",
        reasoningEffort: "high",
        contextWindowTokens: 128000,
        maxOperationsPerRun: 40,
      });
      expect(items[1]).toMatchObject({
        kind: "binding_updated",
        extensionIds: ["builtin", "workspace"],
      });
    },
  );
});
