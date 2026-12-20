import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, vi } from "vitest";
import type { ExtensionResource } from "../api/types";
import { SettingsModal } from "../components/SettingsModal";
import { spec } from "./spec";

afterEach(cleanup);

function makeSampleExtensions(): ExtensionResource[] {
  return [
    {
      id: "github-copilot",
      version: "1",
      status: "active",
      enabled: true,
      config_schema: {
        type: "object",
        properties: {
          default_model: { type: "string", title: "Default Model" },
        },
      },
      defaults: { default_model: "gpt-4.1" },
      config: { default_model: "gpt-4.1" },
      reload_policy: "restart_required",
      pending_restart: false,
      capabilities: {
        providers: ["github-copilot"],
        actions: [
          {
            name: "auth-status",
            description: "Check auth status",
            input_schema: { type: "object", properties: {} },
          },
        ],
      },
    },
    {
      id: "builtin",
      version: "1",
      status: "active",
      enabled: true,
      config_schema: {
        type: "object",
        properties: {
          default_action: { type: "string", title: "Default Action", enum: ["allow", "ask", "deny"] },
        },
      },
      defaults: { default_action: "ask" },
      config: { default_action: "ask" },
      reload_policy: "restart_required",
      pending_restart: true,
      capabilities: {
        tools: ["ask_user"],
        interceptors: ["tool-approval"],
      },
    },
    {
      id: "ghost",
      version: null,
      status: "missing",
      enabled: true,
      warning: "Extension 'ghost' is not installed.",
      config_schema: { type: "object", properties: {} },
      defaults: {},
      config: {},
      reload_policy: "restart_required",
      pending_restart: false,
    },
  ];
}

describe("Settings modal extension management", () => {
  spec(
    {
      given: "an open SettingsModal connected to a runtime with provider, tool, and missing extensions",
      when: "the user navigates Providers, Tools & Approval, and Extensions, invokes an action, and removes the missing entry",
      then: [
        "it aggregates provider and tool settings across extensions",
        "it displays the invoked action result and removes the missing extension from the list",
      ],
    },
    async () => {
      const items = makeSampleExtensions();
      const onListExtensions = vi.fn().mockResolvedValue(items);
      const onUpdateExtension = vi.fn().mockResolvedValue({
        extension: null,
        removed: true,
        restart_required: false,
      });
      const onInvokeExtensionAction = vi.fn().mockResolvedValue({
        extension_id: "github-copilot",
        action: "auth-status",
        result: { authenticated: true },
      });

      render(
        <SettingsModal
          open={true}
          connected={true}
          serviceUrl="http://127.0.0.1:8765"
          statusLabel="Connected"
          onClose={vi.fn()}
          onRefreshConnection={vi.fn()}
          onDisconnectConnection={vi.fn()}
          onListExtensions={onListExtensions}
          onUpdateExtension={onUpdateExtension}
          onInvokeExtensionAction={onInvokeExtensionAction}
        />,
      );

      // Default section is Providers: shows github-copilot
      await waitFor(() => {
        expect(screen.getByText("Model Providers")).toBeTruthy();
        expect(screen.getByLabelText("Default Model")).toBeTruthy();
      });

      // Tools & Approval aggregates tools and approval policy
      fireEvent.click(screen.getByRole("button", { name: /Tools & Approval/i }));
      expect(screen.getByText("ask_user")).toBeTruthy();
      expect(screen.getByLabelText("Default Action")).toBeTruthy();

      // Extensions view: invoke action on github-copilot
      fireEvent.click(screen.getByRole("button", { name: /^Extensions/i }));
      await waitFor(() => {
        expect(screen.getByText("auth-status")).toBeTruthy();
      });
      fireEvent.click(screen.getByRole("button", { name: /Run/i }));
      await waitFor(() => {
        expect(onInvokeExtensionAction).toHaveBeenCalledWith(
          "github-copilot",
          "auth-status",
          {},
          expect.any(AbortSignal),
        );
        expect(screen.getByText(/"authenticated": true/)).toBeTruthy();
      });

      // Remove missing extension
      fireEvent.click(screen.getByRole("button", { name: /ghost/i }));
      fireEvent.click(screen.getByRole("button", { name: /Remove entry/i }));
      await waitFor(() => {
        expect(onUpdateExtension).toHaveBeenCalledWith(
          "ghost",
          { enabled: false },
          expect.any(AbortSignal),
        );
      });
      await waitFor(() => {
        expect(screen.queryByRole("button", { name: /ghost/i })).toBeNull();
      });
    },
  );
});
