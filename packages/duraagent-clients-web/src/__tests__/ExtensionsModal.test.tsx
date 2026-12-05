import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ExtensionResource } from "../api/types";
import { ExtensionsModal } from "../components/ExtensionsModal";

afterEach(cleanup);

describe("ExtensionsModal", () => {
  it("shows pending-restart banner and removes missing extensions when disabled", async () => {
    const items: ExtensionResource[] = [
      {
        id: "policy",
        version: "1",
        status: "active",
        enabled: true,
        config_schema: { type: "object", properties: {} },
        defaults: {},
        config: {},
        reload_policy: "restart_required",
        pending_restart: true,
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
    const onListExtensions = vi.fn().mockResolvedValue(items);
    const onUpdateExtension = vi.fn().mockResolvedValue({
      extension: null,
      removed: true,
      restart_required: false,
    });

    render(
      <ExtensionsModal
        open={true}
        connected={true}
        onClose={vi.fn()}
        onListExtensions={onListExtensions}
        onUpdateExtension={onUpdateExtension}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/Restart the Runtime to apply pending changes/i)).toBeTruthy();
    });
    expect(screen.getByText("Pending restart")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /ghost/i }));
    fireEvent.click(screen.getByRole("button", { name: /Disable & remove/i }));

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
  });
});
