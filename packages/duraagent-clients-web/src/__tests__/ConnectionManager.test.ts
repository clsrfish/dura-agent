import { afterEach, describe, expect, vi } from "vitest";
import { ConnectionManager, SAVED_RUNTIMES_STORAGE_KEY } from "../state/ConnectionManager";
import { WebClientStore } from "../state/WebClientStore";
import { spec } from "./spec";

function createMemoryStorage(): Storage {
  const data = new Map<string, string>();
  return {
    get length() {
      return data.size;
    },
    clear() {
      data.clear();
    },
    getItem(key: string) {
      return data.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(data.keys())[index] ?? null;
    },
    removeItem(key: string) {
      data.delete(key);
    },
    setItem(key: string, value: string) {
      data.set(key, value);
    },
  };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Connection manager runtime persistence", () => {
  spec(
    {
      given: "no runtimes are saved in local storage",
      when: "a ConnectionManager is initialized",
      then: "it starts with no connections and does not initiate any client connection",
    },
    () => {
      const connectSpy = vi.spyOn(WebClientStore.prototype, "connect").mockImplementation(() => {});
      const storage = createMemoryStorage();

      const manager = new ConnectionManager({ storage });
      expect(manager.getSnapshot().connections).toHaveLength(0);
      expect(connectSpy).not.toHaveBeenCalled();
    },
  );

  spec(
    {
      given: "two connected runtimes with one renamed and selected as active",
      when: "disconnectAll runs on pagehide, the manager reloads, and runtimes are disconnected individually",
      then: [
        "saved runtimes are preserved across pagehide and auto-restored on reload",
        "explicitly disconnecting each runtime removes it from storage until storage is cleared",
      ],
    },
    () => {
      const connectSpy = vi.spyOn(WebClientStore.prototype, "connect").mockImplementation(() => {});
      vi.spyOn(WebClientStore.prototype, "disconnect").mockImplementation(() => {});
      const storage = createMemoryStorage();

      const first = new ConnectionManager({ storage });
      expect(first.connect("", "http://127.0.0.1:8765", "Local")).toBeNull();
      expect(first.connect("", "http://127.0.0.1:9000", "Staging")).toBeNull();

      const firstId = first.getSnapshot().connections[0]?.id;
      expect(firstId).toBeTruthy();
      first.switchConnection(firstId!);
      first.renameConnection(firstId!, "Primary Local");

      // Simulate browser pagehide: sockets close, but saved runtimes remain in storage.
      first.disconnectAll();
      expect(storage.getItem(SAVED_RUNTIMES_STORAGE_KEY)).toBeTruthy();

      connectSpy.mockClear();
      const reloaded = new ConnectionManager({ storage });
      const snap = reloaded.getSnapshot();
      expect(snap.connections.map((c) => ({ url: c.serviceUrl, label: c.label }))).toEqual([
        { url: "http://127.0.0.1:8765", label: "Primary Local" },
        { url: "http://127.0.0.1:9000", label: "Staging" },
      ]);
      expect(snap.connections.find((c) => c.active)?.serviceUrl).toBe("http://127.0.0.1:8765");
      expect(connectSpy).toHaveBeenCalledTimes(2);

      // Explicit disconnect removes the runtime from saved storage.
      const activeId = snap.activeConnectionId!;
      reloaded.disconnectConnection(activeId);
      const afterDisconnect = JSON.parse(storage.getItem(SAVED_RUNTIMES_STORAGE_KEY)!);
      expect(afterDisconnect.runtimes).toEqual([{ serviceUrl: "http://127.0.0.1:9000", label: "Staging" }]);

      // Disconnecting the last runtime clears saved storage so the Connect screen opens by default.
      reloaded.disconnectConnection(reloaded.getSnapshot().activeConnectionId!);
      expect(storage.getItem(SAVED_RUNTIMES_STORAGE_KEY)).toBeNull();
    },
  );
});
