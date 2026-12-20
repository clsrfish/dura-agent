import { afterEach, describe, expect, vi } from "vitest";
import { makeWriteDescriptor, sendWriteRequest } from "../api/client";
import { spec } from "./spec";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Write request HTTP transport", () => {
  spec(
    {
      given: "a pending input update or session binding update write descriptor",
      when: "sendWriteRequest dispatches the write to the service",
      then: "it sends a PATCH request with the serialized payload to the corresponding endpoint",
    },
    async () => {
      const fetchMock = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }));
      vi.stubGlobal("fetch", fetchMock);

      await sendWriteRequest(
        "http://127.0.0.1:8765",
        makeWriteDescriptor(
          "update_pending_input",
          { session: "s1", event: "ev-1" },
          JSON.stringify({ content: "revised" }),
        ),
        "tok",
        new AbortController().signal,
      );
      expect(fetchMock).toHaveBeenLastCalledWith(
        "http://127.0.0.1:8765/v1/sessions/s1/inbox/ev-1",
        expect.objectContaining({
          method: "PATCH",
          body: JSON.stringify({ content: "revised" }),
        }),
      );

      await sendWriteRequest(
        "http://127.0.0.1:8765",
        makeWriteDescriptor(
          "update_binding",
          { session: "s1" },
          JSON.stringify({ extension_config: {} }),
        ),
        "tok",
        new AbortController().signal,
      );
      expect(fetchMock).toHaveBeenLastCalledWith(
        "http://127.0.0.1:8765/v1/sessions/s1/binding",
        expect.objectContaining({ method: "PATCH" }),
      );
    },
  );

  spec(
    {
      given: "a delete_pending_input write descriptor",
      when: "sendWriteRequest dispatches the write to the service",
      then: "it sends a DELETE request without a body or Content-Type header",
    },
    async () => {
      const fetchMock = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }));
      vi.stubGlobal("fetch", fetchMock);

      await sendWriteRequest(
        "http://127.0.0.1:8765",
        makeWriteDescriptor("delete_pending_input", { session: "s1", event: "ev-1" }, ""),
        "tok",
        new AbortController().signal,
      );

      const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
      expect(url).toBe("http://127.0.0.1:8765/v1/sessions/s1/inbox/ev-1");
      expect(init.method).toBe("DELETE");
      expect(init.body).toBeUndefined();
      expect((init.headers as Record<string, string>)["Content-Type"]).toBeUndefined();
    },
  );
});
