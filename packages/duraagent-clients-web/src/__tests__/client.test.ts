import { afterEach, describe, expect, it, vi } from "vitest";
import { makeWriteDescriptor, sendWriteRequest } from "../api/client";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("sendWriteRequest", () => {
  it("uses PATCH for pending input updates and session binding updates", async () => {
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
  });

  it("uses DELETE without Content-Type or body for delete_pending_input", async () => {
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
  });
});
