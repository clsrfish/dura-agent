import { type FormEvent, useState } from "react";
import type { StatusState } from "../api/types";

interface ConnectScreenProps {
  initialServiceUrl: string;
  statusState: StatusState;
  statusMessage: string;
  onConnect: (token: string, serviceUrl: string, label?: string) => void;
}

export function ConnectScreen({
  initialServiceUrl,
  statusState,
  statusMessage,
  onConnect,
}: ConnectScreenProps) {
  const [serviceUrlDraft, setServiceUrlDraft] = useState(initialServiceUrl);
  const [connectionLabelDraft, setConnectionLabelDraft] = useState("");
  const [tokenDraft, setTokenDraft] = useState("");

  const isError =
    statusState === "unauthorized" ||
    statusState === "unavailable" ||
    statusState === "invalid-response" ||
    statusState === "error";

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const submitted = tokenDraft;
    setTokenDraft("");
    onConnect(submitted, serviceUrlDraft, connectionLabelDraft);
  };

  return (
    <section
      id="content"
      aria-label="Connect to DuraAgent"
      className="flex min-w-0 flex-1 items-center justify-center overflow-y-auto bg-[#fafaf9] p-6"
    >
      <div className="w-full max-w-sm rounded-2xl border border-neutral-200/80 bg-white p-6 shadow-xs">
        <div className="mb-5 space-y-1">
          <h2 className="text-base font-semibold tracking-tight text-neutral-900">
            Connect to DuraAgent
          </h2>
          <p className="text-xs leading-relaxed text-neutral-500">
            Enter your DuraAgent Service URL to browse and continue Sessions. Leave token blank for
            local unauthenticated services.
          </p>
        </div>

        <form id="connect-form" onSubmit={handleSubmit} className="space-y-3.5">
          <div className="space-y-1">
            <label htmlFor="service-url" className="block text-xs font-medium text-neutral-700">
              Service URL
            </label>
            <input
              id="service-url"
              type="url"
              autoComplete="off"
              required
              spellCheck={false}
              value={serviceUrlDraft}
              onChange={(e) => setServiceUrlDraft(e.target.value)}
              placeholder="http://127.0.0.1:8765"
              className="h-9 w-full rounded-lg border border-neutral-200 bg-neutral-50 px-3 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none"
            />
          </div>

          <div className="space-y-1">
            <label
              htmlFor="connection-label"
              className="block text-xs font-medium text-neutral-700"
            >
              Runtime name <span className="font-normal text-neutral-400">(optional)</span>
            </label>
            <input
              id="connection-label"
              type="text"
              autoComplete="off"
              value={connectionLabelDraft}
              onChange={(e) => setConnectionLabelDraft(e.target.value)}
              placeholder="e.g. Local, Staging"
              className="h-9 w-full rounded-lg border border-neutral-200 bg-neutral-50 px-3 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="token" className="block text-xs font-medium text-neutral-700">
              Service token
            </label>
            <input
              id="token"
              type="password"
              autoComplete="off"
              spellCheck={false}
              value={tokenDraft}
              onChange={(e) => setTokenDraft(e.target.value)}
              placeholder="Optional for local service"
              className="h-9 w-full rounded-lg border border-neutral-200 bg-neutral-50 px-3 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none"
            />
          </div>

          {isError && statusMessage && (
            <p className="rounded-lg border border-red-200 bg-red-50/70 px-3 py-2 text-xs leading-relaxed text-red-800 break-words">
              {statusMessage}
            </p>
          )}

          <button
            id="connect"
            type="submit"
            className="h-9 w-full rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800"
          >
            Connect
          </button>
        </form>

        <p className="mt-4 text-[11px] leading-relaxed text-neutral-400">
          Token stays in page memory only. Reloading clears token, drafts and retry details.
        </p>
      </div>
    </section>
  );
}
