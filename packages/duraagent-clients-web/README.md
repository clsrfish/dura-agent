# DuraAgent Web client

`duraagent-clients-web` is a standalone Vite + React + TypeScript browser UI for
DuraAgent Sessions, messages, inquiries, approvals, and live agent trees. It
connects directly to `duraagent-services` over HTTP and WebSocket.

## Local development

Start the [Service](../duraagent-services/README.md#start-the-service) with
`--allow-origin` matching the Vite dev server origin:

```bash
dura-agent-service \
  --data-dir "$HOME/.local/share/dura-agent" \
  --allow-origin http://127.0.0.1:5173 \
  --allow-origin http://localhost:5173 \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  serve
```

Then install dependencies and launch Vite in `packages/duraagent-clients-web`:

```bash
cd packages/duraagent-clients-web
pnpm install --frozen-lockfile
pnpm run dev
```

Open **http://localhost:5173** (or **http://127.0.0.1:5173**), confirm the
**Service URL** (defaults to `http://127.0.0.1:8765`, overridable via
`VITE_SERVICE_URL`), enter the Service token if configured, and connect.

## Production build

```bash
cd packages/duraagent-clients-web
pnpm install --frozen-lockfile
pnpm run typecheck
pnpm test
pnpm run build
```

Static assets are emitted to `dist/` and can be served by any static HTTP server
(or `pnpm run preview`) whose origin is passed to `dura-agent-service --allow-origin`.

## Key capabilities

- **Multi-Runtime Connections**: connect simultaneously to multiple independent
  `dura-agent-service` instances from the top-bar **Connection** popover,
  switch active Runtimes from either the popover or the sidebar switcher,
  disconnect individual Runtimes without affecting others, and jump directly to
  any waiting Session via the cross-Runtime **Needs Attention** queue.
- **Conversation View**: safe Markdown rendering with syntax highlighting, live
  streaming deltas, collapsible Tool Call rows, inline inquiry and approval
  cards, a slide-over Protocol Inspector, and an IME-safe composer (`Enter` to
  send, `Shift+Enter` for newline, **Resume** after a turn limit).
- **Agent View**: session-scoped live parent/child tree toggled from the active
  Session header and updated directly over `WS /v1/events`, showing execution
  states (`running`, `waiting`, `idle`) and direct drill-down into any Session
  in that tree.
- **Foreground Sessions & Headless Background Subagents**: each Session's mode
  (`foreground` or `background`) is fixed at creation time. Foreground Sessions
  provide the interactive chat UI, while background subagents run as headless
  workers nested under their owning foreground Session in the sidebar and open
  in a read-only inspection view with a direct jump back to their owning
  foreground Session.
- **Foreground Inquiry Bubble-Up & Needs Attention**: pending inquiries and tool
  approvals from descendant background subagents bubble up directly into their
  owning foreground Session's Conversation View with subagent attribution.
  Selecting a waiting background subagent in the top-bar **Needs Attention**
  queue jumps straight to its owning foreground Session (or directly to the
  Session when it has no foreground ancestor).
- **Security model**: direct Service requests with explicit `--allow-origin`
  CORS, `credentials: 'omit'` and `redirect: 'error'`, sanitized Markdown and
  inert tool/metadata rendering, and in-memory-only Bearer tokens (never written
  to `localStorage`, `sessionStorage`, or cookies; cleared on reload or
  disconnect).

## Browser system tests

Build `dist/` first, then run from the repository root:

```bash
uv run --no-sync playwright install chromium
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest \
  tests/system/duraagent-clients-web
```

Linux CI uses `playwright install --with-deps chromium`. Set
`DURA_WEB_TEST_BROWSER_CHANNEL=chrome` to use installed Chrome, or
`DURA_WEB_TEST_ARTIFACTS=/absolute/output/path` to save screenshots. Tests run
against deterministic providers without live model requests.

## Further reading

- [SPA source](src/)
- [Web behavior specification](../../docs/ubiquitous-language.md#local-web-client)
- [Installed-product acceptance](../../tests/acceptance/system/test_recovery.py)
- [Test projects and commands](../../tests/README.md)
