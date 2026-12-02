# DuraAgent Web client

`duraagent-clients-web` provides a local browser UI for DuraAgent Sessions,
messages, inquiries, approvals, and live agent trees. The wheel bundles its
compiled static assets; end users need no Node.js toolchain.

## Start and browse

After [workspace setup](../../README.md#set-up-locally) and
[Service startup](../duraagent-services/README.md#start-the-service):

```bash
dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
```

Open **http://127.0.0.1:8766**, enter the Service token, connect, and select a
Runtime.

## Key capabilities

- **Conversation View**: safe Markdown rendering with syntax highlighting, live
  streaming deltas, collapsible Tool Call rows, inline inquiry and approval
  cards, a slide-over Protocol Inspector, and an IME-safe composer (`Enter` to
  send, `Shift+Enter` for newline, **Resume** after a turn limit).
- **Agent View**: live parent/child Session tree updated over
  `WS /api/runtime-events`, showing execution states (`running`, `waiting`,
  `idle`) and direct drill-down into any Session.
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
- **Security model**: fixed-upstream loopback transport, strict CSP with zero
  inline styles, sanitized Markdown and inert tool/metadata rendering, and
  in-memory-only Bearer tokens (never written to `localStorage`,
  `sessionStorage`, or cookies; cleared on reload or disconnect).

## Frontend development

The browser SPA lives under [`frontend/`](frontend/) (Vite + React + TypeScript
+ Tailwind CSS) and builds static assets into
`src/duraagent/clients/web/static/`.

```bash
cd packages/duraagent-clients-web/frontend
npm install
npm run typecheck
npm run build
```

## Local host and tests

Run from the repository root:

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

- [Frontend SPA source](frontend/)
- [Browser and local host source](src/duraagent/clients/web/)
- [Web behavior specification](../../docs/ubiquitous-language.md#local-web-client)
- [Installed-product acceptance](../../tests/acceptance/system/test_recovery.py)
- [Test projects and commands](../../tests/README.md)
