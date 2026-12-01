# DuraAgent Web client

`duraagent-clients-web` provides a local browser UI for Sessions, messages,
inquiries and live history. The wheel includes its assets; no Node build is needed.

## Start and browse

After [workspace setup](../../README.md#set-up-locally) and
[Service startup](../duraagent-services/README.md#start-the-service):

```bash
dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
```

Open **http://127.0.0.1:8766**, enter the Service token and connect. Select a Runtime
and an existing Session, or create one using an advertised model. Send messages,
answer inquiry forms and inspect history; use **Resume** after a turn limit.

Reloading the page clears its token and drafts, not the Service's durable history.
Inspect history before resending an uncertain write. Keep both hosts local.

## Local host and tests

Run from the repository root:

```bash
uv run --no-sync playwright install chromium
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest \
  tests/system/duraagent-clients-web
```

Linux CI uses `playwright install --with-deps chromium`. To use installed Chrome,
set `DURA_WEB_TEST_BROWSER_CHANNEL=chrome`. Set
`DURA_WEB_TEST_ARTIFACTS=/absolute/output/path` to retain browser screenshots.
These tests use deterministic providers, not live model requests.

## Frontend development

The browser SPA source lives under [`frontend/`](frontend/) (Vite + React +
TypeScript + Tailwind CSS) and compiles static assets into
`src/duraagent/clients/web/static/`. End users and Python wheel builds require
no Node.js toolchain.

```bash
cd packages/duraagent-clients-web/frontend
npm install
npm run typecheck
npm run build
```

## Further reading

- [Frontend SPA source](frontend/)
- [Browser and local host source](src/duraagent/clients/web/)
- [Web behavior specification](../../docs/ubiquitous-language.md#local-web-client)
- [Installed-product acceptance](../../tests/acceptance/system/test_recovery.py)
- [Test projects and commands](../../tests/README.md)
