# DuraAgent Service

`duraagent-services` hosts Harness Runtimes, SQLite storage and extensions behind
a local REST/WebSocket API. Clients do not own execution or Runtime lifetimes.

## Start the Service

After [workspace setup](../../README.md#set-up-locally), authenticate the
[Copilot provider](../duraagent-harness-extensions-github-copilot/README.md):

```bash
dura-agent-github-copilot login
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
dura-agent-service --data-dir "$HOME/.local/share/dura-agent" serve
```

Installed extensions declaring the `duraagent.extensions` Python entry-point group
are discovered automatically on startup. Enable external providers or customize
extension settings via `duraagent.toml` or the Settings UI (`/v1/extensions`).

The Service listens on `127.0.0.1:8765`. Connect with the
[CLI](../duraagent-clients-cli/README.md) or [Web client](../duraagent-clients-web/README.md).
Use the same API token in the client environment. Keep it private and at least
32 characters long; it is separate from provider credentials.

Cross-origin browser requests are rejected by default. Pass repeatable
`--allow-origin ORIGIN` flags before `serve` to allow decoupled browser clients
(each origin must be an explicit `http` or `https` scheme, host, and optional
port with no wildcard, path, query, fragment, or credentials):

```bash
dura-agent-service \
  --allow-origin http://127.0.0.1:5173 \
  --allow-origin http://localhost:5173 \
  serve
```

## Configuration (`duraagent.toml`)

Pass `--config /path/to/duraagent.toml` to boot a complete Runtime declaratively
without custom Python bootstrap code (`serve` is the default command):

```bash
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
dura-agent-service --config duraagent.toml
```

See [examples/deploy/duraagent.toml.example](../../examples/deploy/duraagent.toml.example)
for a complete annotated configuration covering `[service]`, `[service.auth]`,
`[storage]`, `[session]`, `[approval]`, `[workspace]`, `[providers.*]`,
`[[mcp.servers]]`, `[extensions.*]`, and multi-profile `[profiles.<name>]` layouts.

- Use `${VAR}` or `${VAR:-default}` for environment variable expansion (`$$` for literal `$`).
- Keep credentials out of TOML files: reference secrets by environment variable name
  (`token_env`, `api_key_env`, `header_env`, `env_vars`). Plaintext secret fields are rejected.

## Daemon Lifecycle & Health Checks

- `dura-agent-service init [--output duraagent.toml] [--provider openai|anthropic|openai-compatible|github-copilot] [--workspace DIR] [--web-dir DIST] [--force]`
  scaffolds a starter `duraagent.toml` that immediately passes `validate`.
- `dura-agent-service serve --config duraagent.toml [--web-dir DIST]` starts the HTTP/WebSocket
  API and, when `--web-dir` or `[service].web_dir` is set, serves the built Web SPA directly on
  the same origin (`/` and SPA fallback routes are public; `/v1/*` enforces Bearer auth).
- `dura-agent-service validate --config duraagent.toml` validates TOML syntax, env expansion,
  auth settings, and extension schemas (exits 0 silently on success; add `--json` for JSON).
- `dura-agent-service doctor --config duraagent.toml [--json]` checks config, extensions,
  storage path, workspace root, and referenced provider env vars.
- `dura-agent-service status [--config duraagent.toml | --url http://127.0.0.1:8765] [--json]`
  probes `GET /healthz` and `GET /readyz`.
- `GET /healthz` (200 OK) and `GET /readyz` (200 OK when ready, 503 during startup or drain)
  do not require Bearer authentication.
- `SIGINT` and `SIGTERM` mark the service as draining, close active WebSockets, drain
  in-flight HTTP requests up to `shutdown_timeout_seconds`, close the Runtime, and exit 0.

Deployment templates are provided under `examples/deploy/`:
- [systemd unit](../../examples/deploy/systemd/dura-agent.service)
- [macOS launchd plist](../../examples/deploy/launchd/io.duraagent.service.plist)
- [Docker](../../examples/deploy/docker/Dockerfile) and [Docker Compose](../../examples/deploy/docker/docker-compose.yml)

SQLite stores apply automatic forward schema migrations on startup. Restart with the
same absolute store path and compatible extension/provider bindings; do not run
competing hosts against one store. Run `dura-agent-service --help` for all options.

## Further reading

- [Host composition and embedding](src/duraagent/services/bootstrap.py)
- [Shared-process example](../../examples/README.md#shared-process-console)
- [Application use cases](src/duraagent/services/application/)
- [Endpoints](src/duraagent/services/interfaces/) and [storage](src/duraagent/services/infrastructure/storage/)
- [Architecture & ubiquitous language](../../docs/ubiquitous-language.md#architecture-vocabulary)
