# DuraAgent Service

`duraagent-services` hosts Harness Runtimes, SQLite storage and extensions behind
a local REST/WebSocket API. Clients do not own execution or Runtime lifetimes.

## Start the Service

After [workspace setup](../../README.md#set-up-locally), authenticate the
[Copilot provider](../duraagent-harness-extensions-github-copilot/README.md):

```bash
dura-agent-github-copilot login
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
dura-agent-service \
  --runtime "main=$HOME/.local/share/dura-agent/main" \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  serve
```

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

## Configuration

Pass `--config /absolute/path/config.json` before `serve` to supply global Session
and extension defaults. No configuration file is auto-discovered.

```json
{
  "session": {"max_operations_per_run": 16},
  "extensions": {"builtin": {"require_approval": []}}
}
```

Only trusted host code selects extensions through `--extension MODULE:REGISTER`.
See the extension READMEs for registration and configuration:
[builtin](../duraagent-harness-extensions-builtin/README.md),
[workspace](../duraagent-harness-extensions-workspace/README.md),
[providers](../duraagent-harness-extensions-providers/README.md),
[MCP](../duraagent-harness-extensions-mcp/README.md), and
[GitHub Copilot](../duraagent-harness-extensions-github-copilot/README.md).
Keep credentials out of configuration: accepted settings are saved with Sessions.
Run `dura-agent-service --help` for all host options.

SQLite stores apply automatic forward schema migrations on startup. Stop with
Ctrl-C. Restart with the same absolute store path and compatible
extension/provider bindings; do not run competing hosts against one store.

## Further reading

- [Host composition and embedding](src/duraagent/services/bootstrap.py)
- [Shared-process example](../../examples/README.md#shared-process-console)
- [Application use cases](src/duraagent/services/application/)
- [Endpoints](src/duraagent/services/interfaces/) and [storage](src/duraagent/services/infrastructure/storage/)
- [Service transport contract](../../docs/ubiquitous-language.md#service-transport)
