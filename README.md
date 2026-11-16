# DuraAgent

DuraAgent is a local, single-user agent platform with durable Session history,
recoverable execution, a CLI and a browser client. The Service owns execution and
SQLite storage; clients connect to it over REST and WebSocket. The independent
Harness library owns agent execution, while extensions supply model providers,
tools and approval rules. Closing a client does not stop work in the Service.

Run the Service and Web host locally; remote/multi-user deployment and a process
supervisor are not provided. Storage uses a development format without automatic
migration. External tools/providers must honor stable execution identities for
idempotency; DuraAgent cannot guarantee that an external system does so.

## Set up locally

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). Choose **one** path below.
Commands use a POSIX shell; run them from this checkout initially.

**Source development**

```bash
uv sync --locked
source .venv/bin/activate
```

**Build and install wheels into separate, clean environments**

No DuraAgent package is assumed to be available on PyPI. The following installs
all DuraAgent dependencies from this build; third-party dependencies come from
your configured package index. The client environment contains no Harness or
Service implementation.

```bash
WHEELS="$(mktemp -d)"
ENVS="$(mktemp -d)"
uv build --all-packages --wheel --out-dir "$WHEELS"
uv venv --python 3.12 "$ENVS/service"
uv venv --python 3.12 "$ENVS/client"
uv pip install --python "$ENVS/service/bin/python" \
  "$WHEELS"/duraagent_harness-*.whl \
  "$WHEELS"/duraagent_services_protocol-*.whl \
  "$WHEELS"/duraagent_services-*.whl \
  "$WHEELS"/duraagent_harness_extensions_builtin-*.whl \
  "$WHEELS"/duraagent_harness_extensions_github_copilot-*.whl
uv pip install --python "$ENVS/client/bin/python" \
  "$WHEELS"/duraagent_services_protocol-*.whl \
  "$WHEELS"/duraagent_clients_cli-*.whl \
  "$WHEELS"/duraagent_clients_web-*.whl
export PATH="$ENVS/service/bin:$ENVS/client/bin:$PATH"
cd "$ENVS"
```

These temporary environments are for trying the build. For a retained installation,
choose new absolute directories instead and keep their executable paths for later
shells. The wheels include the Web assets; no Node build or repository examples
are required.

## Run the Service and clients

Authenticate the **GitHub Copilot extension** on the host (this does not verify model access):

```bash
dura-agent-github-copilot login
```

This saves model-provider credentials through LiteLLM, independently of any login
in your editor or Copilot app. Real model execution can consume your subscription.
The **API token** below is a different secret: it authorizes CLI/browser access to
all Runtimes in this Service, not GitHub or the model provider.

```bash
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DURA_STORE="$HOME/.local/share/dura-agent/main"
dura-agent-service --runtime "main=$DURA_STORE" \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register serve
```

Keep the API token private, at least 32 characters long, and available to the
client shell through your secret manager or another private mechanism. Do not put
it in a URL, source file, screenshot or shell command argument. In a second
terminal, use the same installed executables and token, then run:

```bash
dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
```

Open **http://127.0.0.1:8766**, enter the API token, connect and select `main`.
Choose an advertised model, create a Session with an ID and optional system prompt, and
send a message. The browser displays live facts and any builtin inquiry forms.
An accepted message is not a completed execution.

For the CLI, in another shell with the same API token:

```bash
dura-agent models
# Copy an actual returned name; the following is not a model selector:
MODEL='REPLACE_WITH_AN_ADVERTISED_NAME'
dura-agent create demo --model "$MODEL" --system-prompt 'Answer briefly.'
dura-agent send demo 'Hello' --input-id first-message
dura-agent sessions
dura-agent status demo
dura-agent history demo
```

The builtin extension supplies inquiry and configurable tool approval. Start the
Service with `--config /absolute/path/config.json` to load global Session and
extension defaults. No configuration file is searched when that option is omitted.
CLI creation accepts `--extension-config '{"builtin":{"require_approval":["delete"]}}'`;
the Web creation form accepts the same mapping under `extension_config` in
**Configuration overrides (JSON)**. The guarded tool must come from another trusted
host extension; builtin does not implement `delete`.

The same builtin wheel supplies a **separate, optional** OpenTelemetry observer.
Select it with
`--extension duraagent.harness.extensions.builtin.telemetry:register` and set
`{"extensions":{"builtin.telemetry":{"enabled":true,"exporter":"console"}}}`
in the global file to emit SDK traces/logs to stderr. Telemetry and content
capture are disabled by default. For OTLP/HTTP, use `exporter: "otlp_http"` and
host-only collector environment settings, never credentials in the JSON file.
See the [telemetry guide](packages/duraagent-harness-extensions-builtin/README.md#optional-opentelemetry)
for local collector setup and Session overrides.

The builtin wheel also supports **explicit local Agent Skills**. Select
`--extension duraagent.harness.extensions.builtin.skills:register` and configure
`{"extensions":{"builtin.skills":{"roots":["/absolute/path/skill-collection"]}}}`.
The collection contains skill directories with standard `SKILL.md` files.
Ordinary `load_skill` and `read_skill_resource` tools disclose instructions and
UTF-8 resources only when called. No directory is auto-discovered and no script
is automatically executed. Existing Sessions reject changed bound sources.
See the [Skills guide](packages/duraagent-harness-extensions-builtin/README.md#agent-skills)
for selection, approval, POSIX file constraints and limits.

The Service has no built-in model provider or SDK dependency. Select the Copilot
extension explicitly as above; it contributes the `github-copilot` instance by
default. Its typed `instances` configuration supports multiple stable IDs and
per-instance timeouts. See the [provider guide](packages/duraagent-harness-extensions-github-copilot/README.md)
for global and Session overrides, authentication and embedding.

Schema defaults are overridden by global values, then Session values. Omitted
creation fields inherit globals; explicit empty lists or nullable values are not
treated as omission. Accepted settings remain fixed across restart and later
default changes. Configuration is visible in Session history: never put API tokens,
provider credentials or exporter authorization in it. See
[scoped configuration](docs/cli.md#global-and-session-configuration) for the file
format, replacement rules and trusted registration. Repository `examples/` are
not installed modules.

## Stop, restart and recover

Stop each foreground host with **Ctrl-C** and let it shut down before restarting.
Restart the Service with the **same absolute store path, Runtime name, provider ID
and extension binding**. Relative store paths resolve from the launching directory
and can accidentally select a new database. Do not run competing hosts against a
store or change a saved Session's capability binding to bypass an error.

Eligible persisted work resumes on Service startup; pending inquiries still need
an answer. Completed results remain in history and are not executed again.
At a turn limit, use the browser's **Resume** or `dura-agent resume demo` explicitly.
Reconnecting observation is read-only and does not resume a turn.

After an outage, use **Reconnect observation** or **Refresh** to catch up.
Reloading the page clears its token, unsent drafts and retry identities.
Enter the token again and select the saved Session to retrieve durable history;
inspect it before resending an uncertain input. There is no persistent outbox.

See the [operations guide](docs/cli.md) for authentication, errors, receipts,
storage limits, recovery semantics and browser test commands, the
[test guide](tests/README.md) for independent pytest projects, and the
[specification](docs/specs/ubiquitous-language.md) for the contracts.
