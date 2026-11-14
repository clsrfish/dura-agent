# DuraAgent

DuraAgent is a local, single-user agent platform with durable Session history,
recoverable execution, a CLI and a browser client. The Service owns execution and
SQLite storage; clients connect to it over REST and WebSocket. The independent
Harness library owns agent execution, while extensions supply tools and approval
rules. Closing a client does not stop work in the Service.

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
  "$WHEELS"/duraagent_harness_extensions_builtin-*.whl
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

Authenticate the **Service** with GitHub Copilot (this does not verify model access):

```bash
dura-agent-service login
```

This saves model-provider credentials through LiteLLM, independently of any login
in your editor or Copilot app. Real model execution can consume your subscription.
The **API token** below is a different secret: it authorizes CLI/browser access to
all Runtimes in this Service, not GitHub or the model provider.

```bash
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DURA_STORE="$HOME/.local/share/dura-agent/main"
dura-agent-service --runtime "main=$DURA_STORE" \
  --provider-id github-copilot \
  --extension duraagent.harness.extensions.builtin:builtin serve
```

Keep the API token private, at least 32 characters long, and available to the
client shell through your secret manager or another private mechanism. Do not put
it in a URL, source file, screenshot or shell command argument. In a second
terminal, use the same installed executables and token, then run:

```bash
dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
```

Open **http://127.0.0.1:8766**, enter the API token, connect and select `main`.
Choose an advertised model, create a Session with an ID and system prompt, and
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

`builtin()` supplies inquiry only. Tool approval requires a trusted extension
factory or embedded host composing `builtin(require_approval=(...))`; the stock
command has no flag for those parameters. Repository `examples/` are not installed
modules. See [extension composition](packages/duraagent-harness-extensions-builtin/README.md).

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
storage limits, recovery semantics and browser acceptance commands, and the
[specification](docs/specs/ubiquitous-language.md) for the contracts.
