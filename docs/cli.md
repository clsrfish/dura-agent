# Service and command-line client

`dura-agent-service` hosts Harness instances behind REST and WebSocket.
`dura-agent` is the separate network client; installing it does not install the
Harness or host. Both use `duraagent-services-protocol`, which defines Service
input/output data and expected errors, independently of transports and clients.

This guide covers building, running and operating them. The
[specification](specs/ubiquitous-language.md) owns behavioral and wire contracts;
[package composition](specs/architecture/packages.component.puml) shows dependencies.

Service endpoint definitions live in `duraagent.services.interfaces` and delegate
to `duraagent.services.application` use cases. `duraagent.services.bootstrap` owns
dependency composition, the HTTP Application and Runtime startup/shutdown.
Embedded hosts use `duraagent.services.bootstrap.create_app` to mount initialized
Runtime instances.

## Workspace and independent packages

The root project is development-only and is not published. Each directory under
`packages/` has a hyphenated project/distribution name, its own `pyproject.toml`
and version, and a `src/duraagent/...` import tree:

| Workspace member | Python package |
| --- | --- |
| `duraagent-harness` | `duraagent.harness` |
| `duraagent-services-protocol` | `duraagent.services.protocol` |
| `duraagent-services` | `duraagent.services` application, interfaces and infrastructure |
| `duraagent-clients-cli` | `duraagent.clients.cli` |
| `duraagent-clients-web` | `duraagent.clients.web` (empty shell) |
| `duraagent-harness-extensions-builtin` | `duraagent.harness.extensions.builtin` |

`uv sync --locked` installs the development group and workspace members as editable
packages. Workspace source mappings resolve local development dependencies; the
published wheels declare ordinary version constraints, not local paths.

```bash
uv build --all-packages
uv build --package duraagent-harness
uv build --package duraagent-harness-extensions-builtin
```

Wheels and source distributions are written to `dist/`; building does not publish.
Install selected wheels into a separate environment using `pip install --find-links
dist PACKAGE_NAME`, or the equivalent `uv pip install` command. The CLI needs only
the protocol distribution and its transport dependencies. The Service includes
GitHub Copilot support and installs its HTTP and LiteLLM dependencies directly.

The Web distribution is an empty shell, without an entry point or protocol implementation.
For embedding, compose your tool extensions with `builtin(require_approval=("tool_name",))`
to require approval; `builtin()` alone provides inquiry.
If Session tool choices are explicit, include `inquire` as well as approved
tools. See the [builtin guide](../packages/duraagent-harness-extensions-builtin/README.md)
for its configuration and host interaction.
The addition tool used by repository examples and integration tests lives in
`examples/arithmetic.py`; it is not an independently distributed package.

Check independent installation, the isolated Harness contracts and extension removal:

```bash
uv run pytest tests/acceptance/test_distribution.py
```

## Start the Service

```bash
uv sync --locked
uv run dura-agent-service login
```

Login runs on the host synchronously, saves GitHub Copilot credentials through LiteLLM
and does not invoke a model. Query the available models after starting the Service.
Execution may consume your subscription allowance.
LiteLLM stores credentials in `~/.config/litellm/github_copilot` by default;
`GITHUB_COPILOT_TOKEN_DIR` can select another directory outside the repository.
Login in another Copilot application does not replace this login.

Set the same `DURA_AGENT_TOKEN` in the Service and Client environments. Generate a
random secret of at least 32 characters and keep it out of source control, URLs
and logs. For example, in a shell whose environment will be shared with clients:

```bash
export DURA_AGENT_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run dura-agent-service \
  --runtime main=.local/main \
  --runtime research=.local/research \
  --extension duraagent.harness.extensions.builtin:builtin \
  serve
```

The Service listens on `127.0.0.1:8765`; `--port` changes its port.
`--provider-id` sets the configured provider instance's stable ID (default
`github-copilot`). The hosted Runtimes share that instance. Use distinct IDs for
independent provider configurations, including separate hosts/accounts; keep an ID
unchanged across restarts. An ID is a namespace, not a credential or authentication
selector: the stock host uses the credentials selected by `GITHUB_COPILOT_TOKEN_DIR`.
Embedded hosts can construct `GitHubCopilotProvider(instance_id="work")` directly.
Without `--runtime`, it mounts `main` at `~/.local/share/dura-agent`.
Runtime names must be unique. Each path selects a real SQLite store; deliberately
using the same path also shares that store's Sessions and execution authority.
Host extensions are trusted `MODULE:FACTORY` functions returning Harness Extensions.
The host initializes and starts Runtime instances once, before accepting requests.
It automatically activates eligible persisted work on startup and after Event
admission, retaining idle instances temporarily before reclaiming them.

`python -m duraagent.services` provides the same host commands.
The Service is a local, single-authority baseline. The token grants access to all
mounted Runtimes. Multi-user authorization, remote TLS deployment and cross-origin
UI hosting are not provided. Browser requests must be same-origin; native clients
use Bearer authentication. Do not expose this listener as an unauthenticated proxy.

## Use the CLI from another process

With the same token configured in the Client environment:

```bash
uv run dura-agent models
uv run dura-agent create demo --model 'github-copilot/openai/<your-chat-model>' \
  --system-prompt 'Answer briefly.'
uv run dura-agent send demo 'What is 2 + 3?' --input-id first-message
uv run dura-agent status demo
uv run dura-agent history demo
uv run dura-agent resume demo
```

`python -m duraagent.clients.cli` provides the same client commands.
The CLI has no store, provider, extension-loading or login responsibilities.
It accepts provider-independent model names; the host's provider determines
which names it supports. Global routing options precede the command:

```bash
uv run dura-agent --url http://127.0.0.1:8765 --runtime research \
  create demo --model 'github-copilot/openai/<your-chat-model>'
uv run dura-agent --runtime research status demo
```

`models` performs `GET /v1/runtimes/{runtime}/models`, without creating a Session.
Copy a returned `name` into `create --model`. For example:

```json
[
  {
    "name": "github-copilot/openai/gpt-4.1",
    "provider_id": "github-copilot",
    "provider_type": "github-copilot",
    "vendor": "openai",
    "model_id": "gpt-4.1"
  }
]
```

The example is illustrative, not a guaranteed model. Names encode
`provider_id/vendor/model_id`; separators and percent signs inside each component
are percent-encoded. Thus `work/openai/gpt-4.1` and `personal/openai/gpt-4.1`
refer to different configured instances of the same `github-copilot` provider type.
The GitHub Copilot adapter reads the authenticated `/models` endpoint on every
query, lowercases the returned vendor, and includes enabled chat models supporting
Chat Completions. It does not filter by picker visibility. Before invocation it
checks the exact name against the current catalog; removed or mismatched models
fail explicitly instead of falling back. Discovery and completion share the same
request limiter across instances, including `Retry-After` cooldowns.
Authentication, transport and malformed-catalog failures are errors, not empty lists.
Discovery never rewrites persisted Session choices, and replay does not contact the provider.

Service URL, Runtime name and Session identity together address work. The same
Client may select different targets on successive operations; multiple Clients
can share one live Runtime. Closing a Client does not terminate shared execution.

Create Sessions explicitly. Model choices, system prompt and capability binding
are fixed at creation; concurrent strict creation has one winner and does not
overwrite existing choices. `--input-id` deduplicates message admission and keeps
the first payload. Use a new identity for genuinely new input. The Client never
automatically retries mutations after an ambiguous response.

## Inspection, waiting and recovery

`send`, `resume` and `receipt` return `session_id`, `event_id` and `created` as
soon as the input is durably admitted. They do not wait for execution to finish.
Read `status` or `history`, or subscribe to Events, to observe later progress.
The CLI prints these records directly rather than choosing a final answer.

`status` reports fixed configuration, metadata, committed version, pending-input
references and all Calls in the current work segment. Each Call includes its
domain status, derived-work waiting relation, request, start, result, attempt
failure and retry arrangement. Completed local Calls remain until the whole
segment settles; after retirement, their results remain in `history`.
There is no synthetic Session display state. Accepted history and pending inputs
come from one coherent storage snapshot. The snapshot can become stale while
travelling over the network, but cannot mix different commit points.
Inspection does not execute work or acquire its lease, and does not require the
reader's execution capabilities to match the Session. The Service itself must
be running; the Client does not open the database offline.

Event records use encoding version `1`, type names ending in `Event`, and
`event_id`. The SQLite layout is also a development format: use a fresh store
directory after layout changes; existing stores are not automatically migrated.

`history` returns accepted Events with zero-based positions, recorded times and
versioned record envelopes. A latest result may precede pending work.
`resume` submits a `ResumeRequestedEvent` without adding a prompt; `--input-id`
deduplicates that resume input. A bounded turn ends with `TurnLimitReachedEvent`
and becomes idle. Only a fresh input (resume, prompt, receipt or external Event)
can start another turn; restarts, duplicate input and wake-up hints cannot bypass
the bound. Recovery reuses durable reports or retries the same Call identity,
without reopening completed Calls or asking for manual outcome confirmation.
External systems are expected to honor `(session_id, call_id)` as the idempotency identity.
The Copilot adapter deterministically encodes that pair as `Idempotency-Key`,
preserving the authentication and Copilot request headers supplied by LiteLLM.
This does not prove provider-side deduplication. After a definitive failure,
a new prompt can start new work.

```bash
uv run dura-agent receipt demo CALL_ID '{"answer":true}'
```

Use the inquiry Call's `call_id` exposed by `status`, not the
start Event's `event_id`. The `request` supplies the prompt; `start.result_spec`
supplies the result schema and deadline.
Receipts must be finite JSON matching that result schema. Inquiry is an
ordinary external Tool Call; its successful result is `{"answer": ...}`.
The builtin approval interceptor accepts only a boolean answer. Equivalent
receipt retries reuse the first admission; conflicting results are rejected.
Generic external input uses the protocol's `submit_event` operation.

Commands print JSON on stdout and errors on stderr. Mutation exit codes:
`0` confirms successful admission or resource retrieval, not successful agent
execution; `1` reports a request/transport error. Background execution errors are
observable in history and current Call data, not the admission exit code;
argument errors return `2`, and Ctrl-C returns `130`.

## Python client and live Event synchronization

```python
import os
from duraagent.clients.cli.transport import HttpConnection

connection = HttpConnection(
    "http://127.0.0.1:8765", runtime="main", token=os.environ["DURA_AGENT_TOKEN"]
)
async with connection.events(session_id="demo") as events:
    local_history = await connection.history(session_id="demo")
    async for item in events:
        if item["index"] < len(local_history):
            continue
        if item["index"] != len(local_history):
            raise RuntimeError("Local history needs synchronization")
        local_history.append(item)
        print(item["index"], item["event"])
```

Entering `connection.events(...)` authenticates and waits for subscription readiness.
Query history inside that context, then merge live Events by position/Event identity
as above. On a gap or disconnect, explicitly reconnect and repeat the sequence;
there is no automatic reconnect or server-side catch-up. Query `status` separately
for pending inputs. Leaving a subscription closes its socket, not the shared Session.

The [Service transport specification](specs/ubiquitous-language.md#service-transport) defines frames,
errors and shutdown behavior. An ambiguous response may follow durable admission
or an effect: inspect before retrying. Restart recovers eligible work but does not
bypass an exhausted turn without fresh input.

## Shared-process console example

```bash
uv run python -m examples.shared_runtime \
  --runtime left=.local/shared-left --runtime right=.local/shared-right
```

This example owns a loopback Service on an ephemeral port and a console in the
same process. They still communicate over real HTTP with a private generated
host token. Each instance has the approval-gated arithmetic example mounted:

```text
runtimes
left models
left create demo --model github-copilot/openai/<your-chat-model>
right create demo --model github-copilot/openai/<your-chat-model>
left send demo "Use add to calculate 2 + 3" --input-id first
left status demo
right status demo
left receipt demo <inquiry-call-id> '{"answer":true}'
left history demo
quit
```

The reusable `console.run(connections, commands)` selects a Service connection
per command. Request, service and connection errors are printed on stderr without
closing the console or retrying the command. Inspect Session state before retrying
a mutation whose outcome is uncertain. The Service logs the underlying exception.
`terminal_commands()` supplies cancellable POSIX pipe input or a
redirected file; other hosts can supply their own asynchronous command stream.
After sending, inspect for a started `inquire` Call before submitting its receipt.
Do not immediately quit if this example's host should keep executing.
The example chooses to close its owned Service when its console exits. This
composition choice does not make ordinary Client connections own the Service.
