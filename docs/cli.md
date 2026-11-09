# Service and command-line client

`duraagent.harness` is the infrastructure-independent Harness.
`duraagent.services` composes the Harness with concrete infrastructure and exposes
RESTful commands/queries plus WebSocket progress.
Within the Service, `application` owns Harness-delegating use cases, `interfaces`
owns REST/WebSocket transport, and `infrastructure` contains concrete adapters.
The shared client contract lives in `duraagent.services.protocol`.
The standalone Harness engine is `duraagent.harness.runtime`.
Its public `Runtime` owns the environment, Session access, activation and execution
authority. It delegates each leased turn to an internal `SessionExecution`, which
handles single-Session progression, Call execution, result commitment and recovery.
That component is not a second public engine or a client-facing API.
`duraagent.clients.cli` contains the network CLI, console and Python connection.
They ship as independent distributions in a uv workspace. The Harness is
`duraagent-harness`, the host is `duraagent-services`, the client is
`duraagent-clients-cli`, and both host and client depend on the lightweight
`duraagent-services-protocol`. Installing the CLI does not install the Harness or host.
The arithmetic extension ships separately as `duraagent-harness-extensions-arithmetic`.
Inquiry and opt-in tool approval ship as `duraagent-harness-extensions-builtin`.
`duraagent-clients-web` is an independently installable, dependency-free shell:
it has no framework, entry point or protocol implementation yet. Future Web
interaction uses `duraagent.services.protocol`, not Harness or Service internals.
The shell commands are `dura-agent` and `dura-agent-service`.

The [normative specification](specs/ubiquitous-language.md#service-protocol) defines
the wire contract. The [logical architecture](specs/architecture/layers.component.puml)
shows ownership, [package composition](specs/architecture/packages.component.puml)
shows distribution dependencies, and
[Service interaction](specs/services/protocol/session-interaction.sequence.puml)
shows the client protocol.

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
| `duraagent-harness-extensions-arithmetic` | `duraagent.harness.extensions.arithmetic` |
| `duraagent-harness-extensions-builtin` | `duraagent.harness.extensions.builtin` |

`uv sync --locked` installs the development group and all seven members as editable
packages. Workspace source mappings resolve local development dependencies; the
published wheels declare ordinary version constraints, not local paths.

```bash
uv build --all-packages
uv build --package duraagent-harness
uv build --package duraagent-harness-extensions-arithmetic
```

Wheels and source distributions are written to `dist/`; building does not publish.
Install selected wheels into a separate environment using `pip install --find-links
dist PACKAGE_NAME`, or the equivalent `uv pip install` command. The CLI needs only
the protocol distribution and its transport dependencies. Service Copilot support
is the optional `duraagent-services[copilot]` extra.

The shared `duraagent`, `harness`, `extensions`, `services` and `clients` parent
paths are native PEP 420 namespaces. Do not add `__init__.py` or duplicate files
at shared namespace roots. Each distribution owns a distinct type marker; extension
and protocol distributions keep theirs inside their leaf packages.
The Harness's extension API is `duraagent.harness.extensions.api`; execution callback
types such as `CallContext` and `Decision` are exported by `duraagent.harness.runtime`.
Concrete extensions import these public APIs, depend on the Harness distribution,
and expose factories selected by the host. The arithmetic package provides
`arithmetic()`. Compose it with `builtin(require_approval=("add",))` to require
approval; `builtin()` alone provides inquiry without an approval rule.
If Session tool choices are explicit, include `inquire` as well as approved
tools so the approval mechanism has its required capability.
Recorded extension versions remain separate from distribution versions.

Package acceptance in `tests/specs/test_distribution.py` builds the wheels and
installs them into isolated environments. It runs the same `tests/specs/harness/`
contracts against the Harness wheel without installing the host or clients, and
checks extension removal without damaging the Harness. Registry and test dependencies
are constrained by `uv.lock`; these installs may populate uv's dependency cache.
They do not access a model provider or publish any package.

```bash
uv run pytest tests/specs/test_distribution.py
```

## Start the Service

```bash
uv sync --locked
uv run dura-agent-service login
```

Login runs on the host synchronously, saves Copilot credentials through LiteLLM
and does not invoke a model. Choose a Chat Completions-capable model available to
your account. Execution may consume your subscription allowance.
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
  --extension duraagent.harness.extensions.arithmetic:arithmetic \
  --extension duraagent.harness.extensions.builtin:builtin \
  serve
```

The Service listens on `127.0.0.1:8765`; `--port` changes its port.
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
uv run dura-agent create demo --model 'github_copilot/<your-chat-model>' \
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
  create demo --model 'github_copilot/<your-chat-model>'
uv run dura-agent --runtime research status demo
```

Service URL, Runtime name and Session identity together address work. The same
Client may select different targets on successive operations; multiple Clients
can share one live Runtime. Closing a Client does not terminate shared execution.

Create Sessions explicitly. Model choices, system prompt and capability binding
are fixed at creation; concurrent strict creation has one winner and does not
overwrite existing choices. `--input-id` deduplicates message admission and keeps
the first payload. Use a new identity for genuinely new input. The Client never
automatically retries mutations after an ambiguous response.

## Inspection, waiting and recovery

`status` reports choices, pending inputs, unfinished Calls with status, waiting
state, execution identity, request and execution start, and the latest conversation
Model result. Accepted history and pending inputs
come from one coherent storage snapshot. The snapshot can become stale while
travelling over the network, but cannot mix different commit points.
Inspection does not execute work or acquire its lease, and does not require the
reader's execution capabilities to match the Session. The Service itself must
be running; the Client does not open the database offline.

Event records use encoding version `1`, type names ending in `Event`, and
`event_id`. Use a fresh store directory for this development format; existing
stores are not automatically migrated.

`history` returns accepted Events with zero-based positions, recorded times and
versioned record envelopes. A latest result may precede pending work.
`resume` submits a `ResumeRequestedEvent` without adding a prompt; `--input-id`
deduplicates that resume input. A bounded turn ends with `TurnLimitReachedEvent`
and becomes idle. Only a fresh input (resume, prompt, receipt or external Event)
can start another turn; restarts, duplicate input and wake-up hints cannot bypass
the bound. Recovery reuses durable reports or retries the same execution identity,
without reopening completed Calls or asking for manual outcome confirmation.
External systems are expected to honor that idempotency identity. The Copilot
adapter forwards it as `Idempotency-Key`; this does not prove provider-side
deduplication. After a definitive failure, a new prompt can start new work.

```bash
uv run dura-agent receipt demo CALL_ID EXECUTION_ID '{"answer":true}'
```

Use the inquiry Call's `call_id` and `execution_id` exposed by `status`, not the
start Event's `event_id`. The `request` supplies the prompt; `start.result_spec`
supplies the result schema and deadline.
Receipts must be finite JSON matching that result schema. Inquiry is an
ordinary external Tool Call; its successful result is `{"answer": ...}`.
The builtin approval interceptor accepts only a boolean answer. Equivalent
receipt retries reuse the first admission; conflicting results are rejected.
Generic external input uses the protocol's `submit_event` operation.

Commands print JSON on stdout and errors on stderr. Mutation exit codes:
`0` idle, `3` pending/waiting, `1` failed execution or request/transport
error. Successful inspection returns `0` regardless of reported execution state;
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

The connection uses only Service contracts. Each HTTP operation owns and closes
its transport session; a subscription owns its socket until closed/cancelled.
WebSocket authentication is the first frame, not a URL parameter. Entering
`connection.events(...)` waits for the server's initial checkpoint, establishing
the live subscription before the history query. The server pushes every newly
committed Event after that boundary, never existing history, pending inputs or
transient model tokens. Multiple clients can subscribe to the same Session
independently; leaving one subscription does not stop another or the Session.

The client owns its local read model and last applied position. Query history
inside the subscription context on each connection, then merge buffered and live
Events, deduplicating the overlap by position/Event identity as above. Rebuild
the local projection from the fetched history before applying new Events.
On a gap or disconnect, explicitly reconnect and repeat this catch-up sequence;
the server does not replay missed Events or store client synchronization progress.
Query `status` separately for non-event state such as pending inputs.
No automatic reconnect or exactly-once delivery is promised.

Expected rejections raise Service `RequestError` with a stable `code`.
Invalid requests are HTTP 400; absent Runtime/Session 404; creation, binding,
and execution conflicts 409; missing authority 401.
Internal faults are logged by the host and surfaced as HTTP 500, not converted
into successful Session data. A lost response may follow durable admission or
an effect: inspect before retrying.

The standalone host closes subscriptions on shutdown and drains HTTP handlers
for up to 30 seconds. Interruption after that uses Harness recovery rules. Restarting
the Service automatically activates eligible persisted work and recovers
interrupted execution. It does not resume a turn that already stopped at its
operation limit without a fresh input.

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
left create demo --model github_copilot/<your-chat-model>
right create demo --model github_copilot/<your-chat-model>
left send demo "Use add to calculate 2 + 3" --input-id first
right status demo
left receipt demo <inquiry-call-id> <execution-id> '{"answer":true}'
left history demo
quit
```

The reusable `console.run(connections, commands)` selects a Service connection
per command. `terminal_commands()` supplies cancellable POSIX pipe input or a
redirected file; other hosts can supply their own asynchronous command stream.
The example chooses to close its owned Service when its console exits. This
composition choice does not make ordinary Client connections own the Service.
