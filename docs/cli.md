# Service and command-line client

`duraagent.harness` is the infrastructure-independent agent SDK.
`duraagent.service` composes the SDK with concrete infrastructure and exposes
RESTful commands/queries plus WebSocket progress.
`duraagent.clients` contains the network CLI, console and Python connection.
They currently ship in one distribution; importing or embedding the SDK does not
require the Service, aiohttp, LiteLLM or a concrete store.
The distribution is named `duraagent`, matching the common Python namespace.
The shell commands are `dura-agent` and `dura-agent-service`.

The [normative specification](specs/ubiquitous-language.md#service-protocol) defines
the wire contract. The [architecture diagram](specs/architecture.puml) shows
ownership, and [the protocol diagram](specs/service-protocol.puml) shows interaction.

## Start the Service

```bash
uv sync --locked --extra service --extra copilot
uv run dura-agent-service login
```

Login runs on the host synchronously, saves Copilot credentials through LiteLLM
and does not invoke a model. Choose a Chat Completions-capable model available to
your account; see the [Copilot guide](copilot.md). Execution may consume your
subscription allowance.

Set the same `DURA_AGENT_TOKEN` in the Service and Client environments. Generate a
random secret of at least 32 characters and keep it out of source control, URLs
and logs. For example, in a shell whose environment will be shared with clients:

```bash
export DURA_AGENT_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run dura-agent-service \
  --runtime main=.local/main \
  --runtime research=.local/research \
  --extension examples.copilot:approved_arithmetic \
  serve
```

The Service listens on `127.0.0.1:8765`; `--port` changes its port.
Without `--runtime`, it mounts `main` at `~/.local/share/dura-agent`.
Runtime names must be unique. Each path selects a real SQLite store; deliberately
using the same path also shares that store's Sessions and execution authority.
Host extensions are trusted `MODULE:FACTORY` functions returning SDK Extensions.
The host initializes Runtime instances once, before accepting requests.

`python -m duraagent.service` provides the same host commands.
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

`python -m duraagent.clients` provides the same client commands.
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

`status` reports choices, pending inputs, unfinished Calls, Questions, unresolved
outcomes and the latest root Model result. Accepted history and pending inputs
come from one coherent storage snapshot. The snapshot can become stale while
travelling over the network, but cannot mix different commit points.
Inspection does not execute work or acquire its lease, and does not require the
reader's execution capabilities to match the Session. The Service itself must
be running; the Client does not open the database offline.

`history` returns accepted Facts with zero-based positions, recorded times and
versioned record envelopes. A latest result may precede pending work.
`resume` advances existing work without submitting a new message. It preserves
durable results and effect evidence, does not reopen final failures, and does not
automatically confirm uncertainty. After a definitive failure, a new input can
start new work.

```bash
uv run dura-agent answer demo QUESTION_ID true
uv run dura-agent confirm demo CALL_ID --outcome succeeded --result '"Known answer"'
```

Answer/confirmation values must be finite JSON. Answers use the Question's
expected kind/version and are interpreted by SDK Policy, not by the CLI.
Concurrent new Answers cannot both enter the queue, even with equal values.
Confirmation cannot replace known definitive evidence or reopen a finished Call.

Commands print JSON on stdout and errors on stderr. Mutation exit codes:
`0` idle, `3` pending/waiting/unresolved, `1` failed execution or request/transport
error. Successful inspection returns `0` regardless of reported execution state;
argument errors return `2`, and Ctrl-C returns `130`.

## Python client and durable WebSocket progress

```python
import os
from contextlib import aclosing

from duraagent.clients.transport import HttpConnection

connection = HttpConnection(
    "http://127.0.0.1:8765", runtime="main", token=os.environ["DURA_AGENT_TOKEN"]
)
view = await connection.status(session_id="demo")
async with aclosing(connection.events(session_id="demo", after=-1)) as events:
    async for item in events:
        print(item["index"], item["fact"])
```

The connection uses only Service contracts. Each HTTP operation owns and closes
its transport session; a subscription owns its socket until closed/cancelled.
WebSocket authentication is the first frame, not a URL parameter. The stream
contains only committed history, not pending inputs or transient model tokens.
Keep the last **processed** position durably and supply it as `after` on reconnect.
An ambiguous disconnect can cause replay; deduplicate by position/Fact identity.
No automatic reconnect or exactly-once delivery is promised.

Expected rejections raise Service `RequestError` with a stable `code`.
Invalid requests are HTTP 400; absent Runtime/Session 404; creation, binding,
Question, Answer, confirmation and execution conflicts 409; missing authority 401.
Internal faults are logged by the host and surfaced as HTTP 500, not converted
into successful Session data. A lost response may follow durable admission or
an effect: inspect before retrying.

The standalone host closes subscriptions on shutdown and drains HTTP handlers
for up to 30 seconds. Interruption after that uses SDK recovery rules. Restarting
the Service does not automatically execute persisted work; inspect, then resume
or answer/confirm explicitly.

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
left answer demo <question-id> true
left history demo
quit
```

The reusable `console.run(connections, commands)` selects a Service connection
per command. `terminal_commands()` supplies cancellable POSIX pipe input or a
redirected file; other hosts can supply their own asynchronous command stream.
The example chooses to close its owned Service when its console exits. This
composition choice does not make ordinary Client connections own the Service.
