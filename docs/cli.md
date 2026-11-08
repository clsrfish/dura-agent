# Command-line interface

The CLI lives in the separate `dura_agent_client` Python package. It depends on
the public interaction protocol in `dura_agent.interfaces`, not on Runtime,
domain objects, storage ports or infrastructure. The two packages currently ship
in the same distribution; they are not independently versioned installations.
Clients and Runtime instances have a many-to-many relationship: one Runtime can
serve multiple clients, and one client can communicate with multiple Runtimes.
The host owns the Runtime instances and their lifecycles. Clients do not construct
providers or stores, initialize the core, implement business transitions, or
execute tools themselves.
Commands print JSON to standard output;
interactive device-login instructions go to standard error.

## Shared-process hosting

`dura_agent_client.cli.execute(arguments, connection: RuntimeProtocol)` is
asynchronous and selects a protocol endpoint for that operation. Reusing the same
client with another endpoint does not require reconstructing or rebinding the
client. It does not create an event loop or core instance. Other clients implement
their own interaction using the same `create`, `send`, `resume`, `status`,
`history`, `answer` and `confirm` protocol operations.

The host initializes each Runtime once, then exposes it through
`dura_agent.interfaces.runtime.RuntimeEndpoint`. This server-side adapter maps
protocol requests into application operations and returns detached, JSON-compatible
views. Clients receive neither Sessions nor storage handles; accepted Facts use
the existing versioned JSON envelopes. Importing the public protocol does not
import the adapter or core implementations.

The host can mount multiple clients and multiple Runtimes in the same process
and event loop. For example, with two host-initialized Runtime instances:

```python
from dura_agent.interfaces.runtime import RuntimeEndpoint
from dura_agent_client import cli

left = RuntimeEndpoint(left_runtime)
right = RuntimeEndpoint(right_runtime)
arguments = cli.parser().parse_args(["status", "same-session"])
await cli.execute(arguments, left)
await cli.execute(arguments, right)
await left.status(session_id="same-session")  # Another client's protocol operation.
```

Session leases still protect concurrent execution against shared storage.

Routing must retain both the target Runtime and the Session identity. Session
and Question identifiers alone do not select a Runtime. Independent state can
use separate stores; instances intentionally given the same store share its
Session history and lease coordination, rather than gaining automatic storage
isolation merely by being different Python objects.

Protocol creation supplies model, system-prompt and reasoning choices; the
server-side adapter constructs `SessionChoices` without mutating shared defaults
or another Session's choices. Answer construction belongs to Runtime, preserving
the Question's protocol and origin for every client. `send`, `answer` and `confirm`
also advance execution; `resume` advances without submitting another input.
`status` reconstructs accepted state without requiring the execution binding;
execution operations still require matching capabilities. Invalid or unknown
requests raise errors rather than yielding successful views.

### Request errors

Expected protocol rejections raise `dura_agent.interfaces.RequestError`. Clients
use its stable `code`, not exception-message matching or application exception
types. `message` describes the rejection; `as_dict()` returns a detached
JSON-compatible `{"code": ..., "message": ...}` value.

| Code | Meaning |
| --- | --- |
| `invalid_request` | An input value violates the request's required shape or value constraints |
| `session_not_found` | The selected endpoint has no accepted history for that Session |
| `session_exists` | Atomic creation found an existing Session; it does not replace its choices |
| `binding_mismatch` | Current host capabilities cannot execute the stored Session binding |
| `question_not_open` | The Question is not open in the selected Session |
| `answer_rejected` | Atomic admission rejected the Answer against accepted history and earlier queued inputs |
| `confirmation_rejected` | Confirmation violates the Call's state, known evidence or confirmation rules |
| `execution_conflict` | Protected work lost its lease, or confirmation cannot acquire ownership |

Error codes do not promise that an operation made no durable progress. An input
may already be admitted when subsequent execution loses ownership. Inspect the
selected Session before deciding how to continue; reuse a stable input ID when
retrying the same message. Clients do not automatically retry on these codes.

A competing `send` or `resume` still returns the current view when another run
owns the lease; unfinished work remains `pending`, not a fabricated failure.
A final failed Model result remains a normal `SessionView` with state `failed`.
Neither is an exception-based request rejection.

Answer admission also checks pending inputs inside the storage transaction.
When clients answer the same Question concurrently, at most one new Answer
enters the queue; the other receives `answer_rejected`, even if both values are
equal. A Question that is open but not required as a Dependency cannot be
answered either. Inspect state after a rejection rather than resubmitting
automatically. If the Question is already closed when the request starts,
`question_not_open` is returned before admission.

Only explicit application rejections and validation of incoming request values
are translated. Corrupt stored state, unexpected implementation/storage errors
and cancellation propagate to the host unchanged. Exception causes retain the
original diagnostic context. Authentication and composition failures occur
before the protocol endpoint and are host errors, not protocol request errors.

The `dura-agent` command below uses `bootstrap.py` as a small standalone console
host. `--store`, `--extension` and login are host setup, not client-owned core
configuration. Each standalone invocation starts its own process and exits:
it is useful for direct operation and restart/recovery examples, **not** a
resident multi-client server. Sharing a SQLite file is not sharing a live core.
This version supplies the in-process client boundary, not an HTTP/IPC transport
or daemon; a multi-client host supplies the selected protocol endpoint to each operation.
The standalone command selects one Runtime at startup, which is a mode of this
host, not a one-Runtime-per-process restriction on the architecture.

## Interactive shared-process example

The checkout includes a host that keeps named Runtime instances alive across
commands, with the approval-gated arithmetic tool mounted in each instance:

```bash
uv run dura-agent login
uv run python -m examples.shared_runtime \
  --runtime left=.local/shared-left --runtime right=.local/shared-right
```

In the console, prefix every Session command with its target Runtime. Model
choices below must name a Chat Completions-capable model enabled on your account.
Shell-style quoting keeps messages and JSON values together:

```text
runtimes
left create demo --model github_copilot/<your-chat-model>
right create demo --model github_copilot/<your-chat-model>
left send demo "Use add to calculate 2 + 3" --input-id first
right status demo
left status demo
left answer demo <question-id-from-left> true
left history demo
quit
```

`help` lists console usage and Session commands. Parsing errors and expected
request rejections are printed to stderr without disconnecting the console;
unexpected endpoint failures propagate to the host. `quit` or end-of-input
ends that client. This example host chooses to exit when its console ends, and
accepted state remains in each store. Restarting it does not automatically
advance stored work: use `status`, then `resume` or an explicit answer/confirmation.
Authentication and store configuration remain host setup, outside the console.

The reusable `dura_agent_client.console.run(connections, commands)` consumes an
asynchronous stream of command strings and only knows named `RuntimeProtocol`
endpoints. `terminal_commands()` supplies stdin for the example using cancellable
asynchronous pipes on POSIX, or redirected regular-file input; it does not leave
a blocking input thread behind on interruption. Other platforms can provide
their own asynchronous command stream. An embedding
host can run several such clients and Python protocol callers against the same
endpoint mapping. Each console processes commands sequentially; other clients
can inspect or submit work concurrently, and ending one console does not stop
another client's execution or initialize/reconstruct the shared Runtime.
The host still owns its event loop and shutdown policy. No socket server,
cross-process connection or autonomous background scheduler is introduced.

## Installation and first conversation

From this checkout:

```bash
uv sync --locked --extra copilot
uv run dura-agent login
uv run dura-agent create demo --model 'github_copilot/<your-chat-model>' \
  --system-prompt 'Answer briefly.'
uv run dura-agent send demo 'What is 2 + 3?' --input-id first-message
uv run dura-agent resume demo
```

`python -m dura_agent` provides the same commands. Choose a Chat
Completions-capable model available to your account; see the
[Copilot guide](copilot.md) for authentication and provider limitations.
Login does not call a model. Execution can consume your subscription allowance.

The default store is `~/.local/share/dura-agent`, outside the repository.
Global options must precede the command:

```bash
uv run dura-agent --store /path/to/store create demo \
  --model 'github_copilot/<your-chat-model>'
uv run dura-agent --store /path/to/store status demo
```

Create a Session explicitly before sending messages. Model choices, the optional
`--reasoning-effort`, system prompt and capability binding are fixed at creation;
subsequent commands use the stored choices. Creating an existing Session is an
error, not a way to reconfigure it. Concurrent protocol creations of the same
Session in the same store have exactly one winner; losers receive `session_exists`,
including when their host capabilities differ. Separate stores keep independent
Session namespaces. This decision comes from the creation transaction, not a
client-side existence check. A stable `--input-id` deduplicates message
submission; the first admitted content for that identity remains authoritative.
Use a new identity for a genuinely new message.

## Inspection, waiting and recovery

```bash
uv run dura-agent status demo
uv run dura-agent history demo
uv run dura-agent resume demo
```

`status` reports effective choices, unconsumed inputs, unfinished Calls, open
Questions, required dependencies, assignment terms, unresolved evidence and the
latest root Model result. That result may precede pending work; it is not a claim
that a new message has finished. `history` returns accepted Facts with their
positions, recorded times and existing versioned codec envelopes.

Inspection does not run the model, load extensions, create a missing store, or
acquire an execution lease. It works without the Copilot extra and even if an
extension needed for execution is currently unavailable.

`resume` does not enqueue a new message. It continues only the work selected by
Runtime, preserving durable results and effect evidence. It does not reopen
failed Final results or automatically confirm uncertainty. After fixing a
failed model request, submit a new message with a new input identity.

## Questions and uncertain outcomes

Use the identifiers displayed by `status`:

```bash
uv run dura-agent answer demo QUESTION_ID '{"approved":true}'
uv run dura-agent confirm demo CALL_ID --outcome succeeded --result '"Known answer"'
```

Answer values and confirmation results must be valid, finite JSON. Quote JSON
strings explicitly; for example, `'"yes"'`, not `'yes'`. Runtime constructs an
Answer through the existing Question, preserving its expected kind, version and
origin. Closed or unknown Questions are rejected.

Confirmation is only for an unresolved Call whose result you have established.
Use `--outcome succeeded` or `--outcome failed`. A Model Call requires text (a
JSON string); a Tool Call takes a JSON result through the existing confirmation
path, not an ordinary receipt. Runtime enforces the domain's confirmation rules,
and known durable evidence cannot be contradicted. Both `answer` and `confirm`
continue execution after accepting the explicit input.

## Application capabilities

### Runnable approval example

From the repository root, the existing arithmetic example also exposes
`examples.copilot:approved_arithmetic`. Use `python -m dura_agent` so the checkout's
`examples` namespace is importable; example files are not included in the wheel.
This composition adds a tool-approval Policy without changing the domain or CLI.

```bash
MODEL='github_copilot/<your-chat-model>'
uv run python -m dura_agent --store .local/copilot-example \
  --extension examples.copilot:approved_arithmetic create approval-demo \
  --model "$MODEL" \
  --system-prompt 'Use add for addition. Report its result or denial; do not retry denied work.'
uv run python -m dura_agent --store .local/copilot-example \
  --extension examples.copilot:approved_arithmetic send approval-demo \
  'Use add once to calculate 2 + 3.' --input-id addition-1
```

Once the model proposes `add`, `send` exits with code `3` and reports a required
Question containing the exact tool name and arguments. No tool is assigned or
executed before approval. An idle response without a Question means the model
did not propose a tool; inspect the response rather than assuming approval ran.

In standalone mode, each command is a separate process. You can close the
terminal and later inspect or resume the same Session; `resume` before answering remains waiting and keeps
the same Question, without repeating the model request.

```bash
uv run python -m dura_agent --store .local/copilot-example status approval-demo
uv run python -m dura_agent --store .local/copilot-example \
  --extension examples.copilot:approved_arithmetic resume approval-demo
```

Copy the `question_id` from `status`, replacing `QUESTION_ID` below. Supply the
JSON boolean `true` to approve or `false` to reject, not a quoted JSON string
such as `'"false"'` or an object such as `'{"approved":true}'`. Invalid answer
types explicitly reject the Tool Call and never grant permission.

```bash
uv run python -m dura_agent --store .local/copilot-example \
  --extension examples.copilot:approved_arithmetic answer approval-demo QUESTION_ID true
uv run python -m dura_agent --store .local/copilot-example \
  --extension examples.copilot:approved_arithmetic resume approval-demo
uv run python -m dura_agent --store .local/copilot-example history approval-demo
```

Approval permits that one Call's execution, after which Runtime returns the
result to the model. Rejection produces a failed Tool result without invoking
the handler; the model can describe the denial. A successful final Model reply
about a denied tool can therefore leave the Session idle with exit code `0`;
inspect history for the Tool outcome. Any new tool proposal requires its own
approval, including one that reuses a previous proposal ID.

After completion, `resume` reuses accepted results and does not repeat the model
or tool. Keep using the same store and factory for execution. The plain
`examples.copilot:arithmetic` factory has no approval Policy and cannot replace
the approved factory in an existing Session; use a new Session for that binding.
The standalone `examples/copilot.py` command remains the non-approval example.

### Custom compositions

By default the CLI has no tools or policies. To use application-defined
capabilities, pass one or more trusted zero-argument Python factories:

```bash
uv run dura-agent --extension my_app:capabilities create demo \
  --model 'github_copilot/<your-chat-model>'
uv run dura-agent --extension my_app:capabilities send demo 'Hello'
uv run dura-agent --extension my_app:capabilities answer demo QUESTION_ID 'true'
```

These are ordinary Python imports and execute local code: never load an
untrusted factory. In this example, `my_app` must be installed/importable in the
CLI's Python environment and expose a synchronous `capabilities()` function.
A factory returns an existing `Extension`, not a new plugin protocol.
Applications can use `ExtensionRegistry` inside their factories when
typed declaration resolution is needed. Runtime owns composition and binding
validation. Every execution command must supply the capabilities matching the
stored Session binding; omitting or changing them fails before input admission
or execution. Inspection requires no factory.

## Exit status

| Code | Meaning |
| --- | --- |
| `0` | Login, creation or inspection succeeded; execution commands reached an idle Session |
| `1` | An operation failed, or execution ended with a failed root Model result |
| `2` | Invalid command-line syntax or JSON input |
| `3` | Execution returned with pending work, prerequisites or an unresolved outcome |

`idle`, `pending`, `waiting`, `unresolved` and `failed` are CLI summaries of
existing domain properties, not additional persisted lifecycle states. Pending
work can also mean another process owns the lease or a run reached its operation
bound. The CLI does not claim that a bounded run finished all requested work.
Operational errors go to standard error; unexpected execution errors retain
their traceback. A failed root Model result remains visible in the JSON report.
