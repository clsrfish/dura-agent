# Command-line interface

The CLI is one client of the shared application core, not the composition root.
The host owns one Runtime and its lifecycle; CLI and other in-process clients use
that same instance. Clients do not construct providers or stores, initialize the
core, implement business transitions, or execute tools themselves.
Commands print JSON to standard output;
interactive device-login instructions go to standard error.

## Shared-process hosting

`dura_agent.clients.cli.execute(arguments, runtime)` is asynchronous and accepts
the host's existing Runtime. It does not create an event loop or core instance.
Other Python clients use that same Runtime's `create_session`, `submit_message`,
`inspect`, `answer_question`, `confirm_outcome` and `run` operations.
The host initializes Runtime once, then can mount multiple client adapters in
one process/event loop. Session leases still protect concurrent execution.

Creation can supply explicit `SessionChoices` through `config=` without mutating
shared defaults or another Session's choices. Answer construction belongs to
Runtime, preserving the Question's protocol and origin for every client.
`inspect` reconstructs accepted state without requiring the execution binding;
`restore` and execution operations still require matching capabilities.

The `dura-agent` command below uses `bootstrap.py` as a small standalone console
host. `--store`, `--extension` and login are host setup, not client-owned core
configuration. Each standalone invocation starts its own process and exits:
it is useful for direct operation and restart/recovery examples, **not** a
resident multi-client server. Sharing a SQLite file is not sharing a live core.
This version supplies the in-process client boundary, not an HTTP/IPC transport
or daemon; a multi-client host injects its one Runtime into all clients.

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
error, not a way to reconfigure it. A stable `--input-id` deduplicates message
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
strings explicitly; for example, `'"yes"'`, not `'yes'`. The CLI constructs an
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
