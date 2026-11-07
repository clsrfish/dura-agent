# Command-line interface

The CLI is an inbound adapter and composition root. It uses the existing Runtime,
SQLite store and optional Copilot provider; it does not implement business
transitions or execute tools itself. Commands print JSON to standard output;
interactive device-login instructions go to standard error.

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
