# dura-agent

An event-sourced execution runtime for durable AI agents.

The event history is the source of truth for business state and causality.
OpenTelemetry observes execution; it is not the mechanism that connects or
recovers the workflow.

## Execution model

```text
external input -> durable inbox -> event history -> session projection
                                       ^                  |
                                       |                  v
                                  outcome events <- operation
                                                        |
                                               interceptor decisions
                                              /         |          \
                                           continue   reject      suspend
                                              |                    |
                                         execute operation    input requested
                                         /          \              ^
                                     effect      input tool -------+
                                                                   |
                                                    reply -> durable inbox
```

- **Event** records a fact, with an event ID, causation ID, correlation ID and,
  where applicable, an operation ID.
- **Session** is a disposable projection of the complete event history. It
  tracks pending model work, individual tool calls, operation attempts,
  interceptor decisions and outstanding input requests.
- **Operation** is one model or tool invocation with stable identity and input.
  A model's tool-call batch becomes separately durable operations.
- **Interceptor** returns `Continue`, `Reject` or `Suspend`. It does not own
  database transactions or hold an in-memory coroutine open while awaiting a
  human.

Requested operations, passed/rejected decisions and interception failures, input requests,
accepted replies, attempts and completions all appear in the event history.
Replaying history never invokes an interceptor, model, tool or telemetry adapter.
Execution resumes from the reconstructed state, not from a serialized call stack.

`Session.next_operation()` proposes one model or tool operation, or returns the
already-active operation during recovery. Runtime persists the proposal before
interception and passes that operation directly to `OperationHandler`.
The handler returns one `OperationResult`: a model response event, a tool result,
or a tool input request. `actions.py`, `CallModel`, `CallTools` and `ActionHandler`
are removed; there is no intermediate action/batch-dispatch layer.
Tool-call batches remain in `ReasoningEvent` and are advanced one operation at a time.

The default planner follows a ReAct flow. Model adapters implement `ModelProvider`;
tools implement `Tool`. These ports do not depend on SQLite or the runtime.

## Extension points and extensions

An extension point is a typed hook location, not a particular feature.
`Extension` contributes to named points; interception, wrapping and observation
are capabilities of a point, not parallel global registration mechanisms:

| Extension point | Contract | Examples |
| --- | --- | --- |
| Tool catalog | `Tool`, `ToolDefinition`, `ToolCatalog` | Built-in `echo`, `load_skill`, `load_skill_resource`, `ask_user`, application tools |
| `model_call` | `ModelCallExtensionPoint` | Model interceptors, call wrappers, GenAI inference observation |
| `tool_call` | `ToolCallExtensionPoint` | Permission approval, tool budgets, wrappers, GenAI tool observation |
| `run` | `RunExtensionPoint` | Run lifecycle observers, GenAI agent observation |
| `event_commit` | `EventCommitExtensionPoint` | Post-commit logging, OpenTelemetry, custom metrics |

Model and tool call points each expose `interceptors`, `control_wrappers` and
`observers`. Runtime selects the point from the persisted operation kind; a
tool interceptor is never called for a model operation, and vice versa.
Within the selected point, durable interception runs first. Only after it
passes does the local call pipeline run: observers enclose control wrappers
and the terminal provider/tool. Rejection and suspension do not enter that
execution pipeline. Contributions retain extension declaration order.
Both call hooks use `CallContext` from `core.hooks.call`, exposing `operation` and `session`.
Each invocation concerns one operation; tool contexts have no batch index or size.
Wrappers cannot replace the operation or execution session.
Model and tool handler/result types remain distinct. Model-proposed `ToolCall`
values become Operations in the session projection; internal tool execution and
ledger claims consume that Operation directly, without converting it back.

`run` and `event_commit` expose only `observers`. Sharing the hook-point
structure does not grant every point permission to reject or suspend work.
Event commits themselves remain kernel operations; their observation hook
runs after a successful commit and cannot undo it.

```python
from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.core.hooks.run import RunExtensionPoint
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.extensions import Extension

extension = Extension(
    id="application",
    version="1",
    model_call=ModelCallExtensionPoint(interceptors=(model_policy,)),
    tool_call=ToolCallExtensionPoint(
        interceptors=(tool_policy,),
        control_wrappers=(tool_wrapper,),
    ),
    run=RunExtensionPoint(observers=(run_observer,)),
    event_commit=EventCommitExtensionPoint(observers=(event_observer,)),
)
```

`ExtensionRegistry.register()` registers a typed configuration model
and an allowlisted factory returning `Extension`. Profile `extensions` declarations
select those factories. Programmatic callers can instead pass `extensions=(...)`
to the composition functions. Adding a logging sink or telemetry backend requires
no runtime changes and no feature-specific Profile field.

```yaml
extensions:
  - id: logging
    version: "1"
    config:
      logger_name: my_agent.events
      level: INFO
  - id: hitl
    version: "1"
    config:
      approval:
        approval_tools: [echo]
        allowed_actors: [operator]
  - id: tool_call_budget
    version: "1"
    config:
      limit: 8
```

Logging is opt-in and uses the application's standard Python logging handlers;
it never configures the root logger. Only causal metadata is logged by default,
not prompts, tool arguments/results or human replies.

Event-commit observers cannot control execution, are invoked only for newly
committed events, and have isolated failures. Observers can be enabled, disabled or
reconfigured when resuming a Session without changing its business configuration.
The effective tool catalog is snapshotted at composition and bound to every Session,
including programmatic assembly: names, versions, descriptions, input schemas,
execution modes and tool configuration bindings.
Changing the source collection does not change an assembled Runtime; exposed
definitions are detached copies. Tool-contributing extension identities and versions
are bound too, as is their declarative Profile configuration.
Invocation rejects a tool whose live definition
has changed since assembly. Tool authors must still version behavioral changes;
Python implementations are trusted code, not immutable or sandboxed.
Control contributions remain durably bound by hook point, interceptor identity,
version and configuration. Interceptor IDs must be unique within a point;
the same ID can appear in both call points. Moving an interceptor between points
invalidates the old Session binding. Call-wrapper extensions also bind their hook
point, identity, version and
Profile configuration; programmatic wrapper authors must bump the extension
version when behavior or configuration changes. Minimal internal failure
diagnostics remain outside extension dispatch to avoid recursively invoking a
failed observer.

Event commits, lease fencing and replay are fixed kernel responsibilities, not
optional extension points. Composition accepts one feature assembly parameter:
`extensions`. Each `Extension` contributes `tools`, `model_call`, `tool_call`,
`run` and/or `event_commit`; the runtime receives resolved contracts rather
than registry or Profile configuration. The old top-level `interceptors`,
`event_observers` and `run_observers` fields are removed.

Built-in and third-party tools use the same contribution path:

```python
from dura_agent.composition import create_runtime
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension

runtime = create_runtime(
    repository=environment.repository,
    tool_executions=environment.tool_executions,
    provider=environment.provider,
    extensions=(
        builtin_tools_extension(enabled=("echo",)),
        Extension(id="application_tools", version="1", tools=(my_tool,)),
    ),
)
```

`create_runtime()` has no separate `tools` argument, and
`create_runtime_for_profile()` has no `extra_tools` argument.
Composition merges `Extension.tools`, rejects duplicate names, and freezes the
effective catalog. The execution layer depends only on the core `ToolCatalog`
protocol, not `ToolRegistry` or any concrete tool implementation.
Built-in tools are opt-in and still pass through ordinary interception and
durable execution. A tool-only `Extension` is valid.

## Durability boundaries

SQLite persists immutable Session configuration separately from ordered events.
The first `session_started` event records a configuration fingerprint. Inbox
promotion and event append are transactional; appends also check the expected
event index and current run lease. No broker is required.
Only the current database schema is accepted. Unsupported schemas fail explicitly;
initialization never upgrades or rewrites an older database. Reopening a current
database is idempotent.

Function-tool execution uses a ledger keyed by Session + Agent + tool-call ID.
Input tools instead recover requests and replies directly from event history.

- Results written to the ledger but not yet to history are recovered without
  repeating the tool.
- A claimed call without a durable result becomes **blocked/unknown**, rather
  than being blindly retried or treated as ordinary model input.
- `resolve_operation()` records application-authorized reconciliation and its actor
  and reason before continuing. It does not execute the tool again.
- Lease loss stops dispatch and cancels cooperative asynchronous execution.
  Tool claims verify the owner in the database transaction. Cancellation cannot
  undo an external side effect or stop an already-running synchronous thread.

Cancellation, operation timeout and lease loss join owned execution tasks before
`run()` returns or releases its lease. Observer cleanup is joined too.
`FunctionTool` waits for an already-running synchronous function's thread to finish
before propagating cancellation. Late output is never accepted as a successful
timed-out or lease-lost operation. Timeouts bound execution, not cleanup duration:
callbacks must cooperate with cancellation, and synchronous functions must
eventually return. A hung callback/thread can delay shutdown indefinitely;
hard termination requires application-owned process isolation.

There is no universal exactly-once guarantee for external systems. Tools with
side effects should use backend idempotency and result reconciliation.
Interrupted model attempts may be issued again. Unexpected execution errors
and truncated model responses are recorded as blocked operations.
After an abrupt process crash, another worker must wait for the persisted lease
to expire; configure `run_lease_seconds` for the desired failover latency.

`run()` performs a bounded number of operations. Outcomes distinguish `busy`,
`idle`, `completed`, `operation_limit`, `waiting` and `blocked`. One run promotes at
most one new user message, but it can resume the matching reply of an already
waiting operation without consuming unrelated user messages.
The bound is named `max_operations_per_run` in Session configuration and Profiles;
`RunOutcome.operations_completed` counts completed operations, not tool batches.
The former action-count field names and `action_limit` state are removed.

`run_ready(limit=...)` discovers and processes a bounded batch of runnable
sessions. An application worker can call it on startup and after incoming input; the
library does not start a background service implicitly. Discovery is currently
based on event replay and pending inbox data, not a separate authoritative
workflow state table.
Each result is a `SessionRunSuccess` with `session_id`, `agent_id` and `outcome`,
or a `SessionRunFailure` with those identities, `error_type` and `error`.
Ordinary per-session exceptions are reported and logged without aborting the
remaining batch; cancellation and discovery failures propagate.
An interceptor exception produces `InterceptionFailedEvent` and blocks the
operation before execution, so repeated bounded scans cannot be starved by that
session. No execution attempt or successful permission decision is fabricated.
An application may explicitly reconcile that operation as **failed**; marking it
successful is forbidden. A changed policy requires a new Session, not implicit
retries or approval bypass.

## Host: execution environment

The Host only assembles **environment resources**. It does not own agent
execution, scheduling, concurrency limits, input routing or authentication.
`host/` defines an `Environment` containing storage and model ports, a `Host`
protocol with one method, `environment()`, and an `InProcessHost` implementation.
Neither Host nor Runtime imports the other.

```text
Host -> scoped Environment ------+
                                 |
Profile / tools / extensions ----+--> composition -> Runtime
                                                       ^
                                                       |
                           application: inputs, scheduling, task lifetime
```

Each `InProcessHost.environment()` call obtains a resource scope from an
application-supplied factory. The factory creates environment dependencies and
releases owned clients/connections in `finally` or an `AsyncExitStack`.
It yields ports, not a Runtime. Resources supplied from outside the factory remain
owned by their caller. Factory errors and application exceptions follow normal
async context-manager semantics; the Host does not intercept them.

Runtime assembly, initialization and all execution calls happen explicitly outside
the Host. Business configuration and extension selection stay in composition.

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dura_agent.composition import create_runtime_for_profile
from dura_agent.host import Environment, InProcessHost
from dura_agent.adapters.sqlite import SqliteRuntimeStore

# profile is a loaded AgentProfile.
# open_model_provider() is an application-defined async context manager
# that creates and closes the concrete ModelProvider and its client.
@asynccontextmanager
async def resources() -> AsyncIterator[Environment]:
    async with open_model_provider() as provider:
        store = SqliteRuntimeStore("agent.db")
        # SQLite opens/closes connections per operation; no store.close() is needed.
        yield Environment(
            repository=store,
            tool_executions=store,
            provider=provider,
        )

host = InProcessHost(resources)
async with host.environment() as environment:
    runtime = create_runtime_for_profile(
        repository=environment.repository,
        tool_executions=environment.tool_executions,
        provider=environment.provider,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="s", agent_id="a", content="Hello", event_id="request-1"
    )
    outcome = await runtime.run(session_id="s", agent_id="a")
    history = await runtime.history(session_id="s", agent_id="a")
```

The application calls Runtime directly to submit messages/replies, read history,
reconcile operations, run a session or scan ready work. Authentication and
reconciliation authorization also belong to the application, not Host.
No runtime facade, semaphore, work queue or polling task is hidden in Host.

The application owns execution-task lifetimes and must finish all work using
environment resources before leaving their scope. Host neither tracks nor drains
running operations and makes no execution-cancellation guarantee. Resource cleanup
is the factory's responsibility; cancellation cannot undo external side effects.
The Runtime's database lease remains the execution authority.

Only local resource assembly is supplied today. A multi-process or distributed
deployment would use process-local environment factories to connect to the
appropriate backends; process pools, worker scheduling and wakeup routing belong
to the application/deployment layer, not the Host contract. Distributed execution
also requires shared storage with cross-node leases/fencing; the SQLite adapter
is not that backend. Notifications are hints, never a replacement for event history.

### Retries belong to providers and tools

The concrete `ModelProvider` owns model retries, including error classification,
backoff and SDK rate-limit handling. Each Tool or its client owns tool retries and
backend idempotency. Neither Host nor Runtime implements retries or a retry-policy
extension point. One runtime invocation may encompass several internal network
attempts, but their retry counters and delays are not part of the event history.
Provider-owned logging or telemetry may observe those attempts.

Crash recovery is a separate concern: interrupted model work may be reissued,
known tool results are reused, and unknown tool outcomes require reconciliation.
An error escaping a Provider or Tool is not permission for the Runtime or an
application scheduler to invoke it again automatically.

## Context compression scaffold

`extensions/builtin/context_compression/` contains `ContextCompressionConfig`,
`ContextCompressionWrapper` and `context_compression_extension()`. The default
registry recognizes `context_compression@1` with empty configuration; registration
does not enable it. The factory reserves `model_call.control_wrappers`, not a
permission interceptor or a tool hook.

Compression strategies, thresholds, summary persistence and model-message
projection integration are **not implemented**. The scaffold neither rewrites
Session nor deletes event history; Event Source remains authoritative. No
configuration fields are accepted yet. If explicitly enabled, it raises
`NotImplementedError` before calling the Provider. Runtime records a failed
model operation and blocks it instead of pretending compression succeeded.
Leave this extension disabled for normal execution.

## Model budget scaffold

`extensions/builtin/model_budget/` currently contains only `ModelBudgetConfig`,
`ModelBudgetInterceptor` and the `model_budget_extension()` factory. The factory
contributes to `model_call.interceptors`; the default registry recognizes
`model_budget@1` with empty configuration. Registration does not enable it.

Token/fee limits, accounting, reservations and settlement are **not implemented**.
No budget configuration fields are accepted yet. If explicitly enabled, the
placeholder raises `NotImplementedError` before the provider is called. Runtime
records an interception failure and blocks the operation; it does not pretend
that a budget check passed. Leave this extension disabled for normal execution.
The existing Provider usage fields remain usage reporting only.

## Permissions and human input

The built-in `hitl` extension contributes two independent capabilities:

- **Approval:** `ApprovalInterceptor` is registered at `tool_call.interceptors`;
  it checks a persisted tool operation and can allow,
  reject or suspend it for permission. Denial prevents tool execution.
- **Input:** the model calls `ask_user` with a prompt and optional response JSON
  Schema. This is a tool, not an interceptor matching arbitrary operation names.

Both produce `InputRequestedEvent`, with an explicit `interceptor` or `tool`
source, and return `waiting` without holding a coroutine or run lease open.
The application authenticates the respondent and calls `submit_response()`.
The repository atomically validates the pending request, actor, schema and
expiration, deduplicates the reply and durably stamps its receipt time.
After restart, approval resumes the interceptor; an input-tool reply becomes
that call's `ToolCallFinishedEvent` and enters model context as a tool result.

`InputResponse.actor_id` is supplied by a trusted application; it is not authentication.
Do not expose it as an unrestricted, client-selected identity.

The interceptor's identity, implementation version and configuration binding
are pinned to the Session. Decisions refer to the exact operation fingerprint.
Control interceptors cannot mutate the operation or replace approved arguments.
Changing the policy configuration requires an explicit new Session; automatic
policy migration is not implemented.
Expired unanswered requests produce `InputExpiredEvent` and fail the operation
when a worker next processes them. Replies accepted before the deadline remain valid even when
processed or retried later. Reply promotion and expiration share a transaction:
an already accepted reply wins, and a reply delayed until after expiration or
closure is rejected rather than silently orphaned. Caller-supplied receipt times
cannot bypass the deadline.

Approval responses are control data, not chat messages. `ask_user` responses
are tool results, not additional user messages. Neither silently rewrites
approved tool arguments. Approval rules can also apply to `ask_user`: the
approval must pass before the tool can publish its question.

The built-in `hitl` extension owns its configuration, approval interceptor,
input tool and factory in
`extensions/builtin/hitl/`. Enable it declaratively:

```yaml
extensions:
  - id: hitl
    version: "1"
    config:
      approval:
        approval_tools: [echo]
        allowed_actors: [operator]
      input:
        allowed_actors: [operator]
        timeout_seconds: 3600
```

For programmatic assembly, pass
`hitl_extension(HitlConfig(...))` in `extensions`, importing both names from
`dura_agent.extensions.builtin.hitl`. Choose `approval=ApprovalConfig(...)`,
`input=InputConfig(...)`, or both. At least one capability is required;
`input: {}` enables `ask_user` with no deadline and any application-authenticated
respondent. Actor restrictions and deadlines are trusted extension configuration,
not model-controlled arguments. The extension does not implement a UI.
The standalone `permissions` and `human_input` registrations are removed.

Approval and tool-budget interceptors each own a validated, immutable `config`;
policy fields and validation are not repeated in the interceptor. Direct construction
uses `ApprovalInterceptor(config=ApprovalConfig(...))` or
`ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=...))`.
Their bindings are detached JSON representations of that configuration.
Profile arrays remain JSON lists; approval configuration freezes them into tuples.

For example, the model can call `ask_user` with:

```json
{
  "prompt": "Which region should I use?",
  "input_schema": {"type": "string", "enum": ["east", "west"]}
}
```

Omitting `input_schema` expects a string reply. Malformed arguments yield a
failed tool result; they do not suspend execution.

`tool_budget/` remains a separate policy extension with its own configuration,
interceptor and factory. Programmatic callers use
`tool_budget_extension(ToolCallBudgetConfig(limit=...))` from
`dura_agent.extensions.builtin.tool_budget`. Its declarative ID is
`tool_call_budget`; it counts completed tool calls
within a run, not across the whole Session.

Custom interceptors implement the exported `Interceptor` protocol and register
at `model_call.interceptors` or `tool_call.interceptors`. Requests use JSON Schema.
Multiple interceptors at a point run in declared order, and completed decisions
are not re-executed after a restart.

```python
from dura_agent.core.interaction import InputResponse
from dura_agent.core.events import InputRequestedEvent

outcome = await runtime.run(session_id="s", agent_id="a")
history = await runtime.history(session_id="s", agent_id="a")
request = next(
    entry.event for entry in reversed(history)
    if isinstance(entry.event, InputRequestedEvent)
)
# The application authenticates this actor and collects the answer.
await runtime.submit_response(
    session_id="s",
    agent_id="a",
    response=InputResponse(
        request_id=request.request.request_id,
        actor_id="operator",
        value=True,
    ),
)
from dura_agent.core.runs import SessionRunFailure

for result in await runtime.run_ready():
    if isinstance(result, SessionRunFailure):
        print(result.session_id, result.error_type, result.error)
    else:
        print(result.session_id, result.outcome.state)
```

## Profiles and skills

Configuration lives under the repository root:

```text
.agents/
  agents/
    assistant.agent.md
  skills/
    review/
      SKILL.md
      references/
        checklist.md
  commands/
```

Profiles declare prompts, enabled tools, skills and versioned extension
configuration. A registry explicitly maps extension names and versions to
typed configuration models and factories. Configuration never imports arbitrary
Python modules.

`create_runtime_for_profile()` is the composition entry point. Permissions,
tool-call budgets and observation are declared through `extensions`, not
feature-specific Profile fields. Frontmatter uses a strict schema; custom
attributes belong in the explicit `metadata` mapping. Unknown fields are errors.

```yaml
---
description: An agent that asks before running echo
metadata:
  team: platform
builtin_tools: [echo]
extensions:
  - id: hitl
    version: "1"
    config:
      approval:
        approval_tools: [echo]
        allowed_actors: [operator]
---
You are a helpful assistant.
```

Skills are discovered as versioned content bundles, not eagerly concatenated
prompts. The built-in extension contributes two tools when skills are configured:

| Tool | Arguments | Result |
| --- | --- | --- |
| `load_skill` | `{"name": "writer"}` | Skill name, version, instructions and a list of resource paths, without resource contents |
| `load_skill_resource` | `{"name": "writer", "path": "references/guide.md"}` | Skill name, version, selected resource path and its text content |

The model sees skill discovery metadata through `load_skill`, then loads individual
resources only when needed. Both tools use the same pinned bundle, not live
filesystem reads. Resource paths must exactly match an entry in that skill's bundle;
unknown skills, unknown paths and malformed arguments produce explicit tool errors.
No prior `load_skill` call is required when the caller already knows the path.
Each result is persisted in the same event history as any other tool result.
Neither tool executes scripts or grants permission to other tools.
`load_skill` now uses tool version `2` because its resource result shape changed.

Profile `builtin_tools` and `skills` selections are assembled by
`builtin_tools_extension()` into a normal tool contribution, not a special Runtime
path. Alternatively, declare `id: builtin_tools`, `version: "1"` and
`config: {enabled: [echo]}` in `extensions`; do not select the same built-in
extension through both forms. Custom typed extension factories can return tools
just like the built-in factory.

Skill content is snapshotted at assembly. Profile binding includes the skill
content versions; a changed bundle cannot silently replace the version used by
an existing Session. Filesystem skills use `<skill>/SKILL.md` bundles; flat skill
documents are rejected.
`SkillCatalog.snapshots()` produces the complete, restorable data accepted by
`from_snapshots()`. `SkillDefinition.to_tool_result()` produces the model-facing
`load_skill` result instead: name, version, content and a resource-path list.
That tool result is not a replacement for the full skill snapshot.
Effective tool definitions also participate in the execution fingerprint.
Tool authors must bump `ToolDefinition.version` when implementation semantics
change; function code is not introspected or hashed.

Custom input tools use the same `Tool` contract with
`ToolDefinition(execution="input", binding={...})`, and `invoke()` returns an
`InputRequest`. Bind all execution-affecting configuration. Input tools must
only construct requests: no external side effects, background waits or local
state needed for recovery. Request construction may run again if interrupted
before persistence; once committed, the same request is reused without invoking
the tool again. The reply and final result are recovered from event history.
Unlike side-effecting function tools, input tools do not claim the
`tool_executions` ledger. Runtime dispatches by execution mode, never by a
built-in tool name. Tool-call wrappers and lifecycle observers receive
`ToolCallResult`, either a finished result or an input-request event; returning
a request ends the local invocation, not the durable tool call.

## OpenTelemetry

The extension implements the supported operation conventions from
[OpenTelemetry GenAI semantic conventions, revision `e07f4eb`](https://github.com/open-telemetry/semantic-conventions-genai/tree/e07f4ebacb08f56db8c4c882d117720333fbca04/docs/gen-ai).
These conventions are **Development** status, not a stable compliance certification.
The implementation pins span names, attribute types, metric names and bucket
boundaries to that revision rather than mixing deprecated and current conventions.

Install the optional adapter with:

```bash
uv sync --extra telemetry
```

The adapter contributes observers to model, tool, run and event-commit hooks.
It never contributes interceptors or control wrappers. The application owns
tracer/meter providers, exporter configuration, flushing and shutdown; no global
providers are installed.

```python
from dura_agent.extensions.builtin.opentelemetry import register_opentelemetry
from dura_agent.extensions.builtin import default_extension_registry

registry = default_extension_registry()
register_opentelemetry(
    registry,
    tracer_provider=tracer_provider,
    meter_provider=meter_provider,
)
# Pass extension_registry=registry to create_runtime_for_profile().
```

```yaml
extensions:
  - id: opentelemetry
    version: "1"
    config:
      provider_name: openai
      request_model: gpt-4.1
      model_operation: chat
      causal_cache_size: 1024
```

The optional adapter must be registered with at least one host-owned provider;
declaring an unregistered extension fails explicitly. Exporter credentials and
global SDK setup do not belong in Profile data. `provider_name` is required and must
identify the actual configured provider; use the standard provider spelling when
applicable (e.g. `azure.ai.openai`, `anthropic`, `openai`). `request_model` is optional:
omit it when the model is unknown or selected dynamically rather than reporting a
placeholder. `model_operation` accepts `chat` (default), `generate_content`, or
`text_completion`. These settings describe the Provider used by this runtime;
they do not configure or select the model. `agent_name` optionally overrides the
Profile name. Exported names are operational metadata and must not contain secrets.

For programmatic assembly, pass
`opentelemetry_extension(OpenTelemetryConfig(provider_name="openai", request_model="gpt-4.1"),
tracer_provider=tracer_provider, meter_provider=meter_provider)` in `extensions`.
Both names are exported by `dura_agent.extensions.builtin.opentelemetry`.

### GenAI operation spans and metrics

| Boundary | Span name | Kind |
| --- | --- | --- |
| Acquired in-process `run()` invocation | `invoke_agent {agent_name}` (or `invoke_agent`) | `INTERNAL` |
| Logical model call | `{model_operation} {request_model}` (omit unknown model) | `CLIENT` |
| Logical tool call | `execute_tool {tool_name}` | `INTERNAL` |
| Skill loading | `execute_tool load_skill {skill_name}` | `INTERNAL` |
| Skill resource reading | `execute_tool load_skill_resource {skill_name} {resource_path}` | `INTERNAL` |

Call spans are children of their run span; the run inherits the application's
current trace parent. During a call, downstream Provider/tool instrumentation can
inherit its span. Run callbacks may execute in separate tasks, so parent selection
uses explicit live span contexts instead of cross-task context tokens.

Standard attributes include `gen_ai.operation.name`, `gen_ai.provider.name` for
inference, available request/response model names, `gen_ai.conversation.id`,
`gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.skill.name` and
`gen_ai.skill.resource.name`. Durable operation/request-event/attempt IDs remain
under `dura_agent.*` to connect observations to Event Source.

Providers can return `input_tokens`, `output_tokens`, `response_model` and
`response_id` in `ModelResponse`; these are preserved in `ReasoningEvent`.
Missing usage is `None`, not zero; reported zero is retained, negative counts are
rejected. `stop_reason` is exported as the string-array
`gen_ai.response.finish_reasons`. Unavailable response metadata is omitted.

Metrics use the pinned specification's names and recommended explicit buckets:

- `gen_ai.client.operation.duration`, `gen_ai.execute_tool.duration`,
  `gen_ai.invoke_agent.duration`: histograms in seconds matching span duration.
- `gen_ai.client.inference.usage.input_tokens` and `...output_tokens`: monotonic
  counters in `{token}`. The current Provider contract supplies aggregate usage,
  so `gen_ai.token.modality` is `unknown`, not an invented modality breakdown.
- `gen_ai.client.inference.operation.input_tokens` and `...output_tokens`:
  per-operation histograms in `{token}`, without a modality dimension.
- `gen_ai.invoke_agent.inference_calls` and `...tool_calls`: per-run call-count
  histograms, including failed calls but excluding work rejected before execution.

Metrics never label session, event, operation, tool-call, response or run IDs.
Streaming latency, cache/reasoning/modality usage breakdowns, hosted-agent creation,
workflows and provider-specific request parameters are not instrumented because
the runtime does not currently expose those boundaries or measurements.

Exceptions set span status `ERROR` and `error.type` to the qualified exception
class without its message or stack trace. Returned tool failures/uncertain results
use `tool_failed`/`tool_unknown`; blocked runs use `agent_blocked`. Caller
cancellation is not treated as an error: it ends the span with
`dura_agent.cancelled=true`. An operation timeout cancels the local invocation;
the run records `builtins.TimeoutError`. Success leaves status `UNSET`.

These durations cover **one live invocation**, including retries owned by the
Provider/tool, not an entire multi-run durable task. A run ends when it returns
waiting, reaches its operation limit, completes or fails. An input-tool invocation
ends when it creates its request; a later reply is a new local invocation correlated
by the same operation ID. No live span spans a human wait or survives a process
restart, and cache/ledger result reuse does not pretend to be a new external effect.
`restore()` emits neither GenAI spans nor token metrics.

### Separate durable-event audit signal

`OpenTelemetryObserver` alone remains an event-only observer. The extension also
registers it to observe newly committed envelopes, not replayed history.
Its `dura_agent.event.*` spans are zero-duration records at the commit timestamp,
**not** GenAI execution spans or latency measurements.

Event spans carry Session, Agent, event, causation, correlation and operation
identifiers. This preserves business correlation even after a process restart.
Observation does not keep a span open across a human wait. Trace linkage is
secondary to the durable event identifiers: causal span links reference real
contexts in a bounded in-process cache; cross-process correlation uses the
durable IDs, not fabricated span contexts.

Prompts, tool arguments/results, skill contents, human replies, descriptions and
exception contents are not exported. The skill and resource **names** used by
the standard skill refinements are the only selected skill-tool argument fields
exported as metadata; other arguments are never captured. No content-capture
option is provided. Names, finish reasons and IDs must not encode user content.
Observer failures are logged without undoing committed business state.
Telemetry is best effort, not an exactly-once audit export: a crash between
commit and observation can leave telemetry missing. The event history remains
authoritative.

## Package boundaries

```text
dura_agent/
├── core/                    # Facts, state, contracts and generic mechanisms
│   ├── events.py            # Durable facts and codec
│   ├── operations.py        # Stable operation identity and input
│   ├── interaction.py       # Human input requests and replies
│   ├── interception.py      # Interceptor protocol and decisions, not policies
│   ├── messages.py          # Model message types, not projection logic
│   ├── tools/               # Core tool mechanism, not concrete tool features
│   │   ├── contracts.py     # Tool/catalog protocols, definitions and errors
│   │   ├── function.py      # Generic FunctionTool adapter
│   │   └── registry.py      # ToolRegistry and frozen catalog snapshots
│   ├── runs.py              # Run outcomes returned to application callers
│   ├── pipeline.py          # Generic call composition
│   ├── hooks/               # Model, tool, run and event-commit hook contracts
│   ├── ports/               # Model, storage and operation execution protocols
│   └── session/             # Event-derived state
├── runtime/
│   ├── engine.py            # Lease, inbox and run orchestration
│   ├── loop.py              # Durable operation progression
│   ├── model_context.py     # Event history -> model messages
│   └── execution/           # Model/tool invocation and hook composition
├── host/                    # Scoped environment dependencies, not execution control
├── extensions/
│   ├── contracts.py         # Extension contributions
│   ├── spec.py              # Versioned configuration declarations
│   ├── registry.py          # Typed, allowlisted factory resolution
│   └── builtin/             # Bundled extensions and default factory registrations
│       ├── tools/           # Tool contributions, including both skill loaders
│       │   ├── echo.py      # Built-in echo implementation
│       │   └── skills/      # Discovery, snapshots, load_skill and load_skill_resource
│       ├── hitl/            # HITL configuration and factory
│       │   ├── approval.py  # Permission approval interceptor
│       │   └── tool.py      # Model-initiated ask_user input tool
│       ├── tool_budget/     # Budget configuration, factory and interceptor
│       ├── model_budget/    # Model-call budget scaffold; not implemented
│       ├── context_compression/ # Model context compression scaffold; not implemented
│       ├── logging/         # Structured event observation
│       └── opentelemetry/   # GenAI invocation observation and event audit telemetry
├── profiles/                # Profile models, frontmatter and loading
├── adapters/sqlite/         # Transactional storage adapter
└── composition.py           # Assemble a Runtime from environment ports and configuration
```

Dependencies point toward `core/`: it imports no Runtime, Host, extension
implementation or adapter. Extensions implement core contracts without importing
execution code. Profiles describe configuration, while extension factory
registration lives in `extensions/`. Model-message types and tool definitions
are also in core, so a model provider never imports session projection or a
concrete tool implementation. Tool contracts, `FunctionTool` and `ToolRegistry`
share the `core/tools/` package and are exported from `dura_agent.core.tools`.
`composition.py` is the wiring boundary.
Skills live in `extensions/builtin/tools/skills/` as a normal Tool capability, injected by the
built-in tool extension through `Extension.tools`. All bundled extension modules
live under `extensions/builtin/`; `extensions/` itself contains only generic
contribution contracts, declarations and registry infrastructure. Logging and
OpenTelemetry remain opt-in: logging observes event commits; OpenTelemetry also
observes call/run lifecycles. Importing the default registry does not import the
optional OpenTelemetry dependency.
None is a core/runtime dependency. Profile resource parsing stays in `profiles/`;
skill interpretation and loading stay in `extensions/builtin/tools/skills/`.
Old package paths are removed rather than forwarded through compatibility modules.

The model/tool hook points separate durable `interceptors` from local
`control_wrappers` and `observers`. Local call pipelines are not durable
suspension or retry APIs. `build_operation_handler()` accepts only
`model_call_observers`, `model_call_wrappers`, `tool_call_observers` and
`tool_call_wrappers` alongside its execution dependencies, not interceptor collections.
Composition routes each extension's contributions directly to the local executor
or durable run loop, without an intermediate hook container or stripping fields.
A tool wrapper cannot
change the call or Session handed to the terminal executor. Durable permission
approval belongs in interceptors, before these execution hooks; model-initiated
questions belong in input tools.

## Current limits

The runtime currently restores complete histories and projects complete model
context. Snapshot acceleration, context compaction,
automatic policy migration, multi-process/distributed worker scheduling and a hosted UI
are not included. The
repository includes fake model providers in tests; applications supply a real
model adapter.

## Development

```bash
uv sync
uv run pytest
uv run mypy src
uv run ruff check .
```
