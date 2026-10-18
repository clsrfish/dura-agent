# dura-agent

An event-sourced execution runtime for durable AI agents.

The event history is the source of truth for business state and causality.
OpenTelemetry observes execution; it is not the mechanism that connects or
recovers the workflow.

## Core data model

Start with three data definitions, not with adapters or extension machinery:

| Model | Canonical definition | Responsibility |
| --- | --- | --- |
| Event | `core/events.py` | Durable facts with their Session identity, causal IDs and extension artifacts |
| Session | `core/session/models.py` and `state.py` | Typed configuration and execution binding; identity and state restored from event history |
| AgentProfile | `core/profile.py` | Reusable prompt, model defaults, tools, resolved resources and extension declarations |

```text
AgentProfile ── composition ──> SessionStartedEvent(config, binding, metadata)
                                        |
                                ordered Event history
                                        |
                                        v
                              Session state projection
```

`AgentProfile`, `ResourceDocument` and `ExtensionSpec` are pure configuration
models. They do not import a file loader, extension factory or runtime.
`relative_path` is optional provenance, not required identity.
Programmatic and file-loaded profiles use the same domain validation.

```python
from dura_agent.core.model import ModelSettings
from dura_agent.core.profile import AgentProfile, ExtensionSpec

profile = AgentProfile(
    name="researcher",
    system_prompt="Be precise.",
    model=ModelSettings(name="my-model", reasoning_effort="high"),
    extensions=(ExtensionSpec(id="logging", version="1"),),
)
```

`profiles/` discovers files and resolves their references into these models.
Its `AgentDocument` and `AgentCatalog` describe loading inputs, not another
definition of an Agent. Composition determines the Session's effective configuration;
restoration uses that stored configuration and validates its bindings.
Editing a Profile does not rewrite an existing Session.

Business identity belongs to the event: every `Event` requires `session_id`
when it is constructed, before storage. Serializing the event
alone preserves its ownership. `EventEnvelope` in `core/storage.py` is a log
record containing only `event`, `event_index` and `recorded_at`; it does not
duplicate identity or expose forwarding identity properties.
The storage contract is shared by replay and observers, but is not a domain fact.
SQLite keeps identity columns for indexing and rejects mismatches between the
target stream and event payload on writes and event reads. Session projection
also rejects events from another Session. Storage never fills in or rewrites
event identity.

`session_id` uniquely identifies a continuing interaction, including its effective
configuration, event stream and run lease. Profile selection is a configuration
binding, not a second identity component. Ready-session queries return a flat
list of Session IDs.

## Execution model

```text
input -> durable inbox -> event history -> session projection -> operation
                              ^                                   |
                              |                           before interceptors
                              |                         /         |          \
                              |                      allow      reject      approve?
                              |                        |                       |
                              |               tool_call_dispatched       approval_requested
                              |                        |                       |
                              |                  tool consumer                Client
                              |                        |                       |
                              +-- inbox <-- tool_call_finished     approval_resolved --> inbox

committed tool result -> after interceptors -> operation completion -> next operation
```

- **Event** records a fact, with an event ID, causation ID, correlation ID and,
  where applicable, an operation ID.
- **Session execution state** is a disposable projection of the complete event history. It
  tracks pending model work, individual tool calls, operation attempts,
  interceptor decisions and outstanding approvals or tool dispatches.
- **Operation** is one model or tool invocation with stable identity and input.
  A model's tool-call batch becomes separately durable operations.
- **Interceptor** returns `Continue`, `Reject` or `Suspend`. It does not own
  database transactions or hold an in-memory coroutine open while awaiting a
  human.

Requested operations, passed/rejected decisions and interception failures, tool dispatches,
accepted replies, attempts and completions all appear in the event history.
Replaying history never invokes an interceptor, model, tool or telemetry adapter.
Execution resumes from the reconstructed state, not from a serialized call stack.

`Session.next_operation()` proposes one model or tool operation, or returns the
already-active operation during recovery. Runtime persists the proposal before
interception and passes an `OperationContext` to `OperationHandler`. This invocation
contains the operation, prepared model request when applicable, and run identity;
it never exposes the mutable Session projection.
The handler returns a model response event or a tool dispatch event, never an
inline tool result. Tool consumers receive committed calls and submit results
through the inbox. There is no intermediate action/batch-dispatch layer.
Tool-call batches remain in `ReasoningEvent` and are advanced one operation at a time.

The default planner follows a ReAct flow. Model adapters implement `ModelProvider`;
Python tool handlers implement `Tool[ArgumentsT]`. These interfaces do not depend on SQLite or the runtime.

## Extension contributions and core contracts

`Extension` packages implementations of core behavior contracts, grouped by
execution stage. The contribution groups are defined in `extensions/contracts.py`;
there is no separate Hooks API or core extension-point container.
Core defines phased interception, local wrapping and isolated observation
contracts. Composition collects their implementations from extensions, while
Runtime owns execution order, durable commits and recovery.

| Contribution group | Type | Examples |
| --- | --- | --- |
| Tool catalog | `Tool[ArgumentsT]`, `BoundTool`, `ToolDefinition`, `ToolCatalog` | Built-in `echo`, `load_skill`, `load_skill_resource`, `ask_user`, application tools |
| `model_call` | `CallContributions[ReasoningEvent]` | Before/after interceptors, wrappers, GenAI observation |
| `tool_call` | `CallContributions[ToolCallFinishedEvent]` | Permission approval, budget checks/settlement, wrappers, GenAI observation |
| `run` | Tuple of `RunObserver` | Run lifecycle observers, GenAI agent observation |
| `event_commit` | Tuple of `EventObserver` | Post-commit logging, OpenTelemetry, custom metrics |

Model and tool calls share one generic contribution type exposing `interceptors`, `control_wrappers`
and `observers`. Runtime selects
the contributions from the persisted operation kind; a
tool interceptor is never called for a model operation, and vice versa.
For model operations, the request is projected from history through the persisted
`OperationRequestedEvent`, together with Session settings and the bound tool catalog.
Only after interception passes does the local call pipeline run: observers enclose control wrappers
and the terminal provider/tool. Rejection and suspension do not enter that
execution pipeline. Contributions retain extension declaration order.
Control wrappers use `CallContext` from `core.execution`, exposing detached
`operation`, `session_id` and `model_request` values, not a Session or lease owner.
Each invocation concerns one operation; tool contexts have no batch index or size.
Wrappers cannot change invocation inputs passed to the terminal executor.
Model and tool handler/result types remain distinct. Model-proposed `ToolCall`
values become Operations in the session projection; internal tool execution and
ledger claims consume that Operation directly, without converting it back.
After-call interceptors propose durable completion artifacts; they are execution controls, not
best-effort observers. Call observers receive `CallObservationContext` and detached
results, not the live Session or the result that will be committed.

`run` and `event_commit` are direct observer tuples, without additional containers; they cannot reject or suspend
work. Event commits themselves remain kernel operations; event observers run
after a successful commit and cannot undo it. Persisted `hook` fields still
identify execution stages. Interceptor phase selection participates in the
Session binding list alongside interceptor identity, version and configuration.
`InterceptorContext` is the union of `BeforeInterception` and `AfterInterception`.
Before contexts carry pending requests and replies; a reply requires its original
request and persisted receipt time. After contexts require an executed result.
Both phases still use the same `Interceptor.intercept()` method.

```python
from dura_agent.extensions import CallContributions, Extension

extension = Extension(
    id="application",
    version="1",
    model_call=CallContributions(interceptors=(model_policy,)),
    tool_call=CallContributions(
        interceptors=(tool_policy,),
        control_wrappers=(tool_wrapper,),
    ),
    run=(run_observer,),
    event_commit=(event_observer,),
)
```

An interceptor implements one `intercept(context)` method and declares
`phases = ("before",)`, `("after",)`, or `("before", "after")`.
The same object can check/reserve a budget before a call and settle reported usage
after it; no separate finalizer interface or registration is needed.
Both phases run in extension declaration order (not reverse stack order).
`before` returns `Continue`, `Reject`, or `Suspend`; `after` receives `context.result`
and may only return `Continue`, optionally with artifacts. It cannot undo execution,
change its result, or request retroactive approval.

For example, this illustrative usage-recording interceptor uses the same contract
for both phases; it is not the built-in model-budget implementation:

```python
from typing import ClassVar
from dura_agent.core.events import ExtensionArtifact, ReasoningEvent
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext

class UsagePolicy:
    id = "usage"
    version = "1"
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

    @property
    def binding(self):
        return {}

    async def intercept(self, context: InterceptorContext) -> Continue:
        if context.phase == "before":
            return Continue()
        if not isinstance(context.result, ReasoningEvent):
            raise TypeError("usage policy requires a model result")
        return Continue(artifacts=(
            ExtensionArtifact(name="usage", value={
                "input_tokens": context.result.input_tokens,
                "output_tokens": context.result.output_tokens,
            }),
        ))
```

Local wrappers still represent around-call execution; observers still use detached
data and isolated failure/timeout handling. These are not durable continuation
APIs: merging their execution guarantees would let telemetry failures block work
or let best-effort callbacks silently bypass policy.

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
`BoundTool` pins each implementation's definition and argument model when it is bound;
invocation rejects subsequent definition or argument-model changes.
Tool authors must still version behavioral changes;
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
Interceptors expose their own `id`, `version` and JSON
`binding`, so programmatic configuration changes also invalidate recovery.

Event commits, lease fencing and replay are fixed kernel responsibilities, not
optional extension points. Composition accepts one feature assembly parameter:
`extensions`. Each `Extension` contributes `tools`, `model_call`, `tool_call`,
`run` and/or `event_commit`; the runtime receives resolved contracts rather
than registry or Profile configuration.

Built-in and third-party tools use the same contribution path:

```python
from dura_agent.composition import create_runtime
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension

runtime = create_runtime(
    store=environment.store,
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

`RuntimeStore` in `core/storage.py` is one atomic persistence boundary for
Session records, event history, inbox transitions and run leases. It is not
a repository per entity, and it does not choose when work runs. Runtime
acquires, renews and releases leases; the store validates ownership and expiry
in the same transaction as protected writes, preventing stale workers from
committing. Splitting lease checks from writes would lose that guarantee.
`ToolExecutionStore` is the separate contract for durable tool claims/results;
the SQLite adapter implements both contracts against the same database.

Session creation atomically commits `SessionStartedEvent(config, binding, metadata)`
as event zero and initializes query projections. Runtime supplies that business fact;
SQLite does not synthesize it during inbox promotion. Repeated creation returns the
original fact, and observers are notified only when the supplied event was committed.
The Session table's configuration and binding are query projections, not another
source of business truth. `AgentSession.from_history()` reconstructs a Session from
events alone; Runtime also rejects a query record that disagrees with its creation fact.
Inbox promotion and event append are transactional; appends also check the expected
event index and current run lease. No broker is required.
This unpublished project defines one current schema, using `session_id` as the
sole Session key. There is no database version history or migration machinery.
Initialization creates an empty database and reopens a current database
idempotently; it checks required tables, the non-null execution owner and projection
completeness. Development databases from a different code layout should be recreated
explicitly by the application, not adapted or deleted by the library.

SQLite maintains a disposable `scheduling_projection` alongside events and inbox
entries in the same transaction. It indexes ready times and retains only the
state needed to schedule work or validate the current waiting request. The
`SessionProgress` reducer in `core/session/state.py` owns these transitions and is
also used by full Session replay; the adapter only persists and indexes its output. Ready
polling filters bindings/leases before the SQL limit and does not restore completed
histories. Reply submission validates and deduplicates against this projection
inside the store transaction, without a runtime history replay.

`await store.rebuild_scheduling_projection()` explicitly rebuilds the projection
from events and pending inbox entries, without touching the tool ledger. Initialization
rejects missing or incomplete projections instead of silently rebuilding them.
Rebuild is a maintenance operation that blocks writers; full Session restoration
remains event-based.

Every tool call is committed before any consumer handles it. Results from all
consumers enter the same inbox and are promoted into the same event history.
A registered Python handler uses a ledger keyed by Session + tool-call ID to
recover its effects; a Client or worker owns its execution deduplication.
Ledger claims are a discriminated union: `ToolCallClaimed`, `ToolCallUncertain`,
or `ToolCallCompleted`. Only a completed claim carries an outcome and result,
and both fields are required.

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

Call/run observation uses a separate cooperative callback deadline (at most five
seconds). Call observation pauses the business deadline while notifying observers;
slow or failed observation cannot turn a returned business result into a failed
operation. Actual caller cancellation and lease loss still propagate. Call
observers receive a detached `CallObservationContext`, with IDs and operation
metadata but no live Session; every callback receives its own copied data/result.
Callbacks execute in the invocation task to preserve OTel context scopes. An
observer that fails or times out receives bounded cancellation cleanup.
Synchronous exporters must use nonblocking/batch export: asyncio cannot preempt a
blocked event loop or a callback that indefinitely suppresses cancellation.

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

`run_ready(limit=...)` discovers and processes a bounded batch of runnable
sessions. An application worker can call it on startup and after incoming input; the
library does not start a background service implicitly. Discovery is currently
based on event replay and pending inbox data, not a separate authoritative
workflow state table.
Each result is a `SessionRunSuccess` with `session_id` and `outcome`,
or a `SessionRunFailure` with `session_id`, `error_type` and `error`.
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
`host/` defines an `Environment` containing storage and model dependencies, a `Host`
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
It yields dependencies, not a Runtime. Resources supplied from outside the factory remain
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
            store=store,
            tool_executions=store,
            provider=provider,
        )

host = InProcessHost(resources)
async with host.environment() as environment:
    runtime = create_runtime_for_profile(
        store=environment.store,
        tool_executions=environment.tool_executions,
        provider=environment.provider,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="s", content="Hello", event_id="request-1"
    )
    outcome = await runtime.run(session_id="s")
    history = await runtime.history(session_id="s")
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

### Session configuration, binding and metadata

Each Session's creation event carries `AgentSessionConfig`, `SessionBinding` and
application `metadata` as separate fields. `SessionBinding` records the Profile
name/configuration when applicable, effective tool definitions, interceptor bindings,
and execution-contributing extension versions/configuration. The registry records
validated extension configuration; programmatic factories should set `Extension.config`
for behavior-affecting configuration not already expressed by their contributions.
Observation-only extensions do not constrain recovery.

Worker selection and restoration use the same exact canonical JSON binding comparison;
there are no reserved metadata keys or layered Profile/execution fingerprints.
Skill content versions live in tool bindings rather than a second metadata snapshot.
Run IDs, lease owners and per-run history boundaries stay in runtime contexts,
not the replayable Session.

`ModelSettings` is the shared schema for Session configuration,
Profile frontmatter and model requests:

```python
from dura_agent.core.model import ModelSettings
from dura_agent.core.session import AgentSessionConfig

await runtime.create_session(
    session_id="s",
    config=AgentSessionConfig(
        max_operations_per_run=32,
        model=ModelSettings(
            name="my-reasoning-deployment",
            provider="azure.ai.openai",
            reasoning_effort="high",
            context_window_tokens=128000,
        ),
    ),
    metadata={"title": "Research", "project": "example"},
)
```

Use the actual model/deployment name and supported settings for your Provider.
`model` is optional; when supplied, `name` is required. Provider identity, reasoning
effort and context window may remain unknown (`None`). Reasoning effort is a
nonblank string rather than a provider-specific enum; the context window must be
a positive integer, not a boolean or numeric string.

Configuration is fixed at creation. Restoration retains the stored values even
if programmatic runtime defaults change. Existing Sessions cannot be re-created
with different configuration. Profile-bound Sessions use the Profile's config
and do not accept per-session overrides; model settings participate in the typed
Session binding.

`ModelProvider.complete(request: ModelRequest)` receives the projected messages,
tools and Session model settings together. A concrete Provider must honor the
requested selection/reasoning settings or explicitly reject unsupported values;
the runtime does not provide model routing. Before/after interceptors see the
same settings. Interceptors cannot change messages, settings or the bound tool catalog.
The durable interception fingerprint includes
configured model settings, so approval and recovery refer to the same input.

`context_window_tokens` describes the configured context capacity available to
policy extensions. It is not a maximum-output-token parameter and
does not itself implement token counting, truncation, compression or budget checks.
The compression and model-budget extensions remain scaffolds. Provider-reported
actual response model identity is recorded separately in `ReasoningEvent`.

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

## Model request projection and extension artifacts

The model path is: commit operation → history projection → before interceptors →
Provider pipeline → after interceptors → commit result/artifacts. `ModelRequest` holds
typed messages, the bound tool catalog and Session `ModelSettings`. Incomplete
tool-call/result pairs are rejected. There is no standalone preparation stage,
request-preparation event or persisted complete-request payload.

The existing `OperationRequestedEvent` fixes the inclusive history boundary.
For each attempt, including after resume, the runtime constructs one request from that
history prefix, persisted Session configuration and the bound tool catalog.
Interceptors inspect a detached `context.model_request`; mutations are rejected,
and passed decisions bind its fingerprint. Waiting replies and later inbox/history
events cannot change the approved operation's input; they remain available to
subsequent operations. The same prepared request flows through before interception,
the operation handler and after interception; the handler does not project it again.
Provider execution pins a detached in-memory request before
entering wrappers and observers, so their changes cannot alter the actual call input.
After-call interceptors receive the same projected request.

Extensions propose `ExtensionArtifact(name, schema_version, value,
covers_through_event_index=...)`. The kernel assigns source identity/version,
operation, hook/phase and causal IDs in `ExtensionArtifactRecordedEvent`.
Coverage cannot point into future history. These artifacts are business facts in
Event Source, never an extension-owned parallel store or fabricated chat message.
They are replayed into `session.artifacts` and supplied as detached snapshots to
both phases of the interception context.

One interceptor return contract proposes artifacts in two phases:

- Before: `Continue`, `Reject`, or `Suspend` with `artifacts` are committed atomically with
  the interception decision or input request.
- After: `Continue(artifacts=...)` is committed with the call
  result and operation completion. The context includes actual reported usage,
  projected model input when applicable, and previous artifacts.

For example, a future compressor can persist a summary and covered event position;
a future budget interceptor can propose a reservation before execution and
settlement using `context.result.input_tokens`. The built-in algorithms remain
unimplemented. These callbacks do not receive a store or append capability and
must not perform external side effects: a crash before commit can rerun them.
An after-call interceptor failure blocks the operation. An uncommitted model result is
preserved in `OperationCompletedEvent.details.uncommitted_result` for reconciliation.
Every tool result is committed before settlement, referenced by
`details.committed_result_id`, and cannot be replaced during reconciliation.
Pending calls and rejected operations do not invoke after-call interceptors.
Completed operations do not repeat either phase on replay.

## Context compression scaffold

`extensions/builtin/context_compression/` contains `ContextCompressionConfig`,
`ContextCompressionInterceptor` and `context_compression_extension()`. The default
registry recognizes `context_compression@1` with empty configuration; registration
does not enable it. The factory contributes a placeholder to `model_call.interceptors`,
not a tool hook or a generic request-transforming abstraction.

Compression strategies, thresholds and request transformation are **not implemented**.
Durable before/after interception artifacts are available, but they do not themselves
compress or change the request. The scaffold neither rewrites
Session nor deletes event history; Event Source remains authoritative. No
configuration fields are accepted yet. If explicitly enabled, it raises
`NotImplementedError` before calling the Provider. Runtime records a
failure (`InterceptionFailedEvent`) and blocks
the operation instead of pretending compression succeeded.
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
The policy can inspect the actual projected request, and the same interception
contract supports future reservation and settlement without changing Event Source.

## Permissions and human input

The built-in `hitl` extension contributes two independent capabilities:

- **Approval:** `ApprovalInterceptor` is registered at `tool_call.interceptors`;
  it checks a persisted tool operation and can allow,
  reject or suspend it for permission. Denial prevents tool execution.
- **Input:** the model calls `ask_user` with a prompt and optional response JSON
  Schema. This is a tool, not an interceptor matching arbitrary operation names.

The two event flows have distinct domain contracts:

- `ApprovalRequestedEvent → ApprovalResolvedEvent`: the Client displays the
  approval and submits `ApprovalResponse(approved=True | False)` through
  `submit_approval()`. The interceptor then allows or rejects the original
  operation; an approval is not a tool result.
- `ToolCallDispatchedEvent → ToolCallFinishedEvent`: for `tool_name="ask_user"`,
  the Client renders `request.arguments` as a question and submits the answer
  through `submit_tool_result()`. The answer is that tool call's result and enters
  model context as a tool message. Core has no question/answer event or input-tool
  mode: every tool uses exactly the same tool events and submission API.

Both return `waiting` without holding a coroutine or run lease open.
The store atomically checks the pending request, result type, actor and deadline;
tool answers also validate against the requested JSON Schema. It deduplicates
replies and stamps their receipt time. After restart, a committed tool result
resumes after-interceptor settlement without preparing another dispatch or
writing a second result. If settlement fails, explicit reconciliation must
preserve the committed result.

The application authenticates the respondent. `actor_id` is a trusted application
assertion, not authentication.
Do not expose it as an unrestricted, client-selected identity.

The interceptor's identity, implementation version and configuration binding
are pinned to the Session. Decisions refer to the exact operation fingerprint.
Control interceptors cannot mutate the operation or replace approved arguments.
Changing the policy configuration requires an explicit new Session.
Expired approval requests produce `ApprovalExpiredEvent`; expired tool dispatches
produce a failed `ToolCallFinishedEvent`. A worker records expiry when
it next processes the request. Replies accepted before the deadline remain valid even when
processed or retried later. Reply promotion and expiration share a transaction:
an already accepted reply wins, and a reply delayed until after expiration or
closure is rejected rather than silently orphaned. Caller-supplied receipt times
cannot bypass the deadline.

Approval responses are control data, not chat messages. `ask_user` responses
are tool results, not additional user messages. Neither silently rewrites
approved tool arguments. Approval rules can also apply to `ask_user`: the
approval must pass before the tool can publish its question.

The built-in `hitl` extension owns its configuration, approval interceptor,
`ask_user` tool and factory in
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
at `model_call.interceptors` or `tool_call.interceptors`. `Suspend` carries an
`ApprovalRequest`; asking questions belongs to the `ask_user` tool and its Client executor.
Multiple interceptors at a point run in declared order, and completed decisions
are not re-executed after a restart.

```python
from dura_agent.core.approval import ApprovalResponse
from dura_agent.core.events import ApprovalRequestedEvent, ToolCallDispatchedEvent

outcome = await runtime.run(session_id="s")
history = await runtime.history(session_id="s")
request = next(
    entry.event for entry in reversed(history)
    if isinstance(entry.event, (ApprovalRequestedEvent, ToolCallDispatchedEvent))
)
# The application authenticates this actor and collects the answer.
if isinstance(request, ApprovalRequestedEvent):
    await runtime.submit_approval(
        session_id="s",
        response=ApprovalResponse(
            request_id=request.request.request_id,
            actor_id="operator",
            approved=True,
        ),
    )
else:
    # This example expects ask_user; other tool names route to their own executors.
    assert request.tool_name == "ask_user"
    await runtime.submit_tool_result(
        session_id="s",
        tool_call_id=request.tool_call_id,
        request_id=request.request.request_id,
        actor_id="operator",
        result="east",
    )
from dura_agent.core.session.models import SessionRunFailure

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

Profiles declare prompts, model settings, enabled tools, skills and versioned extension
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
model:
  name: my-reasoning-deployment
  provider: azure.ai.openai
  reasoning_effort: high
  context_window_tokens: 128000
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
Effective tool definitions are part of `SessionBinding`.
Tool authors must bump `ToolDefinition.version` when implementation semantics
change; function code is not introspected or hashed.

### Typed tool arguments

`Tool[ArgumentsT]` declares an `arguments_type: type[ArgumentsT]` and an
`invoke(arguments: ArgumentsT)` method, where `ArgumentsT` is a Pydantic model.
The argument model is the source of the tool's input schema and validation.
`BoundTool.from_tool()` registers this typed implementation as a consumer handler.
It never runs during call preparation. Handlers return JSON, which becomes the
tool result; there is no execution-mode field on `ToolDefinition`.
`FunctionTool` generates `ToolDefinition.input_schema` from that model and
adapts a synchronous or asynchronous typed function:

```python
from pydantic import BaseModel, ConfigDict
from dura_agent.core.tools import BoundTool, FunctionTool
from dura_agent.extensions import Extension

class AddArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    left: int
    right: int

def add(arguments: AddArguments) -> int:
    return arguments.left + arguments.right

extension = Extension(
    id="arithmetic",
    version="1",
    tools=(
        BoundTool.from_tool(FunctionTool(
            name="add",
            description="Add two integers.",
            arguments_type=AddArguments,
            function=add,
        )),
    ),
)
```

`BoundTool` is the JSON registration boundary used by `Extension.tools` and the
heterogeneous `ToolCatalog`. It binds each parameter model to its typed
implementation, without erasing the connection with `Any`. It checks schema
consistency, keeps a detached definition and validates JSON before calling the tool.
Validation uses Pydantic's strict JSON mode: numeric strings are not coerced into
integers, while JSON representations of enums, dates and tuples are supported.
Unknown-field handling, defaults, aliases and field constraints come from the
model; use `extra="forbid"` to reject undeclared fields.
Invalid arguments become `ToolExecutionError` and a durable failed tool result,
not an executed side effect or a pending call. Validation rejects delivery before
any handler consumes the call, just as a rejected approval prevents delivery.

`ToolCall.arguments` and `Operation.arguments` remain JSON in Event Source.
Validation receives a detached JSON representation, so defaults and validators
cannot mutate the original event arguments. Typed instances exist only during
the invocation; no Python model class or instance is persisted.
For class-based tools, expose the parameter class through `arguments_type`,
generate `definition.input_schema` with its `model_json_schema()`, and contribute
`BoundTool.from_tool(your_tool)` through the same path.

### One tool-call protocol

Every tool uses `ToolCallDispatchedEvent → consumer → ToolCallFinishedEvent`.
Runtime first persists the dispatch after before-interceptors allow it. Only then
can a handler consume it. A Python handler registered through `BoundTool.from_tool()`
is delivered the committed call in the same process. A Client or worker reads the
same event and submits the same result protocol. This is wiring, not a tool category.

`BoundTool(definition=..., arguments_type=..., handler=..., prepare=...)`
registers the schema, an optional Python handler, and an optional pure preparer.
Omitting `handler` means the process has no handler for that tool, so the call waits
for another consumer; it does not select a different runtime path. Preparation
defaults to the original arguments. A custom preparer returns `ToolDispatch` with
delivery arguments, a successful `result_schema`, actor restrictions and a deadline.
It cannot execute the tool or perform side effects, and may run again if interrupted
before persistence. All tools publish the same dispatch event.

`ask_user` registers its argument schema and preparer in the HITL extension.
The Client interprets its question arguments and submits the user's answer as the
tool result. Core does not understand prompts, questions or answers.

All consumers submit results into the durable inbox. A worker/Client uses
`submit_tool_result()` with the same Session, call and request IDs. The registered
Python consumer uses the same store receipt contract after executing its handler;
it cannot pass an uncommitted result back to the loop. Schema, actor, expiry and
duplicate checks are atomic for every consumer. Pass `outcome="failed"` for errors
or `outcome="unknown"` when effects are uncertain. Only a successful result must
match the result schema; all payloads must be JSON. Applications authenticate
consumers before setting `actor_id`.

Consumers must deduplicate delivery before performing side effects. The Python
consumer uses `tool_executions` to reuse completed results and refuse uncertain
re-execution; other consumers implement the same responsibility in their own systems.
An unknown result blocks for explicit reconciliation and never enters model context.
A deadline closes the wait, not the consumer process, and cannot prove that an
effect did not occur. Core never automatically redispatches a timed-out call.

Tool-call wrappers and lifecycle observers wrap a registered handler's consumption
of an already-committed call. Client/worker processing is observed through its
committed events, not a fabricated Python invocation. After-interceptors settle
every committed tool result through the same path.

Worker discovery uses the disposable scheduling index to find outstanding calls
its registered consumers can handle, even when no result is queued yet. Process
registration is not saved as a tool execution mode. Calls handled by a Client do
not keep that worker polling them; a result or deadline makes them runnable again.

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

The adapter contributes observers to model, tool, run and event-commit stages.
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
global SDK setup do not belong in Profile data. `provider_name` is required as the
fallback provider identity; use the standard spelling when applicable (e.g.
`azure.ai.openai`, `anthropic`, `openai`). The projected request's
`model.provider` and `model.name` take precedence over the corresponding telemetry
labels, so different Sessions report their own selections. `request_model` is an
optional fallback for a Provider-selected default: omit it when unknown or dynamic,
rather than reporting a placeholder. These telemetry labels do not configure or
select the model.

`model_operation` accepts `chat` (default), `generate_content`, or `text_completion`.
`agent_name` optionally overrides the Profile name. Configured reasoning effort
and context window are span-only custom attributes
`dura_agent.model.reasoning_effort` and `dura_agent.model.context_window_tokens`;
the context window is never reported as `gen_ai.request.max_tokens`.
Exported names are operational metadata and must not contain secrets.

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
waiting, reaches its operation limit, completes or fails. Tool execution spans
cover a registered consumer's live handling of a committed call, not dispatch
preparation or a Client waiting for an answer. No live span spans a human wait or survives a process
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
│   ├── events.py            # Owned durable facts, artifacts and codec
│   ├── profile.py           # AgentProfile, resources and extension configuration
│   ├── model.py             # Model settings, messages, request/response and Provider
│   ├── operations.py        # Stable operation identity and input
│   ├── approval.py          # Interceptor approval requests and decisions
│   ├── _validation.py       # Shared schema, actor and receipt validation
│   ├── execution.py         # Operation handler, interceptors and call pipelines
│   ├── storage.py           # EventEnvelope log record, RuntimeStore and tool ledger contracts
│   ├── _async.py            # Private task cleanup helpers, not a domain concept
│   ├── tools/               # Core tool mechanism, not concrete tool features
│   │   ├── contracts.py     # Tool/catalog protocols, dispatch, definitions and errors
│   │   ├── function.py      # Generic FunctionTool adapter
│   │   └── registry.py      # ToolRegistry and frozen catalog snapshots
│   └── session/
│       ├── models.py        # Persisted Session config/record and run outcomes
│       └── state.py         # Session and Operation state projected from events
├── runtime/
│   ├── engine.py            # Lease, inbox and run orchestration
│   ├── loop.py              # Durable operation progression
│   ├── model_context.py     # Event history -> model messages
│   ├── observation.py       # Detached observation and independent callback deadlines
│   └── execution/           # Model/tool invocation and pipeline composition
├── host/                    # Scoped environment dependencies, not execution control
├── extensions/
│   ├── contracts.py         # Extension and its typed contribution groups
│   ├── registry.py          # Typed, allowlisted factory resolution
│   └── builtin/             # Bundled extensions and default factory registrations
│       ├── tools/           # Tool contributions, including both skill loaders
│       │   ├── echo.py      # Built-in echo implementation
│       │   └── skills/      # Discovery, snapshots, load_skill and load_skill_resource
│       ├── hitl/            # HITL configuration and factory
│       │   ├── approval.py  # Permission approval interceptor
│       │   └── tool.py      # ask_user arguments and Client execution dispatch
│       ├── tool_budget/     # Budget configuration, factory and interceptor
│       ├── model_budget/    # Model-call budget scaffold; not implemented
│       ├── context_compression/ # Model interceptor scaffold; no compression algorithm
│       ├── logging/         # Structured event observation
│       └── opentelemetry/   # GenAI invocation observation and event audit telemetry
├── profiles/                # File discovery, frontmatter parsing and resolution
│   ├── documents.py         # File-backed AgentDocument and AgentCatalog
│   ├── frontmatter.py       # Markdown/YAML parsing
│   └── loader.py            # Resolve files into core.profile.AgentProfile
├── adapters/sqlite/         # Transactional storage adapter
└── composition.py           # Assemble a Runtime from dependencies and configuration
```

Dependencies point toward `core/`: it imports no Runtime, Host, extension
implementation or adapter. Extensions implement core contracts without importing
execution code. `core/profile.py` describes configuration, while extension factory
registration lives in `extensions/`. Model-message types and tool definitions
are also in core, so a model provider never imports session projection or a
concrete tool implementation. Tool contracts, `FunctionTool` and `ToolRegistry`
share the `core/tools/` package and are exported from `dura_agent.core.tools`.
`composition.py` is the wiring boundary.
Skills live in `extensions/builtin/tools/skills/` as a normal Tool capability, injected by the
built-in tool extension through `Extension.tools`. All bundled extension modules
live under `extensions/builtin/`; `extensions/` itself contains only generic
contribution contracts and registry infrastructure. Logging and
OpenTelemetry remain opt-in: logging observes event commits; OpenTelemetry also
observes call/run lifecycles. Importing the default registry does not import the
optional OpenTelemetry dependency.
None is a core/runtime dependency. Profile resource parsing stays in `profiles/`;
skill interpretation and loading stay in `extensions/builtin/tools/skills/`.

The shared call contribution type separates durable before/after `interceptors`
from local `control_wrappers` and best-effort `observers`.
Local call pipelines are not durable
suspension or retry APIs. `build_operation_handler()` accepts only
`model_call_observers`, `model_call_wrappers`, `tool_call_observers` and
`tool_call_wrappers` alongside its execution dependencies, not interceptor collections.
Composition routes each extension's contributions directly to the local executor
or durable run loop, without a runtime extension container or stripping fields.
A tool wrapper cannot
change the invocation inputs handed to the terminal executor. Durable permission
approval belongs in interceptors, before the local call pipeline; model-initiated
questions belong in tools such as `ask_user`, executed by the Client.

## Current limits

Actual Session restoration still reads complete histories, and default model
request projection uses the operation's history prefix. Scheduling and reply validation no longer
do that replay. General Session checkpoint acceleration, compression algorithms,
multi-process/distributed worker scheduling and a hosted UI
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
