# dura-agent

An event-sourced execution runtime for durable AI agents.

The event history is the source of truth for business state and causality.
OpenTelemetry observes execution; it is not the mechanism that connects or
recovers the workflow.

## Core data model

The domain definitions are independent of adapters and extension assembly:

| Model | Canonical definition | Responsibility |
| --- | --- | --- |
| Event | `core/session/events.py` | Durable facts with Session identity, causal IDs and extension-owned payloads |
| Session | `core/session/models.py`, `agent_session.py` | Configuration, checked event transitions and on-demand call/dependency queries |
| Call | `core/session/call.py` | Event-backed call identity, lifecycle rules, prerequisites and results |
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
from dura_agent.core.profile import AgentProfile, ExtensionSpec
from dura_agent.core.session.models import ModelSettings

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
alone preserves its ownership. `EventEnvelope` in `runtime/storage.py` is a log
record containing only `event`, `event_index` and `recorded_at`; it does not
duplicate identity or expose forwarding identity properties.
Runtime checks log positions and unwraps these records before passing ordered
events to `AgentSession`. Post-commit pipelines and `Runtime.history()` retain the
envelopes for logging and observation; the domain Session does not import storage.
SQLite keeps identity columns for indexing and rejects mismatches between the
target stream and event payload on writes and event reads. Session projection
also rejects events from another Session. Storage never fills in or rewrites
event identity.

`DurableEvent` contains only the shared fields:

| Field | Meaning |
|---|---|
| `session_id` | The owning Session and event stream |
| `event_id` | This fact's identity |
| `causation_id` | The event that directly caused this fact, when applicable |
| `correlation_id` | The originating interaction, shared across its operations and children |
| `dependencies` | Prerequisite event IDs; all must finish before processing continues |

Session creation and user messages have no `operation_id`. Call lifecycle,
model-result and extension events require a nonempty `operation_id` at construction.
Request events store it directly as `operation_id`; tool dispatch
and result events derive it from `tool_call_id`. These event types expose an
`operation_id` property for projections, without serializing or accepting a second
copy of the same ID. A model result must identify its operation when created;
Runtime rejects mismatches instead of attaching an ID afterward.

The base event has no `schema_version`: this unpublished project defines only the
current schema. Extension `data_version` and implementation versions still identify
the payload protocols and bindings that their consumers actually interpret.

`session_id` uniquely identifies a continuing interaction, including its effective
configuration, event stream and run lease. Profile selection is a configuration
binding, not a second identity component. Ready-session queries return a flat
list of Session IDs.

## Execution model

```text
input -> durable inbox -> event history -> session projection -> operation
    before interceptors -> Continue -> next interceptor
                        -> Reject   -> failed operation
                        -> Wait     -> persist dependency, stop this pass

    terminal execution interceptor:
        pending children -> wait for their Finished result
        no pending work  -> execute the operation

tool:  dispatch -> consumer -> durable result inbox -> remaining interceptors
model: provider             -> durable result inbox -> remaining interceptors

atomic commit: extension facts + ModelCallFinishedEvent / ToolCallFinishedEvent
               + acknowledge the inbox result
    root: next model/tool operation
    child: projection makes the waiting parent runnable
```

The event stream uses concrete call types:

| Fact | Model call | Tool call |
|---|---|---|
| Requested | `ModelCallRequestedEvent` | `ToolCallRequestedEvent` |
| Waiting on a dependency | `ModelCallAwaitingEvent` | `ToolCallAwaitingEvent` |
| Delivered to a consumer | Direct Provider invocation | `ToolCallDispatchedEvent` |
| Final result | `ModelCallFinishedEvent` | `ToolCallFinishedEvent` |

`Finished` ends the call, including definitive failure or refusal. There is no
separate completion, reconciliation or parent-resumption event. Each concrete
event directly inherits `DurableEvent`. The `Call*` unions are type categories,
not additional event variants.
Construction and replay reject events from the wrong call family.

The normal paths are `ModelCallRequested → ModelCallFinished` and
`ToolCallRequested → ToolCallDispatched → ToolCallFinished`. `Awaiting` records
dependencies when the call cannot continue. To require application confirmation,
Runtime records an `Awaiting` event whose `dependencies` contains its own call
request's event ID and whose `error` explains the failure. Blocking is a projection
of that wait; no separate dependency type is stored.

`ModelCallFinishedEvent` defines model output directly: `content`, `tool_calls`,
stop reason, token usage and response identity. Providers return this event as a
candidate; only Runtime commitment makes it a historical fact. Success requires
content (which may be empty), and failure requires an error without model output.
Policy refusals use the ordinary failed result: the model's `error`
or the tool's failure payload contains the reason, without a separate rejection field.

- **Event** records a fact, with an event ID, causation ID, correlation ID and,
  where applicable, an operation ID.
- **Session** retains only its ordered event history. Configuration, event lookups,
  extension events, calls, waits, outcomes and scheduling decisions are computed
  on demand. Queries may build temporary projections, but Session keeps no indexes
  or derived-state caches between calls. This favors a simple source of truth over
  avoiding repeated history scans.
- **Call request** is a `ModelCallRequestedEvent` or `ToolCallRequestedEvent`
  with its own stable `operation_id` and input. Model requests carry an optional
  child `prompt`; tool requests carry `name` and JSON `arguments`. There is no
  nested operation object, duplicate kind field or placeholder model name.
  Interceptors and execution steps can also propose these events as child calls.
- **Call** identifies a committed request and answers lifecycle questions from
  event facts. It validates dispatches, waits and results without storing separate
  status, result or child-state fields. Session owns call identities and cross-call
  dependency rules; Call owns the invariants of one call.
  `dependency_wait` identifies the fact whose prerequisites prevent progress;
  `pending_dispatch` identifies a dispatched tool still awaiting a result.
- **Interceptor** reads event-derived state and returns `Continue`, `Reject` or
  `Wait`. Any decision can include extension events; `Continue` and `Wait` can also
  request children. Runtime commits proposed facts with any dependency wait or failed result.
  `Continue` only advances the current pass; it does not generate an event.

Requests, waits, tool dispatches and final outcomes appear in the event history.
Accepted execution replies remain in the durable inbox until the chain succeeds.
Interceptors have no separate lifecycle events.
Replaying history never invokes an interceptor, model, tool or telemetry adapter.
Execution resumes by locating an unfinished root call and following its unresolved
call dependencies. A completed prerequisite is skipped; an unanswered extension
request or final-confirmation wait keeps the corresponding call waiting.
There is no Session-side scheduler, reconstructed suspended stack or retained
projection. Temporary call views are discarded after each query.

`Session.next_call()` proposes one concrete call request event, or returns the
already-active request during recovery. Runtime persists the proposal before
interception and passes a `CallContext` to `OperationHandler`. This invocation
contains that request as `operation`, prepared model input when applicable, and run identity;
it never exposes the mutable Session projection.
The handler returns a model response event or a tool dispatch event, never an
inline tool result. Tool consumers receive committed calls and submit results
through the inbox. There is no intermediate action/batch-dispatch layer.
Tool-call batches remain in `ModelCallFinishedEvent` and are advanced one operation at a time.

The default planner follows a ReAct flow. Model adapters implement `ModelProvider`;
Python tool handlers implement `Tool[ArgumentsT]`. Their interfaces live in
application contract modules and do not import SQLite or the execution engine.

## Extension contributions and core contracts

`Extension` packages implementations of core behavior contracts, grouped by
execution stage. The contribution groups are defined in `extensions/contracts.py`;
there is no separate Hooks API or core extension-point container.
`runtime/pipeline.py` defines `PipelineHandler`, `PipelineWrapper` and
`compose_pipeline()` without importing agent domain models. Every wrapper uses
`async wrapper(context, call_next)`. Composition collects extensions; Runtime
uses this same pipeline primitive for calls, runs, committed events and the
adapters that persist proposed facts and operation transitions.

| Contribution group | Type | Examples |
| --- | --- | --- |
| Tool catalog | `Tool[ArgumentsT]`, `BoundTool`, `ToolDefinition`, `ToolCatalog` | Built-in `echo`, `load_skill`, `load_skill_resource`, `ask_user`, application tools |
| `model_call` | `CallContributions[ModelCallFinishedEvent]` | Before/after interceptors, call wrappers, GenAI telemetry |
| `tool_call` | `CallContributions[ToolCallFinishedEvent]` | Permission approval, budget checks/settlement, call wrappers |
| `run` | Tuple of `PipelineWrapper[RunContext, None]` | Run instrumentation and GenAI agent spans |
| `event_commit` | Tuple of `PipelineWrapper[EventEnvelope, None]` | Post-commit logging, OpenTelemetry, custom metrics |

Model and tool calls share `CallContributions`, with `interceptors` and `wrappers`.
Runtime selects contributions from the concrete request event type; a
tool interceptor is never called for a model operation, and vice versa.
For model operations, the request is projected from history through the persisted
`ModelCallRequestedEvent`, together with Session settings and the bound tool catalog.
Only after interception passes does the call pipeline run. Rejection and waiting
do not enter execution. Wrappers retain extension declaration order, with the
first wrapper outermost. Instrumentation and execution controls use that same list;
place telemetry outside a retry wrapper to measure the whole logical call.

Call wrappers receive `CallContext` from `runtime.contracts`: detached `operation`,
`session_id`, `model_request`, and runtime metadata (`run_id`, `event_id`,
`attempt_id`, `agent_name`). They never receive a mutable Session or lease capability.
Execution handlers, Providers and wrappers use this same context type. Execution
IDs are stored once; there is no outer context overriding a nested copy.
Only execution handlers receive the detached `parent` and `children` views;
Provider/wrapper contexts omit these continuation views so their bounded model
input cannot be expanded through a child's history.
Each invocation concerns one operation; tool contexts have no batch index or size.
Wrappers cannot change invocation inputs passed to the terminal executor.
They can call the next handler, short-circuit, retry, or transform its result.
Model and tool result types remain distinct. Model-proposed `ToolCall`
values become `ToolCallRequestedEvent` candidates in the Session projection;
internal tool execution and ledger claims consume that request directly.
Requests already own their Session identity. Runtime and storage reject foreign
requests rather than assigning them to the current Session.

Run wrappers surround an acquired run. Runtime guards their invocation identity
and joins cleanup before releasing the lease. The event pipeline receives a
detached envelope only after its transaction commits, so it cannot veto or undo
that commit. An unhandled event-pipeline error is logged; it ends publication of
that envelope without preventing publication of later committed events.
Each wrapper chooses whether to call the next handler.

After-call interceptors propose extension facts. Their adapters commit
those facts with `Finished`; ordinary wrappers do not themselves persist a
continuation. Interceptor phase selection participates in the Session binding
alongside interceptor identity, version and configuration.
`InterceptorContext` is the union of `BeforeInterception` and `AfterInterception`.
Before contexts carry committed extension events and child states, including
pending children and finished results. After contexts inspect the staged execution result.
Both phases still use the same `Interceptor.intercept()` method.

```python
from dura_agent.extensions import CallContributions, Extension

extension = Extension(
    id="application",
    version="1",
    model_call=CallContributions(interceptors=(model_policy,)),
    tool_call=CallContributions(
        interceptors=(tool_policy,),
        wrappers=(tool_wrapper,),
    ),
    run=(run_wrapper,),
    event_commit=(event_wrapper,),
)
```

Before/after instrumentation uses normal Python control flow inside a wrapper:

```python
import logging
from time import perf_counter

from dura_agent.runtime._async import best_effort
from dura_agent.runtime.contracts import CallContext
from dura_agent.core.session.events import ModelCallFinishedEvent
from dura_agent.runtime.pipeline import PipelineHandler

logger = logging.getLogger("agent.timing")

async def timing(
    context: CallContext,
    call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
) -> ModelCallFinishedEvent:
    start = perf_counter()
    try:
        return await call_next(context)
    finally:
        async with best_effort("call timing"):
            logger.info("model call took %s seconds", perf_counter() - start)
```

Use `best_effort` only around instrumentation, never around `call_next` or a policy
decision. It logs failures, bounds cooperative side effects separately from
execution, and propagates caller cancellation. A wrapper that needs a redacted
copy of its context or result must copy it explicitly. Built-in logging and
telemetry read inputs without modifying them and always pass control onward.

An interceptor implements one `intercept(context)` method and declares
`phases = ("before",)`, `("after",)`, or `("before", "after")`.
The same object can check/reserve a budget before a call and settle reported usage
after it; no separate finalizer interface or registration is needed.
Both phases run in extension declaration order (not reverse stack order).
`before` returns `Continue`, `Reject`, or `Wait`; `after` receives `context.result`
and may only return `Continue`, optionally with extension events. It cannot undo execution,
change its result, or request retroactive approval.

For example, this illustrative usage-recording interceptor uses the same contract
for both phases; it is not the built-in model-budget implementation:

```python
from typing import ClassVar
from dura_agent.core.session.events import ModelCallFinishedEvent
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
        if not isinstance(context.result, ModelCallFinishedEvent):
            raise TypeError("usage policy requires a model result")
        if context.result.outcome == "failed":
            return Continue()
        return Continue(events=(
            context.event("usage.recorded", {
                "input_tokens": context.result.input_tokens,
                "output_tokens": context.result.output_tokens,
            }),
        ))
```

The generic pipeline stores no execution state. The durable interceptor adapters
read operation state and extension facts, record events and dependencies, and call the next
step or stop the current pass. A restart rebuilds that state from events.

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
  - id: tool_call_budget
    version: "1"
    config:
      limit: 8
```

Logging is opt-in and uses the application's standard Python logging handlers;
it never configures the root logger. Only causal metadata is logged by default,
not prompts, tool arguments/results or human replies.

Event middleware runs only for newly committed events, never during replay.
`Extension.bind_to_session` defaults to `True`: tools, durable interceptors and
call/run wrappers bind their identity, version and configuration to the Session.
Post-commit publication alone does not constrain execution binding.
Logging and OpenTelemetry explicitly set `bind_to_session=False`, allowing them
to be enabled, disabled or reconfigured on resume. An extension contributing
tools or durable interceptors cannot opt out of binding.
The effective tool catalog is snapshotted at composition and bound to every Session,
including programmatic assembly: names, versions, descriptions, input schemas,
tool configuration bindings.
Changing the source collection does not change an assembled Runtime; exposed
definitions are detached copies. Tool-contributing extension identities and versions
are bound too, as is their declarative Profile configuration.
`BoundTool` pins each implementation's definition and argument model when it is bound;
invocation rejects subsequent definition or argument-model changes.
Tool authors must still version behavioral changes;
Python implementations are trusted code, not immutable or sandboxed.
Durable contributions remain bound by hook point, interceptor identity,
version and configuration. Interceptor IDs must be unique within a point;
the same ID can appear in both call points. Moving an interceptor between points
invalidates the old Session binding. Execution order and before/after selection
come from the Session's fixed bindings, not the live implementation's `phases`.
Runtime checks live identity, version, phases and JSON configuration against the
binding before constructing a chain and around each interceptor invocation.
Changing metadata, including a change made by an earlier interceptor, raises an
explicit error instead of silently removing or relocating a policy check.
Recovery with a dispatched call or staged result still skips the before chain;
it never replays approval checks for execution already started.
Call/run-wrapper extensions also bind their hook
point, identity, version and
Profile configuration; programmatic wrapper authors must bump the extension
version when behavior or configuration changes. Minimal internal failure
diagnostics remain outside extension dispatch to avoid recursively invoking a
failed logging or telemetry wrapper.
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

`RuntimeStore` in `runtime/storage.py` is one atomic persistence boundary for
Session creation, event history, inbox transitions and run leases. It is not
a repository per entity, and it does not choose when work runs. Runtime
acquires, renews and releases leases; the store validates ownership and expiry
in the same transaction as protected writes, preventing stale workers from
committing. Splitting lease checks from writes would lose that guarantee.
Run and final confirmation enter the same Runtime lease scope: acquisition,
heartbeat and joined release have one owner. Commands do not each implement
their own cancellation and cleanup protocol. Both use the same event commit
boundary to validate the batch, append it, verify the returned facts and publish.
`ToolExecutionStore` is the separate contract for durable tool claims/results;
the SQLite adapter implements both contracts against the same database.

Message IDs are checked inside the inbox transaction. An ID already used by a
committed event or another inbox event type is rejected before enqueueing, so it
cannot block later messages during promotion. Retrying an accepted message ID,
including after promotion, returns the original message with `created=False`;
the first payload remains authoritative.

Session creation atomically commits `SessionStartedEvent(config, binding, metadata)`
as event zero and initializes query projections. Runtime supplies that business fact;
SQLite does not synthesize it during inbox promotion. Repeated creation returns the
original fact, and the event pipeline runs only when the supplied event was committed.
The Session table's configuration and binding are query projections, not another
source of business truth. `AgentSession.from_history()` reconstructs a Session from
events alone. Both `Runtime.create_session()` and `Runtime.restore()` return an
`AgentSession`, with direct `session_id`, `config`, `binding` and `metadata` properties.
`session.history` contains domain events, without log positions or storage timestamps.
Recording times remain on the envelopes returned by `Runtime.history()`; Session has
no storage-derived `created_at` or `updated_at`. Even direct construction requires
history beginning with `SessionStartedEvent`.
Session query results are detached snapshots, including history, configuration,
bindings, metadata and pending tool inputs. Mutating a nested JSON value in a query
result cannot modify committed facts or a separately prepared Session.
Root tool requests must preserve the identity, name and JSON input in the model's
recorded tool call; reserving the same ID cannot authorize different input.

`updated = session.apply(*events)` checks and applies an entire batch to a new Session,
leaving the original unchanged. Replay uses the same transition rules. Runtime
computes this next state before append, then adopts it after a successful commit.
The store checks writes against the same domain rules inside its transaction.
Result staging uses `Session.validate_result()` and Call's lifecycle rules:
candidate data, call kind, identity, dependencies and tool receipt must match
before the inbox changes. Unknown tool receipts and truncated model output can
be staged for confirmation without becoming final facts. Runtime checks the same
rule before calling the store; a custom storage implementation does not remove
that execution-boundary check.
`Session.validate_input()` checks messages and replies without committing them.
It shares prerequisite validation with `Session.apply()`: dependency IDs must be
nonblank, unique, not self-referential, and already present in the same Session.
An incoming message or reply cannot depend on an unfinished request; completed
calls, answered extension requests and already committed ordinary facts are valid
prerequisites. Invalid input is rejected before insertion into the inbox, leaving
the request available for a corrected reply.
Failed transitions and failed writes do not
partially advance the current Session. Each interceptor reads the latest committed
state, including facts and children from preceding interceptors.
If append raises, the commit boundary reads history from the expected next index.
Only an exact match of the complete batch confirms a lost acknowledgement;
Runtime logs the append failure and adopts and publishes the committed facts.
An empty, different or unreadable suffix preserves the original append error.
Final commit errors propagate outside the execution-failure handler, so they
cannot manufacture a failed result or confirmation wait from a stale Session.
A later run reuses any staged result without repeating the Provider or tool.

`RuntimeStore.read_session_start()` returns the original `SessionStartedEvent` for
existence and binding checks. The SQLite adapter validates its internal query
projection against that fact when reading creation; Runtime does not compare
separate database and domain representations. Raw event history remains readable
independently of the query projection.
Inbox promotion and event append are transactional; appends also check the expected
event index and current run lease. No broker is required.
This unpublished project defines one current schema, using `session_id` as the
sole Session key. There is no database version history or migration machinery.
Initialization creates an empty database and reopens a current database
idempotently; it checks required tables and the non-null execution owner.
Development databases from a different code layout should be recreated
explicitly by the application, not adapted or deleted by the library.

SQLite reads event history to construct a Session for readiness and reply checks.
It uses the same domain rules as Runtime instead of maintaining another scheduling
state machine or serialized status snapshot.
It exposes `calls`, `active_call`, `pending_requests`, `pending_event_requests` and
`waiting_calls` as domain queries, without a scheduler object.
Ready polling reads a consistent transaction snapshot, excludes leased or
incompatible Sessions, checks pending inbox entries and tool expiry, then orders
ready Sessions and applies the limit. Reply checks and event writes run inside
the store's write transaction. Deduplication and lease fencing remain atomic.
There is no scheduling table, readiness cache or projection rebuild API.
Repeated history reads are intentional; simplicity takes priority over throughput.

Every tool call is committed before any consumer handles it. Results from all
consumers enter the same inbox and are promoted into the same event history.
A registered Python handler uses a ledger keyed by Session + tool-call ID to
recover its effects; a Client or worker owns its execution deduplication.
Ledger claims are a discriminated union: `ToolCallClaimed`, `ToolCallUncertain`,
or `ToolCallCompleted`. Only a completed claim carries an outcome and result,
and both fields are required.

- Results written to the ledger but not yet to history are recovered without
  repeating the tool.
- A claimed call without a durable result records `ToolCallAwaitingEvent` with its
  original request event ID in `dependencies` and an error. It stays blocked until
  the application confirms the outcome; it is not retried or treated as ordinary model input.
- `resolve_operation()` commits an application-authorized final `Finished` result.
  It does not execute the tool again or write an intermediate resolution marker.
  Authorization and operator audit information belong to the application.
  It renews the lease while reading and confirming results, rejects commits after
  lease loss, and joins heartbeat/release cleanup on cancellation or failure.
- Lease loss stops dispatch and cancels cooperative asynchronous execution.
  Tool claims verify the owner in the database transaction. Cancellation cannot
  undo an external side effect or stop an already-running synchronous thread.

Cancellation, operation timeout and lease loss join owned execution tasks before
`run()` returns or releases its lease. Middleware cleanup is joined too.
`FunctionTool` waits for an already-running synchronous function's thread to finish
before propagating cancellation. Late output is never accepted as a successful
timed-out or lease-lost operation. Timeouts bound execution, not cleanup duration:
callbacks must cooperate with cancellation, and synchronous functions must
eventually return. A hung callback/thread can delay shutdown indefinitely;
hard termination requires application-owned process isolation.

The built-in instrumentation wrappers use `best_effort` scopes with a separate
cooperative deadline: five seconds by default, capped by the current operation's
timeout. These scopes pause that task's business deadline while instrumentation
runs. They log their own failures without replacing the execution result; caller
cancellation and lease loss still propagate. `try/finally` in each wrapper owns
cleanup, including closing spans and detaching OTel context. Instrumentation
stays in the invocation task so context-variable tokens remain valid.
The complete post-commit pipeline has its own bounded publication time.
Synchronous exporters must use nonblocking/batch export: asyncio cannot preempt a
blocked event loop or a callback that indefinitely suppresses cancellation.

There is no universal exactly-once guarantee for external systems. Tools with
side effects should use backend idempotency and result reconciliation.
An abrupt interruption before a model result is staged may require another
Provider invocation. A staged result is reused. Definitive errors without a
dispatch or staged result produce a failed `Finished` and propagate to the caller.
Errors after dispatch or staging, unknown tool outcomes and truncated model
responses record `Awaiting` with an error and a dependency on the original call request,
requiring explicit confirmation.
After an abrupt process crash, another worker must wait for the persisted lease
to expire; configure `run_lease_seconds` for the desired failover latency.

`run()` advances a Session and returns `None`. Read committed results and waits
through `history()` or the event-derived Session returned by `restore()`.
It returns without advancing when another run holds the lease or no work is
runnable, and stops at the operation limit or an unresolved wait. Exceptions
propagate to the caller. One run promotes at most one new user message, but it can
consume matching replies for waiting operations without consuming unrelated user
messages. `max_operations_per_run` in Session configuration and Profiles bounds
completed operations and newly recorded waits, not tool batches.

`run_ready(limit=...)` discovers and processes a bounded batch of runnable
sessions. An application worker can call it on startup and after incoming input; the
library does not start a background service implicitly. Discovery uses the
disposable scheduling projection of events and pending inbox data; execution
restores the Session from its event history.
It returns `None`. Ordinary per-session exceptions are logged with the Session ID
and traceback without aborting the remaining batch; cancellation and discovery
failures propagate. Applications that need to handle an individual exception
directly can call `run(session_id=...)`. A normal return from either command does
not mean the Session or every call succeeded: durable outcomes remain in events.
An execution-preventing exception records a failed `ModelCallFinishedEvent` or
`ToolCallFinishedEvent`, with the error and no dispatch. The same call is not
retried by the next scan. A failed root model call becomes idle; a failed tool
returns its failure to the model, and a failed child returns it to its parent.
The finished call cannot later be rewritten as successful. A changed policy
requires a new Session binding.

An explicit rejection produces the ordinary failed `ToolCallFinishedEvent`
or `ModelCallFinishedEvent`.
The result, any proposed extension facts and failed results for queued children
commit together. Those children are not dispatched. Their final results point
to the parent's failed result and do not count against the tool-call budget.
`attempt_id` belongs to runtime invocation and telemetry context, not durable events.
Calls awaiting final-result confirmation remain blocked until the application
records the result through `resolve_operation()`.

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
    await runtime.run(session_id="s")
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

`ModelSettings` belongs to Session configuration in `core/session/models.py`.
Profile frontmatter and model requests reuse that same schema:

```python
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.models import ModelSettings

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

`ModelProvider.complete(context: CallContext) -> ModelCallFinishedEvent` receives
explicit Session and operation identity, with selected facts, prompts, tools and
Session model settings in `context.model_request`. A concrete Provider must honor the
requested selection/reasoning settings or explicitly reject unsupported values;
the runtime does not provide model routing. Before/after interceptors see the
same settings. Interceptors cannot change the selected facts, prompts, settings or tool catalog.
The durable interception fingerprint includes
configured model settings, so approval and recovery refer to the same input.

`context_window_tokens` describes the configured context capacity available to
policy extensions. It is not a maximum-output-token parameter and
does not itself implement token counting, truncation, compression or budget checks.
The compression and model-budget extensions remain scaffolds. Provider-reported
actual response model identity is recorded separately in `ModelCallFinishedEvent`.

### Retries belong to providers and tools

The concrete `ModelProvider` owns model retries, including error classification,
backoff and SDK rate-limit handling. Each Tool or its client owns tool retries and
backend idempotency. Neither Host nor Runtime implements retries or a retry-policy
extension point. One runtime invocation may encompass several internal network
attempts, but their retry counters and delays are not part of the event history.
Provider-owned logging or telemetry may observe those attempts.

Crash recovery is a separate concern: model work without a staged result may be reissued;
staged model and tool results are reused. Unknown tool outcomes require reconciliation.
An error escaping a Provider or Tool is not permission for the Runtime or an
application scheduler to invoke it again automatically.

## Model request projection

The model path is: commit request → select context facts → before interceptors →
Provider message encoding and invocation → stage result event → remaining interceptors →
commit facts and Finished.
`ModelRequest` and `ModelProvider` are execution contracts in `core/execution.py`.
`core/session/models.py` contains `ModelSettings`; the output contract is
`ModelCallFinishedEvent` in `core/session/events.py`.

`ModelRequest` contains:

| Field | Meaning |
|---|---|
| `events` | Ordered `UserMessageEvent`, `ModelCallFinishedEvent` and `ToolCallFinishedEvent` facts selected for this call |
| `system_prompt` | Instructions from the persisted Session configuration |
| `prompt` | Explicit task text for a child model call; root calls use their conversation facts |
| `tools` | Bound tool definitions |
| `model` | Session `ModelSettings` |

Core does not define chat roles, SDK messages or content blocks. The Provider
converts these facts and instructions to its own API format, including the placement
and encoding of tool results. A failed model call remains a failed event with its
error and no content or tool calls; Core does not turn it into an assistant reply. Providers must
handle these failures or reject unsupported input explicitly.

Providers construct result candidates with `session_id=context.session_id` and
`operation_id=context.operation.operation_id`. These identifiers are explicit even
for child calls with no input events. SDK response objects remain internal to the
Provider. Runtime validates the result schema and ownership, supplies causality,
and stages the event before after-call interception. The candidate's event ID and
output fields survive recovery and the atomic final commit.

`project_model_events()` selects detached copies of committed root-conversation
facts. It excludes child calls, extension facts, dispatches, waits, Session metadata
and staged results. It preserves event order and identity without imposing chat
message adjacency. Request validation still rejects incomplete or duplicate tool
call/result pairs, uncertain results and mixed-session facts. There is no preparation
event or persisted complete-request payload. The Provider never receives the mutable
Session or permission to fetch more history.

`ModelCallRequestedEvent` fixes the inclusive history boundary.
For each attempt, including after resume, the runtime constructs one request from that
history prefix, persisted Session configuration and the bound tool catalog.
Interceptors inspect a detached `context.model_request`; mutations are rejected.
`ModelCallAwaitingEvent` saves the request's `input_fingerprint` when suspending the
call. Waiting replies and later inbox/history events cannot change that operation's
input; they remain available to subsequent operations. The fingerprint covers the
selected facts, both prompts, tools and model settings. The same request flows through before interception,
the operation handler and after interception; the handler does not project it again.
Provider execution pins a detached in-memory request before
entering wrappers, so their changes cannot alter the actual call input.
After-call interceptors receive the same projected request.

## Extension-owned events

An interceptor can define event names and payloads that only its extension understands.
`context.event(name, value, data_version=1)` constructs an `ExtensionEvent` with the
current Session, operation, interceptor identity/version, hook, phase and causal IDs.
Return these facts in `Continue(events=...)`, `Reject(events=...)` or `Wait(events=...)`.
Core validates the shared envelope and finite JSON; the extension validates and
interprets its payload. New event names do not require changing Core's event union
or installing extension code in the storage adapter.

All extension events enter the same Session history. They replay into
`session.extension_events` and appear as detached `context.events` in both phases.
An interceptor selects the source, operation and event names it recognizes.
Extension facts are not automatically included in model input or executed.
Extensions do not maintain a separate authoritative state store.

Before-interceptor events and child requests commit with any dependency wait in one
transaction. A rejection's extension facts commit with the failed result
and failed results for queued children. `Continue()` without proposed facts performs no write.
After-interceptor facts commit with the final model or tool result and the
inbox acknowledgement. Uncommitted output from one after interceptor
is not exposed to another. Optional `covers_through_event_index` cannot refer to
future history.

Every event has `dependencies`, a tuple of prerequisite event IDs from the same
Session. All dependencies must finish before processing continues. A call request
finishes when its `Finished` result commits, including a failed result; an extension
request finishes when its declared reply commits. Other facts are already satisfied
when committed. Recording a request or staging a result in the inbox does not
complete a dependency. The interceptor still decides whether a result grants approval.

`Wait(dependencies=(...))` records those IDs directly on the call's `Awaiting` fact.
It can wait on several child calls, extension requests, or both. An extension request
declares its `reply_name` and `reply_version`, so reply admission remains precise:

```python
from dura_agent.core.execution import Wait

request = context.event(
    "allocation.requested", {"units": 1},
    reply_name="allocation.received", reply_version=1,
)
return Wait(
    events=(request,),
    dependencies=(request.event_id,),
)
```

A consumer of that committed event can submit a reply:

```python
await runtime.submit_event(
    request.reply("allocation.received", {"units": 1})
)
```

The store checks the original Session/operation, source/version, reply name,
data version and live wait atomically, and deduplicates replies. An accepted reply
has its prerequisites validated by the same Session rule used for event
application, so unknown or future dependencies cannot create an unpromotable inbox
entry. It is promoted from the inbox; the waiting interceptor runs again only after every
dependency finishes. Replies may arrive in any order, including while a child is
active. Partial progress is durable and survives a restart. The interceptor
reads its request and reply from `context.events` and decides whether
to continue, reject, or wait for another explicitly named dependency. Repeating a
run without a reply does not recreate the request or poll the interceptor.
Ready-session lookup includes these event waits; unrelated
messages do not release them. Event waits have no implicit timeout; timed human
questions use the normal tool-dispatch deadline.

The runtime uses `dependencies=(call_request.event_id,)` for final-result
confirmation. These waits require an error and cannot claim an interceptor source.
They are not interceptor `Wait` decisions: neither new user messages nor extension
replies release them. `resolve_operation()` commits the confirmed `Finished` and
acknowledges any staged candidate in the same transaction.

For example, a future compressor can persist a summary and covered event position;
a future budget interceptor can propose a reservation before execution and
accounting using `context.result.input_tokens`. The built-in algorithms remain
unimplemented. These callbacks do not receive a store or append capability and
must not perform external side effects: a crash before commit can rerun them.
An after-call interceptor failure records the appropriate `Awaiting` event with
the original request event ID in `dependencies` and the error. The original result
remains in the inbox, referenced by `details.pending_result_id`; neither `Finished`
nor partial extension facts commit. The call waits for application confirmation.
A crash with a staged result and no
committed result wait resumes the remaining interceptors without repeating the
Provider or tool. Explicit reconciliation
preserves definitive received tool and model outcomes and payloads, including model
usage, response identity and tool calls. Whether a result is definitive depends
on the stored result, never on the outcome requested by the caller.
Only unknown tool outcomes, truncated model output or calls without a received
result allow an explicitly supplied final outcome and payload.
Pending calls and rejected operations do not invoke after-call interceptors.
Completed operations do not repeat either phase on replay.

## Context compression scaffold

`extensions/builtin/context_compression/` contains `ContextCompressionConfig`,
`ContextCompressionInterceptor` and `context_compression_extension()`. The default
registry recognizes `context_compression@1` with empty configuration; registration
does not enable it. The factory contributes a placeholder to `model_call.interceptors`,
not a tool hook or a generic request-transforming abstraction.

Compression strategies, thresholds and request transformation are **not implemented**.
Durable before/after extension events are available, but they do not themselves
compress or change the request. The scaffold neither rewrites
Session nor deletes event history; Event Source remains authoritative. No
configuration fields are accepted yet. If explicitly enabled, it raises
`NotImplementedError` before calling the Provider. Runtime records a failed
`ModelCallFinishedEvent` with the error and no response, then propagates the exception.
Leave this extension disabled for normal execution.

## Model budget scaffold

`extensions/builtin/model_budget/` currently contains only `ModelBudgetConfig`,
`ModelBudgetInterceptor` and the `model_budget_extension()` factory. The factory
contributes to `model_call.interceptors`; the default registry recognizes
`model_budget@1` with empty configuration. Registration does not enable it.

Token/fee limits, accounting, reservations and settlement are **not implemented**.
No budget configuration fields are accepted yet. If explicitly enabled, the
placeholder raises `NotImplementedError` before the provider is called. Runtime
records a failed `ModelCallFinishedEvent` with the error and propagates the exception.
Leave this extension disabled for normal execution.
The existing Provider usage fields remain usage reporting only.
The policy can inspect the actual projected request, and the same interception
contract supports future reservation and settlement without changing Event Source.

## Durable child operations

An interceptor requests children with
`children=(ChildCallRequest(key=..., request=...), ...)`. Creation and waiting
are separate: `Continue(children=...)` lets later interceptors run, while
`Wait(dependencies=(child.event_id, ...), children=...)` stops the chain immediately.
Each `ModelCallRequestedEvent` or `ToolCallRequestedEvent` pins child inputs,
`parent_event_id`, `child_key` and creator `source_id`. The parent reference points
to its request event; the parent call ID and input are read from that event.
The creator's version is resolved from the Session binding using the parent's
call hook and `source_id`. The parent's corresponding
`Awaiting` event records the dependencies. Child requests and a wait proposed
together commit atomically. The request fingerprint covers its event type, call ID,
input and dependencies. Publication metadata and the parent assignment do not
change it; Session ownership is checked separately. Parent relationships and the
shared dependency field are defined with the event protocol in
`core/session/events.py`; child proposals belong to `core/execution.py`.
`Call.request_child()` assigns parent and creator ownership while preserving the
proposed input. Its rules reject duplicate call sites and recursive interceptor
requests; Session applies the same checks to directly submitted or replayed facts.
Runtime supplies execution causality and commits the events, rather than owning
these domain constraints.

The execution handler is the chain's terminal interceptor. It checks all children,
including those requested by earlier interceptors, and records all unfinished
request event IDs in one wait. It waits for every child before dispatching or
consuming the parent. The Session schedules one leaf
at a time under its existing lease. Parent waits are read from their events;
no suspended execution stack is retained. A tool child uses the same
before checks, dispatch, durable inbox and final-result pipeline as a root tool call;
a model child uses normal model execution.
Each child's `Finished` fact satisfies that dependency. The parent becomes runnable
only after all its dependencies finish, without rerunning policy checks between
partial completions.
Ready-session discovery derives this directly from events, including
after a crash immediately following the child's final commit.

Child request events can themselves depend on earlier siblings or their creator's
extension requests. The Session follows those dependencies before executing the
child. Replies for a queued child's dependencies can arrive while another child
is active. Unknown, foreign, forward, duplicate and cyclic references are rejected.
Other facts may record already-completed dependencies but cannot bypass unfinished
requests. Pending requests are computed from final results and replies in history.

`context.children` contains detached `Call` instances. Their `requested`, `status`,
`outcome` and `result` properties are derived from events, using the same model as
Session's call queries. `context.child(key)` selects
the current creator's child. Keys are unique per parent and creator, so different
interceptors may use the same key. `context.parent` is the actual parent request
event, or `None` for a root call. `context.source_id` and `context.source_version`
identify the current interceptor; `context.operation.source_id` identifies the
child's creator. Consult saved state instead of recreating a request.
Input, parent and child-result snapshots
are detached and cannot be changed to replace an already-authorized operation.
Interceptor versions and configuration remain pinned by the Session binding.

For example, an interceptor can queue a prerequisite and let the rest of the
chain run. The terminal interceptor handles the dependency check:

```python
from dura_agent.core.execution import ChildCallRequest, Continue
from dura_agent.core.session.events import ToolCallRequestedEvent

async def intercept(context):
    request = context.operation
    if not isinstance(request, ToolCallRequestedEvent):
        return Continue()
    if request.name != "publish_report" or context.child("prepare") is not None:
        return Continue()
    return Continue(children=(
        ChildCallRequest(
            key="prepare",
            request=ToolCallRequestedEvent(
                session_id=context.session_id, name="prepare_data",
            ),
        ),
    ))
```

`prepare_data` must be registered like any other tool. This example waits only for
the child to finish. A policy that needs to interpret its success or failure returns
`Wait` instead, then checks the result when the chain resumes.
Children do not bypass
interceptors. A policy must explicitly handle its own derived calls rather than
recursively applying the same gate; repeated unresolved interceptor call sites
are rejected using the creator's hook, source ID and child key. Interceptor IDs
are scoped to their hook. Wait transitions count toward the per-run operation limit so deriving
children cannot create an unbounded run without completing an operation.

Until a dispatch or staged result exists, each resume runs the before chain in declaration
order. Interceptors consult their own saved events and children before proposing
new facts. This prevents duplicate inquiries, reservations and child requests,
including after a crash between `Continue(children=...)` and terminal execution.
Budget checks also see calls completed while the parent was waiting.
Once a tool dispatch or staged result exists, recovery continues consumption or
result processing without rerunning before checks.
If a later interceptor rejects the parent, Runtime constructs ordinary failed results
for its queued children and commits them in the parent's final transaction. Session
applies the explicit results; it does not synthesize failures or interpret dependencies
as automatic failure propagation. These children do not invoke a consumer,
resume an unrelated parent or change the root conversation.

An approved permission inquiry follows this path:

```text
tool_call_requested(danger_tool)
  -> [tool_call_requested(ask_user) + tool_call_awaiting(danger_tool)]
  -> tool_call_dispatched(ask_user)
  -> tool_call_finished(ask_user)
  -> tool_call_dispatched(danger_tool)
  -> tool_call_finished(danger_tool)
```

The bracketed facts commit together. `ask_user` uses the same dispatch/result protocol
as every other tool. No event is needed between an interceptor's `Continue` and
the next interceptor. A refusal skips the parent dispatch and directly produces
`tool_call_finished(danger_tool, outcome="failed")`.

`OperationHandler.execute` and its committed-call consumer can also return
`Wait` with child requests; their input includes `CallContext.children`.
They use the same event transition, not a saved Python coroutine. Execution
steps cannot impersonate extension event sources. Step code must be safe to
re-enter: waiting is durable only after its events commit, and side
effects still require consumer-owned deduplication. Ordinary `BoundTool` handlers
continue to return JSON results.

A child result returns to its caller, not automatically to the language model.
Only root-conversation calls contribute results to the model's selected facts. Derived
calls remain in the audit stream and return to their continuation without
altering the root conversation. A model child supplies
`ModelCallRequestedEvent(session_id=..., prompt="Analyze this material...")`.
Its `ModelRequest` contains that
prompt and an empty `events` tuple, so it does not inherit parent conversation,
approvals or sibling outputs. Child input requires a nonblank text prompt;
SDK messages and extra fields are rejected. Callers include any needed material in
the explicit prompt. The request uses the Session's system prompt, model settings
and tool catalog. Its response, including any proposed tool calls,
returns to its caller; it does not schedule those calls into the root conversation.
An ordinary failure returns a final `failed` outcome for the caller to handle.
An unknown outcome or an error after dispatch or staging leaves the child awaiting
final-result confirmation and its ancestors suspended. A raw tool reply alone
cannot resume the parent. A before-interceptor error instead finishes the child as
failed, allowing its parent to handle that result.

## Permissions and human input

There is one human: the current user. Permission confirmation authorizes an
Agent action; it is not an organizational approval workflow with other reviewers,
roles or approver lists. The built-in `hitl` extension contributes:

- **Approval:** `ApprovalInterceptor` is registered at `tool_call.interceptors`;
  it checks a persisted tool operation and can allow,
  reject or derive an `ask_user` child for permission. Denial prevents the
  original tool's dispatch.
- **Input:** the model calls `ask_user` with a prompt and optional response JSON
  Schema. This is a tool, not an interceptor matching arbitrary operation names.

Both use `ToolCallDispatchedEvent -> ToolCallFinishedEvent`. The Client renders
`request.arguments` and submits the answer through `submit_tool_result()`.
A permission child expects `{"approved": true}` or `{"approved": false}`.
Either is a successful answer; the original interceptor interprets it as
`Continue` or `Reject`. A failed or expired confirmation never grants permission.
There are no approval request/response events or submission API in Core.

HITL first reads `context.child("permission")`, scoped to its interceptor identity.
An unfinished question keeps the operation waiting; a finished answer allows or
rejects the operation. It evaluates policy only when no question exists: allow,
deny, or request an `ask_user` child and wait. The child request stores
`source_id`, `child_key` and `parent_event_id`, so no extra inquiry event is needed.
Core resolves the parent request and validates the creator against its hook's
binding; HITL interprets the boolean answer.

Waiting releases the run lease without keeping a coroutine open.
The store atomically checks the source Session, pending call/request, JSON Schema
and deadline. It deduplicates
replies and stamps their receipt time. After restart, a staged tool result
continues through the remaining interceptors without preparing another dispatch.
If processing fails, explicit reconciliation must preserve the received result.
Once `Finished` commits, the call is not processed again.

The application authenticates the user and controls access to Sessions.
Tool receipts do not contain a client-selected identity or an approver list.

The interceptor's identity, implementation version and configuration binding
are pinned to the Session. Child requests refer to the parent request event.
Waits and dispatches retain the exact call input fingerprint.
Control interceptors cannot mutate the operation or replace approved arguments.
Changing the policy configuration requires an explicit new Session.
Expired tool dispatches produce a failed `ToolCallFinishedEvent`, including
permission questions. A worker records expiry when
it next processes the request. Replies accepted before the deadline remain valid even when
processed or retried later. Reply promotion and expiration share a transaction:
an already accepted reply wins, and a reply delayed until after expiration or
closure is rejected rather than silently orphaned. Caller-supplied receipt times
cannot bypass the deadline.

All `ask_user` answers are tool results, not additional user messages. A
model-requested answer enters the model conversation; an interceptor-requested
answer returns only to that interceptor. Permission rules can also protect a
model's `ask_user` call. The permission interceptor recognizes its own confirmation
child from persisted provenance, preventing recursive confirmation without
exempting that child from other policies. Explicit deny rules still take precedence.

Every agent has its own Session. Foreground multi-agent and background subagent
Sessions use the same protocol. The Client may display a background Session's
request in its parent, root, or another suitable panel. Presentation does not
transfer ownership: the answer uses the originating `session_id`, tool-call ID
and request ID. No request is copied into the displaying Session and no additional
approval state is created there. Session display/propagation policy belongs to
the Client, not Runtime.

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
      input:
        timeout_seconds: 3600
```

For programmatic assembly, pass
`hitl_extension(HitlConfig(...))` in `extensions`, importing both names from
`dura_agent.extensions.builtin.hitl`. Choose `approval=ApprovalConfig(...)`,
`input=InputConfig(...)`, or both. At least one capability is required;
permission configuration also registers `ask_user` for its derived questions.
`input: {}` uses no deadline; `input.timeout_seconds` applies to both permission
questions and model-requested questions. Deadlines are extension configuration,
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
at `model_call.interceptors` or `tool_call.interceptors`. `Wait` identifies a
dependency; extension events and child requests are independent parts of the decision.
Question schemas and permission semantics belong to extensions.
Multiple interceptors at a point run in declared order, and completed decisions
are not re-executed after a restart.

```python
from dura_agent.core.session.events import ToolCallDispatchedEvent

await runtime.run(session_id="s")
history = await runtime.history(session_id="s")
request = next(
    entry.event for entry in reversed(history)
    if isinstance(entry.event, ToolCallDispatchedEvent)
)
# The Client collects an answer matching this request's result schema.
assert request.tool_name == "ask_user"
answer = "east"  # A permission confirmation instead answers {"approved": True}.
await runtime.submit_tool_result(
    session_id=request.session_id,
    tool_call_id=request.tool_call_id,
    request_id=request.request.request_id,
    result=answer,
)
await runtime.run_ready()
for entry in await runtime.history(session_id=request.session_id):
    print(entry.event)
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
from dura_agent.runtime.tools import BoundTool, FunctionTool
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

`ToolCall.arguments` and `ToolCallRequestedEvent.arguments` remain JSON in Event Source.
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
delivery arguments, a successful `result_schema` and a deadline.
It cannot execute the tool or perform side effects, and may run again if interrupted
before persistence. All tools publish the same dispatch event.

`ask_user` registers its argument schema and preparer in the HITL extension.
The Client interprets its question arguments and submits the user's answer as the
tool result. Core does not understand prompts, questions or answers.

All consumers submit results into the durable inbox. A worker/Client uses
`submit_tool_result()` with the same Session, call and request IDs. The registered
Python consumer uses the same store receipt contract after executing its handler;
it must persist the result before the loop processes it. Schema, call identity, expiry and
duplicate checks are atomic for every consumer. Pass `outcome="failed"` for errors
or `outcome="unknown"` when effects are uncertain. Only a successful result must
match the result schema; all payloads must be JSON. Applications authenticate
consumers and control access to Sessions before accepting submissions.

Consumers must deduplicate delivery before performing side effects. The Python
consumer uses `tool_executions` to reuse completed results and refuse uncertain
re-execution; other consumers implement the same responsibility in their own systems.
An unknown result blocks for explicit reconciliation and never enters model context.
A deadline closes the wait, not the consumer process, and cannot prove that an
effect did not occur. Core never automatically redispatches a timed-out call.

Tool-call wrappers wrap a registered handler's consumption
of an already-committed call. Client/worker processing is observed through its
committed events, not a fabricated Python invocation. The remaining interceptors
process every staged result before `Finished` and their facts commit together.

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

`GenAITelemetry` is an ordinary wrapper shared by model, tool and run pipelines;
`EventTelemetry` wraps committed-event publication. They contribute no durable
interceptors and do not participate in Session binding. The application owns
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

Event audit spans expose a child's parent request ID as `dura_agent.event.parent_id`.
They link cached spans for `parent_event_id`, `causation_id` and `dependencies`,
deduplicated within the same Session. After restart or cache eviction, the durable
IDs remain available without fabricated span links.

Providers can return `input_tokens`, `output_tokens`, `response_model` and
`response_id` directly in `ModelCallFinishedEvent`; the staged and committed event
preserves the complete output.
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
use `tool_failed`/`tool_unknown`. Run spans report invocation exceptions, not
Session status; waiting and blocked calls are represented by their durable event
audit spans, without a separate run-state attribute. Caller cancellation is not
treated as an error: it ends the span with
`dura_agent.cancelled=true`. An operation timeout cancels the local invocation;
the run records `builtins.TimeoutError`. Success leaves status `UNSET`.

These durations cover **one live invocation**, including retries owned by the
Provider/tool, not an entire multi-run durable task. A run ends when it returns
at a wait, reaches its operation limit, finishes available work or fails. Tool execution spans
cover a registered consumer's live handling of a committed call, not dispatch
preparation or a Client waiting for an answer. No live span spans a human wait or survives a process
restart, and cache/ledger result reuse does not pretend to be a new external effect.
`restore()` emits neither GenAI spans nor token metrics.

### Separate durable-event audit signal

`EventTelemetry` receives newly committed envelopes through the event pipeline,
not replayed history.
Its `dura_agent.event.*` spans are zero-duration records at the commit timestamp,
**not** GenAI execution spans or latency measurements.

Event spans carry Session, event, causation, correlation and operation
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
Instrumentation failures are logged without undoing committed business state.
Telemetry is best effort, not an exactly-once audit export: a crash between
commit and observation can leave telemetry missing. The event history remains
authoritative.

## Package boundaries

```text
dura_agent/
├── core/                    # Domain model and domain rules; no application or storage dependencies
│   ├── profile.py           # AgentProfile, resources and extension configuration
│   ├── _validation.py       # Shared schema, actor and receipt validation
│   ├── execution.py         # Model input, child-call proposals and interception policies
│   ├── tools/
│   │   └── contracts.py     # Tool definitions, requested actions and answer constraints
│   └── session/
│       ├── events.py        # Concrete requests, event facts, parent/wait contracts and codec
│       ├── models.py        # Session/model configuration and execution bindings
│       ├── call.py          # Event-backed call lifecycle, dependencies and result invariants
│       └── agent_session.py # Event history, call/dependency queries and checked transitions
├── runtime/
│   ├── contracts.py         # Provider port, invocation/attempt contexts and execution handlers
│   ├── storage.py           # EventEnvelope, persistence ports, inbox/lease and ledger contracts
│   ├── pipeline.py          # Async wrappers and composition
│   ├── _async.py            # Deadlines, cancellation cleanup and best-effort observation
│   ├── tools/               # Executable tool bindings, FunctionTool and ToolRegistry
│   ├── engine.py            # Lease, inbox and run orchestration
│   ├── loop.py              # Durable operation progression
│   ├── model_context.py     # Select bounded facts and build Provider input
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
│       ├── logging/         # Structured event logging middleware
│       └── opentelemetry/   # GenAI invocation and event audit middleware
├── profiles/                # File discovery, frontmatter parsing and resolution
│   ├── documents.py         # File-backed AgentDocument and AgentCatalog
│   ├── frontmatter.py       # Markdown/YAML parsing
│   └── loader.py            # Resolve files into core.profile.AgentProfile
├── adapters/sqlite/         # Storage transactions and event codecs
└── composition.py           # Assemble a Runtime from dependencies and configuration
```

`core/` is the domain layer. Session is the event-backed aggregate: its identity,
configuration and execution bindings come from its creation event. Requests pin
call identity and input; parent references express ownership and dependencies
express prerequisites. `Call` owns per-call lifecycle validation. Session owns
event ordering, cross-call identities and dependency ownership, and locates the
current call by following pending prerequisites instead of folding a scheduler.
Interceptor decisions express policy, while Profile and
resource declarations describe reusable configuration. Session retains only
events and computes its domain views when queried.

Dependencies point toward `core/`: it imports no Runtime, Host, extension
implementation or adapter. Runtime owns application ports and live invocation
contexts; database schemas, codecs, transactions and query indexes belong to
adapters. Extensions and adapters may import `runtime.contracts` and
`runtime.storage`, and use tool/pipeline authoring helpers without importing the
execution engine. Importing these ports does not
initialize orchestration. Import `AgentRuntime` from `dura_agent.runtime.engine`.
`core/profile.py` describes configuration, while extension factory registration
lives in `extensions/`. Tool definitions and answer constraints belong to
`core/tools/`; executable `BoundTool`, `FunctionTool`, `ToolCatalog` and
`ToolRegistry` belong to `runtime/tools/`.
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

The shared call contribution type exposes durable before/after `interceptors`
and per-invocation `wrappers`. Both use `runtime.pipeline` for composition;
Runtime's interceptor adapters add event persistence and replay checks.
`build_operation_handler()` accepts `model_call_wrappers` and `tool_call_wrappers`
alongside its execution dependencies, not interceptor collections.
Composition routes each extension's contributions to its execution stage.
A tool wrapper cannot
change the invocation inputs handed to the terminal executor. Durable permission
approval belongs in interceptors, before invocation wrappers; model-initiated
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
