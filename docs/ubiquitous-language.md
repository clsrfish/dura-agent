# dura-agent architecture, ubiquitous language and Harness specification

This is the normative vocabulary and behavioral baseline for dura-agent.
**MUST** and **MUST NOT** express required behavior. This document specifies the
target model; behavior is verified by explicitly marked contract scenarios across
the [test projects](../tests/README.md), not assumed from structural agreement.
Requirement IDs identify semantics, not an implementation or compatibility promise.

The product has three boundaries: an infrastructure-independent **Harness**, a
Harness-backed **Service** exposing a **RESTful + WebSocket** API, and
**Clients** consuming that API. The Harness is a complete agent execution
implementation, not just domain records or an HTTP client. It defines the agent's
capability boundary; neither a Service nor a Client supplies a second agent engine.

The domain and execution requirements below govern the Harness. Architecture
requirements govern ownership and dependencies across the three boundaries.
Network transport is outside the Harness, not outside the product. Performance,
distributed scheduling, compression algorithms and billing remain outside this
baseline. The Service transport section defines the v1 REST resources, shared-host
authentication and live committed-Event subscriptions. It is a local,
single-authority service baseline, not a multi-tenant deployment. A separately
installed local Web client provides browsing and explicit Session inputs under
WEB-001–WEB-009; desktop UI is outside this baseline.

## Reading the specification

Numbered requirements are the behavioral authority. UML explains structure,
decisions and interactions; scenarios demonstrate conformance.

| Representation | Purpose |
| --- | --- |
| This document | Definitions, ownership, invariants and required behavior |
| [Logical architecture](specs/architecture/layers.component.puml) | Product ownership and abstract dependency directions, without selected implementations |
| [Current package composition](specs/architecture/packages.component.puml) | Distribution dependencies, concrete adapters and the local Web client |
| [Domain entities](specs/harness/domain/model.class.puml) | Session ownership of its Agent Inbox, independent ModelCall/ToolCall and derivation relationships |
| [Domain records](specs/harness/domain/records.class.puml) | Session facts, reports, attempts, requests, starts and final results |
| [Call state machine](specs/harness/domain/call.state.puml) | Call status, derived blocking and mandatory final results |
| [Session progression](specs/harness/domain/session-progress.activity.puml) | Domain work selection, derivation, result recipients and conversation continuation |
| [Derivation collaboration](specs/harness/domain/derivation.sequence.puml) | A domain interaction: propose work, accept facts, settle local descendants and read results |
| [Session execution](specs/harness/execution/session-execution.activity.puml) | Drive one bounded turn using domain decisions and durable attempt accounting |
| [Execution contracts](specs/harness/execution/contracts.class.puml) | Execution responsibilities, durable turn/report/effect values and infrastructure port operations |
| [Call execution](specs/harness/execution/call-execution.activity.puml) | Apply Interceptor, execute, stage reports and commit final results |
| [Result commitment](specs/harness/execution/result-commit.sequence.puml) | Staging before after-interception, atomic facts plus acknowledgement, then observation |
| [Execution recovery](specs/harness/execution/execution-recovery.activity.puml) | Choose a re-entry point from durable evidence after interruption |
| [Session access](specs/harness/runtime/session-access.sequence.puml) | Creation and read-only coherent inspection, not execution |
| [Session activation](specs/harness/runtime/session-activation.sequence.puml) | Durable ingress, wake-up, idle retention and restart discovery |
| [Extension contracts](specs/harness/extensions/contracts.class.puml) | Core extension interfaces and permitted contributions |
| [Extension composition](specs/harness/extensions/composition.activity.puml) | Resolve, validate and assemble capabilities without executing Calls |
| [Builtin tool approval](specs/extensions/builtin/tool-approval.sequence.puml) | Concrete inquiry-based approval using the generic mechanisms |
| [Builtin telemetry](specs/extensions/builtin/telemetry.sequence.puml) | Invocation-scoped SDK spans, committed-event logs and bounded export |
| [Builtin Skills](specs/extensions/builtin/skills.sequence.puml) | Explicit local catalog, progressive tool disclosure and fixed source binding |
| [Builtin context compaction](specs/extensions/builtin/compaction.sequence.puml) | Durable derived summarization and deterministic ModelInput projection |
| [Service interaction](specs/services/protocol/session-interaction.sequence.puml) | Authentication, resource routing, live Events and transport failures |
| [Web browsing and inputs](specs/clients/web/browse.sequence.puml) | Independent local client, explicit input admission/retry and page-owned authority/selection |
| [Test projects](../tests/README.md) | Independent unit, integration, system and consumer acceptance projects; contract evidence is independent of level |
| [`tests/acceptance/system/`](../tests/acceptance/system/) | Installed-product acceptance goals: durable approval/recovery and agreement between independent clients |
| [Dependency checks](../tests/unittests/duraagent-workspace/test_dependencies.py) | Package dependency directions |
| [Workspace checks](../tests/unittests/duraagent-workspace/test_workspace.py) | Workspace and build configuration |
| [Specification checks](../tests/unittests/duraagent-workspace/test_specification.py) | Vocabulary, UML and requirement traceability; structural agreement is not behavioral evidence |

Diagram paths express ownership; filenames express a topic and diagram type:
`<owner>/<topic>.<class|state|activity|sequence|component>.puml`.
Concrete capabilities belong under `extensions/<package>`, outside `harness`.
`services/protocol` describes the client boundary. Logical architecture and current
package composition are separate views under `architecture`.

### Complementary UML views

| View | Question |
| --- | --- |
| Class | Which types, members, ownership relationships and multiplicities exist? |
| State | Which transitions and guards apply to one subject? |
| Activity | How do decisions, loops and work selection proceed? |
| Sequence | Who participates in a bounded interaction, in what order and transaction boundary? |
| Component | Which software boundary owns a responsibility and depends on another? |

Use each view for its question rather than repeating the entire execution flow.
The filename type MUST match its notation. Complementary views may reference the
same requirement, with behavioral evidence for each contract region.
Sequence participants may denote logical identities across immutable aggregate
snapshots; a lifeline does not imply separate mutable state or a repository.

### Shared model members across views

Class views declare selected target types and members once; aliases such as
`Wrapper` and `Report` remain aliases.
Signatures may omit plumbing, not semantic constraints. `@models` binds code
names to vocabulary.

Behavioral views may use prose without a code reference. Explicit references use
`""Class.member""` or `""Class.operation(arguments)""` and MUST resolve to class
declarations with the correct attribute/operation kind. Instance references declare
their types in the legend, such as `call: ModelCall | ToolCall`, and resolve on every
listed type. A diagram MUST NOT invent members, move concrete fields onto a base
record, or invoke execution/extension operations from domain behavior.

### Harness diagram responsibilities

Directories separate responsibilities, not required Python modules or class inventories.

| Directory | Responsibility |
| --- | --- |
| `harness/domain/` | Complete Session facts, current work, Call transitions, derivation, blocking, recipients and next-work decisions |
| `harness/execution/` | Model-input projection, bounded turns, interception, invocation, atomic commitment and recovery |
| `harness/runtime/` | Environment and ports, Session access, ingress, activation, authority and retention |
| `harness/extensions/` | Capability contracts, resolution and composition |

`Runtime` supplies ports, capabilities, authority and checked Session restoration
to internal `SessionExecution`. Execution applies domain decisions; Runtime manages
which Sessions run and remain resident. Core diagrams use generic mechanisms,
not selected tools, providers or storage implementations. Concrete capabilities
belong in their own diagrams. See ARC-001–ARC-005 for dependency rules and GOV-001
for evidence requirements.

## Architecture vocabulary

These are software-boundary terms, not new domain entities. The package names
`duraagent.harness`, `duraagent.services` and `duraagent.clients` identify target ownership;
workspace members have independent distribution metadata and version constraints.

`duraagent.services.infrastructure.storage.sqlite` implements Harness storage ports.
The independently installed `duraagent.harness.extensions.github_copilot` contributes
the concrete model Provider through the ordinary extension registry.
Port contracts remain in the Harness, not in concrete
adapter packages. The common Python namespace is `duraagent`; distribution and
workspace directory names use hyphens, such as `duraagent-harness`.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Harness | `duraagent.harness`: the agent implementation, including its domain, execution, Interceptor, extension composition and recovery, operating through abstract infrastructure contracts. | ARC-001 |
| Runtime | The Harness running environment and Session coordinator: supplies bound capabilities and infrastructure ports, manages execution authority and residency, and delegates Session execution; not a second agent engine, network server or client connection. | ARC-001 |
| Infrastructure port | A Harness-owned abstract contract for model invocation, storage, execution evidence or another external capability. | ARC-001 |
| Session repository | Domain-owned persistence contract for atomic Session creation and detached, ordered committed history. Execution-specific transactions extend it through runtime ports; it is not a repository for individual Calls. | ARC-001 |
| Infrastructure adapter | An implementation of a Harness port, composed outside the Harness by the Service or another embedding application. | ARC-001, ARC-002 |
| Service | `duraagent.services`: hosts Harness instances, composes adapters, and owns the client-facing RESTful and WebSocket boundary. It delegates agent semantics to the Harness. | ARC-002 |
| Service interfaces | HTTP/WebSocket endpoint definitions that translate requests and responses through Service application use cases, without composing dependencies or managing Runtime lifetimes. | ARC-002 |
| Service application | Transport-independent Service use cases that invoke Harness capabilities and produce Service result/error contracts, without depending on interfaces, concrete adapters or clients. | ARC-002 |
| Service protocol | Transport-independent Service input/output types, including resource data, admission receipts and expected errors. It defines no transport protocol, serialization, client connection abstraction or interaction policy. | ARC-002, ARC-003 |
| Client | CLI, web, desktop or another presentation/integration implementation using the Service's client protocol, not Harness objects or infrastructure ports. | ARC-003 |
| Client connection | A Client's transport relationship with a Service; it is not a domain Session, Call or execution lease. | ARC-003 |
| Concrete extension | An independently distributed implementation of Harness extension contracts, selected by its host rather than installed by Harness. | ARC-004 |
| Builtin extension | Separately installed inquiry tools and approval rules using public Harness contracts, without a reverse dependency from Harness. | ARC-005 |

### ARC-001 — Complete Harness, abstract infrastructure

The Harness MUST own agent execution semantics as well as the domain model: model and
tool execution, Interceptor sequencing, extension composition, durable continuation
and recovery remain Harness responsibilities. An embedding application MUST be able
to use these capabilities without starting a Service or importing a Client.
The Harness MUST define infrastructure ports, not contain concrete database/provider
adapters, service transport schemas, server bootstrapping or client implementations.
Domain behavior, execution mechanisms, runtime coordination and extension composition
remain internal Harness responsibilities. Runtime supplies the environment and
coordinates Sessions; the Harness execution flow applies Session decisions through
that environment. Runtime MUST NOT define a second set of Session progression rules.
The domain MUST NOT depend on Runtime, extension composition, codecs, test drivers
or asynchronous execution machinery. Runtime MUST NOT depend on test drivers.
These dependency directions are repository-wide architecture contracts, not
domain behavior or a fixed inventory of classes in particular source files.
The domain MUST own the Session repository contract; infrastructure implements it.
Runtime storage extends that contract with execution-specific operations. Agent
Inbox ownership and admission semantics belong to the domain; its storage,
processing dispositions and activation machinery remain execution concerns,
alongside leases and tool execution ledgers.
Importing a package creates no database, starts no work and performs no network access.
Schema references resolve locally; domain validation does not retrieve remote resources.

### ARC-002 — Service ownership and delegation

The Service MUST depend inward on the Harness, compose infrastructure adapters and own
its RESTful + WebSocket transport boundary. Hosting, transport routing and serialization
of Harness resources belong here; domain transitions, execution authority and recovery
MUST NOT be reimplemented in transport handlers. The Service MUST NOT import a
concrete Client. Shared protocol data MUST be usable without importing the
Service's runtime, Harness objects or concrete infrastructure.
The same boundary applies semantically: protocol data MUST be defined by Service
capabilities, not client display models, answer selection or interaction sequences.
Client interpretations MUST NOT flow inward through the shared protocol package.

Service use cases belong to `duraagent.services.application`; transport-independent
input, output and error contracts live in `duraagent.services.protocol.contracts`.
These contracts MUST NOT contain HTTP status mappings, request/response wire schemas,
JSON codecs, WebSocket frames or client connection interfaces. Input data includes
Session/Call identities regardless of whether a transport puts them in a URL,
message body or another envelope.
REST/WebSocket endpoint definitions belong to `duraagent.services.interfaces`;
they MUST NOT construct the host Application, assemble Runtime dependencies or
manage Runtime lifetimes. `duraagent.services.bootstrap` is the composition root:
it assembles infrastructure and application use cases, mounts endpoints, configures
the transport boundary and manages host resources and Runtime startup/shutdown.
The Service-owned input/output contracts are independently distributed as
`duraagent-services-protocol`,
without Harness, server or concrete-adapter dependencies.
Interfaces MUST delegate to application use cases, without importing Harness,
concrete infrastructure or the composition root. Application use cases MUST
depend inward on the Harness, not on interfaces, concrete adapters or clients.
The protocol package exposes application data contracts; importing it MUST
NOT load application execution, the Harness or server implementation.

The architecture checks establish package-level import dependency direction,
not class structure, member inventories or REST/WebSocket behavior.
Transport acceptance is separately tracked below.
An in-process facade is not evidence that these transports have been implemented.

### ARC-003 — Clients use the Service contract

Clients MUST use Service input/output contracts, not Harness Runtime/Session
objects, Harness ports, service internals or concrete infrastructure. CLI is one
Client, not the Service composition root. A Client may connect to several Services;
several Clients may use one Service and its hosted Harness instances. Transport
connection identity MUST NOT become the identity or lifecycle of a domain Session.
Connection abstractions, transport codecs and response validation belong to
Clients, not to the Service input/output package. Service endpoints independently
own transport request validation and translate their envelopes into use-case inputs.

An application directly embedding the Harness is a **Harness caller**, not a Client in
this architecture. Sharing a Python process does not remove these boundaries.
The many-to-many Client/Runtime relationship is mediated by the Service;
it does not authorize direct Client-to-Runtime coupling. The Service may host
multiple Runtime instances; no process-global singleton is implied.

### ARC-004 — Independent distributions in a shared namespace

The repository root is a virtual uv workspace, not a published application package.
Each workspace member MUST have its own distribution metadata and build into an
independently installable wheel. Workspace source mappings resolve development
dependencies; built wheels MUST declare versioned distribution dependencies, not
editable source paths or workspace-specific URLs.

The shared parents `duraagent`, `duraagent.harness`,
`duraagent.harness.extensions`, `duraagent.services` and `duraagent.clients`
MUST remain native PEP 420 namespaces. Wheels MUST own disjoint files and MUST
NOT install `__init__.py` at these shared roots. Each distribution MUST own its
type marker without colliding with another distribution.

Installing the Harness MUST NOT install the Service, Client or a concrete extension.
The protocol MUST be installable without the Harness or server implementation; the
CLI depends on that protocol, not the Harness or host. The Service depends on the Harness
and protocol. A concrete extension depends on the Harness; removing that extension
MUST NOT remove or break the Harness's extension API.
The Service MUST NOT depend on a concrete model provider or its SDK. The
`duraagent-harness-extensions-github-copilot` distribution owns its adapter,
SDK dependencies and provider-specific login entrypoint. Hosts select trusted
registration functions explicitly; clients cannot select import paths.

Acceptance MUST build real wheels and exercise them in fresh environments outside
the checkout, without editable installs or source-path injection. The same pure
Harness behavior scenarios MUST pass with only the Harness distribution, its declared
dependencies and test tooling installed. Passing cross-package integration tests
in a fully populated workspace does not establish independent installation.

### ARC-005 — Builtin capabilities are ordinary extensions

Inquiry tools and tool-execution approval MUST live in the independent
`duraagent-harness-extensions-builtin` distribution, importing only public Harness
contracts. Harness MUST NOT import it or special-case an inquiry tool's name.
Removing builtin MUST leave ordinary model/tool execution and derivation usable.
Builtin supplies tool schemas and approval rules; a host supplies the human-facing
executor and delivers an ordinary Tool response. Neither core Question/Answer
records nor a separate approval engine belong in the Harness.

## Ubiquitous language

These terms describe the problem, not the software that implements it. Each term
exists to express a required distinction; the last column identifies the rules
that need it. Class names, fields, storage mechanisms and execution infrastructure
do not belong in this vocabulary.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Profile | Reusable instructions and choices of model and available tools. It describes how a Session should work; it is not an ongoing interaction. | PRO-001, PRO-002 |
| Session | The Agent Session: the event-sourced aggregate owning a continuing interaction, its Agent Inbox, fixed agreements, complete facts and current work. One instance represents one immutable version; historical ownership does not require resident historical Call entities. | SES-001, SES-006, PRO-002, CAL-001 |
| Agent Inbox | The Session-owned receiving boundary for all inputs addressed to that agent interaction. Every Session has exactly one, including when empty or idle; receipt is distinct from processing and does not establish Call completion. It is not a shared Runtime mailbox or a second history. | SES-006 |
| Event | An immutable, identified Session fact. An uncommitted candidate has no durable authority. A fact may leave Call lifecycle fields unchanged while extending history and advancing the Session version. | EVT-001, EVT-004, SES-002 |
| Input event | An Event recording admitted user input, an execution report or an external notification. Admission records the fact and pending processing together; receipt is not final completion. | EVT-003, RUN-001 |
| Current work | The Calls and relationships of the unfinished processing segment, including completed Calls still needed within it. It is derived from Session facts, not a second source of truth. | SES-005 |
| Quiescence | All work in the current segment is settled, with no pending conversation input, unmaterialized suggestions or required continuation. Waiting for reports, retry, derived work or a new turn budget is not quiescence. | SES-005 |
| Call attempt failure | A known invocation failure under an existing Call identity, distinct from that Call's Final result. It remains visible even when the Call can be retried. | EVT-004, RUN-013 |
| Retry arrangement | An accepted decision to retry the same Call no earlier than a recorded time. It is recoverable intent, not a new Call, lifecycle status or mere progress message. | EVT-005, RUN-013 |
| Call | Collective term for Model Call or Tool Call: requested work owned by a Session with fixed intent and at most one Final result. It does not imply a common entity class or interface. | CAL-001, CAL-002 |
| Call request | An Event establishing a Call and fixing what it must do. It does not establish that the work has been performed. | CAL-001, CAL-002 |
| Model Call | A Call asking a model to respond. Its response may include Model tool calls. | CAL-004, MOD-001 |
| Model tool call | A model's suggestion to use a tool with particular input, identified within that Model Call's response. Accepting it establishes a distinct Tool Call and preserves its origin. | CAL-002 |
| Model response metadata | Provider-reported response identity, model and input/output token totals retained with a model report and its Final result; not lifecycle state or telemetry schema. | MOD-004 |
| Tool Call | A Call asking a tool to perform an action. A Model tool call alone does not authorize or deliver that action. | CAL-002, CAL-003 |
| Call start | The Event beginning execution of an established Model or Tool Call under a stable Call identity. A Tool start also fixes the result schema and deadline. It does not duplicate requested work or prove completion. | CAL-003, CAL-005 |
| Tool response | An executor's reported outcome for a Tool Call's Call identity, requiring validation and acceptance before it establishes a Final result. It is an input value, not another Call state. | CAL-003, CAL-004 |
| Call status | The accepted progress position: before execution, executing, or completed. Completed requires a Final result; blocking is derived separately. | CAL-005 |
| Derivation | A new Call's immutable source: source Call, source status, bound processing point and local key. It expresses provenance and result routing, not nested ownership. | DEP-001, DEP-002 |
| Waiting for derived calls | A before/executing Call cannot cross its current processing position while work derived there is unfinished. Completion removes this blocker; the receiving point still interprets the result. | DEP-003 |
| Final result | The accepted success with returned value or failure with reason. It completes exactly one Call and cannot be replaced. Failure also satisfies waiting for that Call to finish. | CAL-001, CAL-004, DEP-003 |

Use these terms in the domain diagram and behavior scenarios. Do not introduce a
second concept merely because an implementation uses a different name. The
execution/recovery diagram describes Harness execution mechanisms; its participants
are not additions to the domain vocabulary.

The shared lifecycle is **Call request -> Call start -> Final result**, for both
Model and Tool Calls. A rejected request may complete without starting.
Model tool calls belong to model output; Tool responses belong to executor input.
Neither is an additional lifecycle stage or an entity owned by Call.
The request is the authority for tool name and arguments; Session binding fixes
the tool version. Start references the existing Call identity and, for Tools, records the result
schema and deadline. It does not carry a second copy of the requested work.

Derivation records where work came from; it does not
make the source its aggregate owner. An inquiry obtains a result; an approval
Interceptor interprets it. These are builtin semantics, not special core transitions.
Durable recovery handles interrupted execution without a separate domain
uncertainty state or a domain confirmation command.

In particular, a Session is not an HTTP/WebSocket connection; a Call is not an
HTTP request; and a Final result is not a successful transport response.
`SessionResource` serializes the aggregate's current data, not a client read model
or an additional Session status. A Service request rejection is distinct from a failed
Model/Tool Call. Harness post-commit observation is best-effort (EXT-006), not an
implicit WebSocket delivery or replay guarantee.

## Ownership and model boundaries

Session is the sole aggregate root. Its complete ordered Event stream is the
authority for one interaction; the Event store retains that stream. Session
materializes the current work as independent ModelCall/ToolCall entities, not
temporary wrappers interpreting fragments of history. Calls have no independent
repository. Each Call owns its lifecycle rules; Session owns ordering, cross-Call
relationships, quiescence and atomic acceptance.

Each Agent Session owns exactly one Agent Inbox. The Inbox belongs to the Session,
not to its Runtime residency, a Client connection, a Call or an input source.
It unifies user input, explicit resume, execution reports and external notifications
for that Session. Its accepted inputs are facts in the Session's complete history;
pending processing is not a separate stream of non-domain messages. The Inbox is
a domain concept, not an independent aggregate or a requirement for a queue object
inside each immutable `Session` version. Runtime ports and infrastructure implement
its durable admission, processing dispositions and activation.

The aggregate, client timeline and ModelInput are different interpretations of
the same facts. A record need not change Call status to belong to the domain.
Neither current-work retirement nor model-input filtering deletes history.
These distinctions require no separate projection service, conversation database,
Command hierarchy or common Call entity base.

Events record facts; value objects describe choices, bindings, origins and report
payloads without independent lifecycles. Record inheritance does not imply entity
inheritance. A source relationship is provenance and result routing, not nested
ownership. Status and waiting are observations of accepted facts.

The numbered requirements below define transitions and routing. Execution invokes
capabilities and persists transitions; Runtime coordinates Sessions. Interceptors
belong to extension contracts, while concrete rules and payloads belong to their
extensions. None can bypass the domain's acceptance rules. Session holds no database connection,
executor, lease, background task or model-input representation.

## Event and Session requirements

### EVT-001 — Ownership and identity

Every event MUST identify its Session before storage. Serialization MUST preserve
business identity and causal references without a storage envelope. A Session MUST
reject foreign events and duplicate event identities; Call events MUST identify
their operation. Causation, correlation and derivation MUST remain distinct.

### EVT-002 — Persistable values

Durable event payloads and tool arguments MUST be finite JSON values. Invalid
numbers MUST be rejected, not silently converted to null. A model-proposed tool
call MUST have a nonempty identity before its output can be committed.

### EVT-003 — Unified event ingress

Every input to execution MUST be an Event with a stable identity: user input,
model output, tool output and external-system notifications. Report payloads may
remain value objects, but they MUST NOT use an untracked non-event admission path.
Transport-specific commands normalize into the addressed Session's Agent Inbox.

Ingress MUST validate ownership, source authority, identity and applicable fixed
result constraints before durable admission or activation. It may read persisted
state and reuse domain validation without executing the Session. Invalid admission
MUST leave history, pending work and readiness unchanged.

Admission MUST atomically record the normalized Input event in Session history,
its pending-processing disposition and recoverable activation intent. All inputs
admitted through the Agent Inbox are domain facts; queue rows and delivery metadata
implement the Inbox rather than define its meaning. The same payload need not be
stored twice. Processing MUST NOT append that input a second time.
Processing-generated facts and acknowledgement
MUST commit atomically; an admitted input that cannot be acted on MUST receive an
explicit durable disposition, not disappear or retry forever.

A report Event establishes receipt, not a Final result. Before, after and result
commitment remain separate decisions. The external ingress MUST NOT accept
arbitrary starts, final results or host-generated process facts from a caller.
`ExternalInputEvent` is a first-class actionable Input event: admitting one through
the owning Session's Agent Inbox wakes the Session, makes it non-quiescent until
served by a subsequent root Model Call, and participates in `ModelInput` projection
alongside `UserInputEvent`.

### EVT-004 — Complete Session facts and selective projections

Session history MUST retain all admitted inputs, accepted Call transitions,
extension contributions and user-visible execution facts, including known request
attempt failures and retry arrangements. A fact MUST NOT be discarded because
it changes no lifecycle field or is excluded from ModelInput. Every accepted
record advances the same ordered stream version. Clients MUST be able to recover
these facts through ordinary history and live committed-Event subscriptions.

CallAttemptFailedEvent records a started Call's observed invocation failure with
a nonblank, safe reason. It MUST NOT itself complete the Call or invent a result.
Descriptive facts retain identity and causal attribution. Raw network packets,
credentials and implementation exception objects are not Session facts.
Unknown Event types MUST be rejected; known descriptive extension payloads may
be preserved without interpretation, never mistaken for lifecycle operations.

### EVT-005 — Retry intent and replay

CallRetryScheduledEvent MUST reference the preceding CallAttemptFailedEvent as its
cause, identify that same unfinished Call, and record a timezone-aware `retry_at`.
There may be only one arrangement per failure. A new failure replaces the current
attempt failure and clears its prior retry arrangement; existing facts stay intact.
Retry does not create another request or start. An accepted definitive report
supersedes retry eligibility; final completion clears current retry work.

Applying historical facts MUST reconstruct the accepted arrangement without
re-running today's policy or reading the wall clock. Execution checks the due time
and evidence before invoking. The baseline does not mandate an automatic retry
policy; if an observed failed attempt is retried, its arrangement MUST be recorded
before the retry. A crash without an observed outcome still follows RUN-003.

### SES-001 — Creation and fixed configuration

A Session MUST begin with exactly one creation event. Its identity, configuration,
binding and metadata MUST be recoverable from that event. Later input MUST NOT
replace its creation configuration.
Global defaults and Session overrides are resolved before creation; the accepted
effective settings MUST be detached from both inputs. There is no live configuration
mutation. Changes to global or schema defaults affect new Sessions, not saved ones.
Restoration distinguishes replay-breaking binding invariants from mutable runtime
capabilities: saved Sessions preserve their accepted choices and required contracts
while tolerating compatible host capability additions and non-breaking metadata updates
under EXT-003.

### SES-002 — Atomic transitions

Deciding new facts and applying recorded facts are separate responsibilities.
Domain operations prepare candidates; applying a batch MUST either produce a
fully valid next Session version or reject the batch. The original Session MUST
remain unchanged in both cases. Replay MUST reject the same structurally invalid
event sequence as incremental application, without rerunning current policy.
Session MUST enforce cross-Call consistency, not only the validity of individual
Call transitions. A source failure and the required causal failures of queued
work form one atomic transition; an incomplete prefix of that batch is not an
accepted aggregate snapshot. Candidates MUST NOT be published as committed state
or used to initiate effects until persistence succeeds. A stale version or lost
execution authority requires reload and reevaluation, not reuse of an old decision.

### SES-003 — Isolated observations

Mutating an input object or a returned history, configuration, metadata, Call,
relationship or tool-input value MUST NOT change that Session version, committed
facts or another prepared Session. Isolation MUST include nested JSON and entity
relationships; freezing only an outer object is insufficient. Old Call references
MUST continue to observe their old Session version. A separate Session DTO is not
required, and these guarantees do not constitute a malicious-code sandbox.

### SES-004 — Replay equivalence

For every committed batch boundary, replay and incremental application MUST yield
equivalent version, configuration, current work, derivations and outcomes.
Replay MUST NOT invoke Providers, tools, interceptors or event observers.
Capability compatibility is checked when restoring execution, not when replaying
facts or inspecting history. Restoration compatibility validates replay-breaking
invariants rather than requiring exact equality of mutable runtime capabilities.

### SES-005 — Current work and quiescence

Session MUST materialize and own the Calls of its current unfinished processing
segment. `Session.call` and `Session.calls` expose these entities, not reconstructed
historical Call wrappers. Request, start and result are entity state; status is
derived from those values, and relationship queries belong to that same version.
Tests MUST assert semantic state and isolation, not object identity or caching.

Completed Calls MUST remain available while their segment has outstanding input,
derived work, unmaterialized tool suggestions or required conversation continuation.
In particular, a completed local model or inquiry remains readable by its recipient.
Unserved admitted `UserInputEvent` or `ExternalInputEvent` records beyond the last
root `ModelCallRequestEvent` boundary keep `Session.quiescent` false and cause
`Session.next_request()` to propose a new root `ModelCallRequestEvent` once any
active work, unmaterialized tool calls and required tool-result continuations settle.
At quiescence the segment's Call entities are retired together; `calls` is empty.
This does not delete their Events, free their identities for reuse or reopen their
results. A later input creates new work with the same Session agreements.

Quiescence is derived, not a separately written Session status, cleanup Event,
turn entity or runtime-idle signal. Approval waits, delayed retry, external
receipts, exhausted turn budgets, shutdown and eviction MUST NOT retire work.
History and the original model-request boundaries remain available after retirement.

### SES-006 — Session-owned Agent Inbox

Every Agent Session MUST own exactly one logical Agent Inbox from creation,
including when it has no inputs. `Session` and Agent Session name the same aggregate.
The Inbox MUST share its owner's Session identity and lifetime; it MUST NOT be
shared between Sessions or recreated as a different Inbox on activation or restart.

All Input events addressed to a Session MUST enter its Agent Inbox under EVT-003.
Input ownership, receipt identity and pending processing MUST be isolated by Session:
admitting, retrying or acknowledging an input in one Inbox MUST NOT modify another
Session's Inbox or history. The same event identity in different Sessions MUST NOT
cause cross-Session deduplication. An input whose Session differs from the addressed
Inbox MUST be rejected without changing either Session.

Receipt MUST durably establish the Input event in the owning Session's history
before processing. Acknowledgement removes the pending-processing obligation,
not the receipt fact or its deduplication identity. An empty Inbox does not imply
Session completion or absence of current work. Idle retention, process restart and
current-work retirement MUST preserve Inbox ownership and any pending inputs.
RUN-001, RUN-002 and RUN-012 define the durable mechanisms; they do not make the
Agent Inbox a Runtime-owned mailbox or a second Event history.

### SES-007 — Durable Session metadata updates

`Session.metadata` MAY evolve durably after creation through
`SessionMetadataUpdatedEvent`, without mutating fixed creation configuration or
execution binding (`SES-001`), without entering the Agent Inbox (`SES-006`), and
without waking Session execution. Each `SessionMetadataUpdatedEvent` carries a
finite JSON object (`EVT-002`) applied as a shallow merge onto `Session.metadata`:
non-null values add or overwrite keys, `null` (`None`) removes keys, and omitted
keys remain unchanged. Replay and incremental application MUST yield identical
detached metadata (`SES-003`, `SES-004`). Replaying an update with an already
committed `event_id` and identical metadata payload MUST be idempotent; reusing an
existing `event_id` with a different payload MUST be rejected.

## Profile and binding requirements

### PRO-001 — Configuration, not execution

Profiles MUST be usable as instructions, model choices and named tool choices
without files, resource loaders or a Runtime. Repeated tool choices MUST be
rejected. File provenance, skill/command documents and extension assembly are
not Profile domain responsibilities. Extension selections obey EXT-001.

### PRO-002 — Bound execution

Session restoration MUST preserve effective configuration and reject incompatible
execution bindings. Binding comparison MUST preserve JSON type distinctions.
Application metadata MUST NOT act as execution binding. Creating another Session
from changed defaults MUST NOT change an existing Session.
Changing Profile defaults, including instructions and model choices, MUST NOT
by itself prevent restoration: the stored Session choices remain authoritative.
Compatibility concerns the tools, interceptors and execution extensions required
by that Session, not equality with today's template. Binding MUST NOT duplicate
the template as a second authority over those choices.

## Call requirements

### CAL-001 — Identity, family and finality

A Call MUST refer to a committed request. Its progress events MUST match its
Session, operation and model/tool family. A Session MUST NOT start another root
while one is unfinished. A Call with a Final result MUST NOT accept another
status transition or be reopened. A completed result may cause new Calls without
reopening its source.
Session owns aggregate reconstruction and supplies materialized current Calls.
Querying a Call MUST preserve accepted history and identities. A Call may query
its owning Session's relationships, but MUST NOT independently replay an event
fragment, maintain a second aggregate or decide cross-Call consistency.
Session supplies a Model Call for an accepted model request and a Tool Call for
an accepted tool request. Each concrete entity exposes its own request and result
types and independently validates its identity, start and finality rules.
ModelCall MUST NOT interpret tool derivation provenance, result schemas or deadlines.
ToolCall MUST NOT interpret model response content or tool suggestions.
They have no common entity base, protocol or mixin. Session and execution APIs
that handle either kind use the explicit `ModelCall | ToolCall` union.

### CAL-002 — Stable requested input

A model-derived tool request MUST preserve the originating Model Call, model-supplied
tool call identity, tool name and arguments. The model-supplied identity is unique
within one Model Call response, not across the Session. Distinct responses MAY reuse
that identity. Each accepted model tool call MUST establish its own Session-unique Call
identity and MUST NOT establish a second Call when accepted again. Call identity
does not have to equal or differ from the model-supplied text; their scopes differ.
The request's Derivation is the sole source relationship: its source identifies
the Model Call and its local key preserves the model-supplied tool call identity.
Requests and results MUST NOT carry additional copies of that source pair.
A Call start or derivation MUST preserve the requested input.
Attaching a derivation MUST NOT rewrite the proposed work.

### CAL-003 — Shared execution start and Tool responses

Model and Tool Calls MUST use the same Call start contract. A Call MUST NOT start
twice. Request, start, response and final result MUST refer to the same Session-scoped
Call identity; starting work MUST NOT allocate a separate execution identifier.
A Tool start MUST fix a result schema and optional deadline; a Model start MUST NOT
carry Tool-only result constraints. The start references the accepted request
without duplicating its tool name or arguments.
A Tool Call MUST NOT finish successfully before Call start. Failure before
execution start is valid. A Tool response MUST match a started Tool Call in its
Session and satisfy its result schema and authoritative receipt-time constraints.
Both successful and failed executor responses require an accepted start and receipt
time. Internal rejection or expiry may fail work without an executor response.
Report correlation MUST use the Session and Call identities, not an Event identity.

### CAL-004 — Outcome meaning

A successful model result MUST contain content, which may be empty when proposing
tools; a failed model result MUST contain an error and no model output.
Unknown tool outcomes MUST NOT enter history as Final results. Success and failure
are the only final outcomes; unknown is not a valid outcome label.
Tool responses and model responses are reports, not Final results. Validating or
staging a report MUST NOT itself finish the Call. Usage/telemetry fields are not
part of this outcome invariant. A successful inquiry may return a negative
decision; that is still successful information collection, not approval of
the source Call.

### CAL-005 — Status and completion

A Call's status MUST be `before`, `executing` or `completed`. An accepted
Call start advances either family to `executing`. Rejection may
complete it directly from `before`. Successful completion of either family requires
an accepted start. Every completed Call MUST have an accepted
Final result, and accepting that result MUST make it completed. A missing result
MUST NOT be interpreted as failure, success or completion.

Blocking MUST be derived from outstanding work addressed to a before/executing
processing point, not a
separately written waiting status. Process interruption MUST NOT introduce an
`unresolved` domain status. Durable runtime evidence determines safe recovery.

## Derivation and continuation requirements

### DEP-001 — Valid derivation

A derived request MUST identify an already accepted source Call in the same
Session, its status at derivation, a processing point and a nonblank local key.
It MUST NOT source itself, an unknown/future Call or a foreign Session.
Core MUST NOT require an ordinary Event or Question as a separate prerequisite.
Call-to-Call derivation is the baseline; arbitrary dependency expressions and
parent/child ownership are not part of it.

### DEP-002 — Stable processing coordinates

The source Call, source status, processing point and local key identify one
logical derivation position. Re-entering that position with the same requested
work MUST resolve to the original request/result. Different work at an occupied
position MUST be rejected. Proposal/Call identity allocation is not the
definition of work equality. Different sources or processing points may reuse keys.
The source position MUST remain immutable after acceptance.

Before processing points identify bound interceptors; execution points identify
bound execution handlers/wrappers; after processing points (`after:<id>`) identify
bound after interceptors while the source Call is still executing with a staged
report. The `result` point on a completed Model Call
uses the original Model tool call identity as its local key. One point may derive
multiple Calls. The same mechanism MUST support Model-to-Model, Model-to-Tool,
Tool-to-Model and Tool-to-Tool work; no inquiry-specific dispatch rule is allowed.

### DEP-003 — Derived blocking and local result routing

Accepting a before/executing derived request alone MUST block the source's
advancement; no second wait Event or source-state write is required. Every
unfinished Call derived at that position blocks progress. Success and failure
both remove that Call's blocker; neither automatically decides the source outcome.
Completion of all currently registered work allows reprocessing, not automatic
execution or completion of the source.

Before resumption MUST re-evaluate the ordered before chain with processing-point
local results. Execution resumption MUST keep the original Call identity and accepted
start and MUST NOT re-run before interceptors. When an after interceptor derives work
against a staged report, completion of those derived Calls MUST re-enter finalization
using the retained staged report without re-invoking the executor or re-running before
interception. Results MUST NOT leak to unrelated
processing points or the conversation. Completed-result derivations MUST NOT
block or reopen their source; the result recipient advances subsequent work.

A result-derived Call inherits its source result's recipient: either the Session
conversation or an existing before/executing processing point. This rule also
applies when a processing-local Model Call proposes tools. Those proposals and
their unfinished Calls remain outstanding work for that same recipient, including
the interval before requests are materialized. They MUST NOT reopen the completed
model, leak into conversation input or let the receiving processing point advance
prematurely. The origin remains the actual producing model's `completed/result`
position; no synthetic ownership or additional waiting record is introduced.

### DEP-004 — Admission and reconstruction of derivations

Request admission MUST validate source status and bound processing identity
against current accepted history under execution authority. A stale before
proposal MUST NOT be accepted after the source has started or completed. Status
and point mismatches MUST be rejected; completed `result` work requires an
accepted matching result/proposal.

Replay MUST reconstruct blocking and result routing from requests and results
alone. A processing point may register a batch incrementally only if re-entry
can reconstruct missing requests using stable keys. The source MUST be
re-evaluated to register remaining work before it can advance. This removes
request/wait double writes, not execution fences or atomic individual commits.
Cycles are invalid; an unbounded chain of new Calls is not necessarily a cycle.

### DEP-005 — Inquiry result identity

Inquiry is an ordinary Tool Call. Its receipt MUST match Session, Call,
execution start, result schema and receipt-time constraints. Wrong or duplicate
conflicting replies MUST NOT complete it or unblock its source. A valid negative
answer may successfully complete inquiry; only the approval rule interprets it.
No QuestionEvent, AnswerEvent or question-specific dependency is required.

### DEP-006 — Failure and unconsumed derived work

Failure is not cancellation of outstanding execution. Session MUST reject source
failure while any unfinished work addressed to it, including work reached through
queued intermediaries, has an accepted Call start. Such work
must finish under its existing Call identity before the source may fail.
No synthetic failure may stand in for an already delivered effect.

An accepted local Model result's unmaterialized Model tool calls also prevent source
failure. Materialize those proposals before deciding which registered Calls can
be abandoned; source failure MUST NOT silently discard accepted proposed work.

Once all remaining blocking work is queued and undispatched, source failure MAY
abandon it with explicit failed results. Each abandoned Call's failure MUST name
its receiving source's failed result as its cause. Session owns this failure
closure; execution requests and commits it. The source failure and all
required causal closures MUST be accepted atomically; omission of any unfinished
addressed work rejects the whole batch.

These relationships follow immutable result recipients, recursively, not a
parent/child ownership tree. A result-derived Tool may therefore be abandoned
because its receiving source fails, even though its producing Model already
completed. It MUST NOT be abandoned merely because that producing Model is
completed. Completed results remain unchanged and no delivered effect is rolled
back. All Calls remain owned by Session.

## Model provider requirements

These requirements govern model discovery and the execution-side projection used to invoke a
Model Call. `ModelInput` and `prepare_model_input()` belong to Harness execution, not
the domain model. Execution reads accepted Session facts, request boundaries and
recipient relationships to construct the input; neither Session nor ModelCall
depends on this representation. Providers translate it into their wire format.

### MOD-001 — Bounded conversation input

Conversation model input MUST contain only the selected conversation events through
the model request's committed boundary: admitted `UserInputEvent` and
`ExternalInputEvent` records, together with root conversation `ModelResultEvent`,
`ToolCallRequestEvent` and `ToolResultEvent` records. Before/executing derived model input MUST use an explicit
prompt rather than inheriting the root conversation implicitly. Both MUST carry
Session settings and the effective tool catalog. Extension events and
processing-local output, report arrivals, attempt failures, retry arrangements and
turn notifications MUST NOT leak into conversation input. Inclusion is an explicit
semantic selection, not all history minus a few known technical Event types.
Prepared conversation history includes the accepted Tool requests needed to pair
results through their Derivation. Each request must match the pending model tool
call's source, name and arguments. Requests supply correlation, not extra model
messages. Tool-result pairing uses the originating Model Call and model-supplied tool
call identity, not an assumption that the latter is a Session-wide Call ID.

`prepare_model_input(request, session, tools, *, projectors=())` constructs this
base `ModelInput` and then runs registered `ModelInputProjector` hooks in
deterministic declaration order (extension declaration order in `Composition`, then
projector order within each extension). Extensions MAY contribute to system prompt
composition, conversation history projection (filtering, windowing, summary
substitution), and dynamic tool catalog disclosure within the Session's authorized
tool catalog.

### MOD-002 — Complete, stable input

Model input MUST reject mixed Sessions, duplicate identities, unmatched or missing
tool results and nonfinal reports. A suspended model Call's input MUST remain
stable across replies and later input. When a before interceptor durably overrides
model settings on `CallStartedEvent`, `ModelInput.model` MUST reflect that accepted
override rather than re-evaluating before policy; otherwise it uses `Session.config.model`.
Interceptor checks MUST NOT silently alter fixed input. ModelInput MUST be
constructed at the terminal model-invocation boundary, not precomputed for before
or after interception or persisted inside Session/ModelCall. For invocation, a Provider receives
only that prepared input and stable Session/Call identity; wrappers above the
Provider retain the ability to derive work and re-enter.

Each `ModelInputProjector` MUST be a synchronous, pure projection receiving detached
copies of `(session, request, model_input)` and returning a `ModelInput`. Projectors
MUST NOT mutate persisted `Session.history` or fixed request inputs; projections are
execution-side views only and are never persisted to `Session.history`. After every
projection stage, Harness MUST revalidate `ModelInput` and reject any projection
that returns a non-`ModelInput`, introduces foreign-Session or malformed conversation
events, violates conversation/processing-local separation or drops a local prompt,
alters `model` settings, or introduces duplicate, altered, or unauthorized tools
outside the Session's bound tool catalog.

A new root Model Call MUST NOT be accepted while the preceding root model's
Model tool calls remain unrequested or unfinished.
When `prepare_model_input()` projects a settled model tool-call batch, it MUST emit
each `ToolCallRequestEvent` and its matching `ToolResultEvent` in the deterministic
order declared by the originating `ModelResultEvent.tool_calls`, regardless of the
wall-clock order in which concurrent tool executions completed. Any `UserInputEvent`
or `ExternalInputEvent` admitted while that batch was in progress MUST be placed
after the settled batch in admission order.

### MOD-003 — Discoverable models and provider-instance identity

`Provider.models()` asynchronously queries the models available through its configured
integration. `Runtime.models()` aggregates the globally configured composition's
provider contributions without creating, replaying, activating or
advancing a Session. Each `ModelDescriptor` contains nonblank `provider_id`,
`provider_type`, `vendor` and `model_id`. Provider type identifies an adapter kind;
provider ID identifies a configured logical instance, not a Runtime, process or Python object.
Hosts MUST assign distinct, stable IDs to independently configured instances, including
instances of the same type. Multiple Runtimes may share one configured instance.

`ModelDescriptor.name` is the canonical unique selector: percent-encode each UTF-8
component of `(provider_id, vendor, model_id)` separately, leaving only URI-unreserved
characters unescaped, then join with `/`. Embedded separators and literal percent signs
MUST NOT cause collisions. Provider type remains separate metadata; it is not a substitute
for instance identity. Composition MUST reject duplicate provider IDs, including
across different adapter types. A catalog MUST reject duplicate selectors and
descriptors whose provider ID or type differs from their contribution, rather than
choose an arbitrary entry. Query failure MUST remain an explicit error, not an empty catalog or a
static fallback.

Clients may select a returned name for `ModelSettings.name`. The domain retains this
opaque, fixed choice; creation, inspection and replay MUST NOT query model availability.
Catalog changes do not rewrite Session choices or retry identities. Concrete adapters
must resolve the selected instance, vendor and model exactly, or reject invocation;
they MUST NOT silently change vendor, provider instance or model.
Catalog data is execution-environment information, not Session domain state or history.
At the terminal invocation boundary, execution MUST require a canonical selector
and resolve its provider ID from this Session's accepted composition. Unknown IDs,
malformed encodings and alternate spellings MUST fail explicitly before Provider
invocation. There is no first-provider, adapter-type or alternate-model fallback.
Provider implementations remain responsible for exact vendor/model availability
validation. Discovery and invocation use the same ordinary contribution mechanism.

### MOD-004 — Reported response metadata

Model reports and Final results MAY retain `ModelResponseMetadata`: optional
`response_id`, `model`, `input_tokens` and `output_tokens`. Present identities MUST
be nonblank text; present counts MUST be nonnegative integers, not booleans.
Missing values MUST remain absent, distinct from a reported zero. An adapter MUST
NOT replace an absent response identity/model/usage with SDK-generated defaults,
the requested model, an estimate or fabricated counts. Aggregating explicitly
reported disjoint token categories is permitted. Stop reasons, when present, MUST
be nonblank text and survive finalization.
The same validated values MUST survive report admission, staging, finalization,
encoding, replay and client-visible history. Metadata does not alter outcome
meaning or authorize finalization. It contains no SDK objects or telemetry fields.
A valid but nondefinitive response rejected by execution MUST retain its reported
metadata and stop reason in the failed Final result and invocation observation.
This evidence MUST NOT accept partial output as success, execute its tool proposals
or retain that rejected content in the failure evidence.
Known rejected evidence takes precedence over a later wrapper's exception category,
including timeout or connection failure. Without a validated response, recoverable
invocation failures retain the retry behavior defined by RUN-013.

## Execution mechanism

These are Harness execution responsibilities, values and ports, not new domain
entities. Their members are defined in the execution contracts class view and
reused by execution activities and interactions. They use the `mechanism` evidence
marker alongside the separate extension interface vocabulary.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| SessionExecution | Drives one bounded Session turn, advances selected ModelCall or ToolCall work, stages reports, commits accepted facts and recovers from durable evidence; does not own domain state or coordinate multiple Sessions. | RUN-002, RUN-003, RUN-006 |
| ModelInput | Execution-side input projected from accepted Session facts for one Model Call; carries bounded history or a local prompt, settings and tools. Reconstructible, not a persisted domain record. | MOD-001, MOD-002 |
| Provider | External-model port exposing available models and executing prepared input with stable Session/Call identity; it neither reads the aggregate nor derives work. | MOD-002, MOD-003, RUN-010 |
| ModelDescriptor | Available model coordinates and canonical selector, separating configured provider instance identity from adapter type; not domain state. | MOD-003 |
| ModelInvocation | Detached terminal observation input containing the accepted request, prepared ModelInput and selected provider identity/type. No continuation or authority. | EXT-010 |
| ToolInvocation | Detached terminal observation input for a local handler, with request, definition and an actual model-supplied tool-call ID when available. External waits do not enter this boundary. | EXT-010 |
| InvocationResult | Detached completion information: a validated report and/or original exception class name and cancellation flag, never the exception object or traceback. A rejected nondefinitive response retains only neutral failed evidence. | EXT-010 |
| RuntimeStore | Harness storage port extending Session history with a persisted identity directory, durable input, turn accounting, report staging and fenced atomic commitment. | RUN-002, RUN-006, SVC-006 |
| TurnState | Durable turn identity, charged attempt count, in-flight Call identities and exhaustion; not a domain Session status. | RUN-006, RUN-014 |
| StagedResult | Durable definitive Report paired with the input acknowledgement handle consumed by final commitment. | RUN-002 |
| Report | Model output or a Tool response supplied to result processing; distinct from an accepted Final result. | RUN-002 |
| ExecutionPoint | Execution-bound identity, version, hook, phase and position supplied with a Session version and Call identity. Carries no copied request, start, result, derived Calls or ModelInput. | EXT-004, EXT-005 |
| RetryDecision | Execution-side classification of an invocation failure (`retryable`, optional `retry_at`, optional `reason`) returned by a `RetryPolicy`. | RUN-013 |
| ToolExecutions | Port for claiming local Tool execution and retaining its definitive outcome across interruption. | RUN-003 |
| ToolExecution | Durable claim or completed effect evidence, including the original receipt time; not the Call's domain status. | RUN-003 |

## Durable execution requirements

These are Harness execution and runtime-coordination contracts preserving the
domain, not responsibilities of the Session aggregate or additional domain states.
The stable `RUN-*` identifiers cover both roles; they are not directory names.

### RUN-001 — Durable event admission

Input events admitted through a Session's Agent Inbox MUST survive a new Runtime
instance in the complete Session stream, even before execution processes them.
Retrying the same event identity MUST be idempotent and preserve the first accepted payload.
Admission MUST retain event identity even after consumption. Call identity
and event identity are distinct: several events may relate to one execution.
Admitted input and reports MUST NOT be confused with committed Call completion.

External inquiry answers use ordinary tool-report Input events in the same Agent
Inbox (RUN-007), not a separate core answer mailbox or question command. Admission MUST atomically leave
recoverable activation intent; a volatile notification alone is insufficient.

### RUN-002 — Atomic final commitment

Execution output MUST enter the same durable Event admission path before
post-execution interception. Staging references the already recorded report;
the executing Session version MUST include its receipt fact without completing
the Call. Final
commitment MUST atomically include contributed Events, the Final result and Agent Inbox
acknowledgement. Failed commitment MUST NOT leave partial final events or convert
a persistence failure into an execution failure.

### RUN-003 — Recovery without known-effect repetition

A staged model result or completed tool ledger result MUST be reused rather than
re-executed. Tool delivery MUST be committed before a consumer runs. Repeated
resume of a completed interaction MUST NOT create more work.
Recovery MUST first inspect accepted history and durable execution evidence.
An unstarted request resumes ordinary pre-execution progress; a started local
tool with no claim may be claimed and executed for the first time. A started
external tool without a receipt remains pending. Incomplete derivations remain
blocking; completed derivations permit the correct processing point to resume.
Recorded reports MUST be preserved while derived work advances; their availability
does not authorize finalizing a still-blocked source.
An interrupted execution without a recorded report is retried using the same
Call identity and immutable input under RUN-010, not a new logical execution.

### RUN-004 — Interruption is an execution concern

Interruption MUST leave the same unfinished Call recoverable through durable
execution evidence without a separate domain status. Recovery MUST reuse recorded output and retain fixed
input, derivations and accepted execution start. No completed Call may lack a result.
External systems/tools are required to honor the idempotency contract in RUN-010.
Harness trusts that contract: a lost response permits retry with the same Session
and Call identities, without an additional manual confirmation or uncertainty gate.
Recorded output is still reused instead of requesting execution again. Harness
does not prove an external implementation's compliance or promise idempotency
when that implementation violates its contract.

### RUN-005 — Exclusive execution authority

Only a current lease owner may commit protected transitions or claim tool
execution. Another owner MUST NOT advance the same Session concurrently. Loss of
authority MUST prevent further commits. Lease release MUST allow subsequent work.
This does not promise exactly-once effects in an external system.

### RUN-006 — Bounded, resumable progress

A processing turn MUST respect the Session's operation bound and stop when no
eligible work can advance.
The bound counts Call-advancement attempts, not only Final results. Eligible
derived work may continue within that bound; external receipts and execution-layer
recovery constraints suspend the run when no eligible work can advance.
Reaching the bound MUST commit one user-visible `TurnLimitReachedEvent` for that
turn and enter idle, preserving unfinished Calls. This is an informational Event,
not an input, a failed Call result or an instruction to schedule another turn.
Its publication, duplicate delivery, observer callbacks, activation hints and
old unfinished work MUST NOT wake the Session by themselves.

An explicit resume is a new `ResumeRequestedEvent`. It, a new user prompt or
another newly admitted Input event permits a new turn with a fresh budget.
An event already consumed/accounted for by the stopped turn, including that
turn's own execution reports, MUST NOT be reused to reset its budget. Identical
input retries do not grant another turn. Unconsumed events arriving during the
last advancement or concurrently with the limit commit MUST remain eligible;
the stop boundary MUST NOT consume them merely because they have arrived.

Turn identity, charged attempts and the exhausted boundary MUST be durable or
reconstructible under execution authority. Notification and exhaustion MUST be
committed consistently: recovery may finish the interrupted attempt and record
its notification, but MUST NOT start another advancement or duplicate the
notification. Eviction, restart and lease changes MUST NOT reset the budget.
An interrupted attempt is recovered within its original budget slot, not charged
twice. Restart without a new eligible input preserves idle after the limit;
restart with pending new input may begin a new turn.
A normal run return MUST NOT be interpreted as proof that every Call succeeded.
Definitive execution errors MUST propagate and remain visible as failed outcomes.
Reselecting concurrently admitted evidence within an interrupted advancement MUST
retain its original reservation rather than charge another attempt.
This also applies when a claim reveals completed tool output after an earlier
read miss.
Runtime idle does not imply domain quiescence (SES-005).

### RUN-007 — Atomic Tool response acceptance

A tool-report Input event MUST be validated against the pending Call start
before acceptance. Its payload is a Tool response, not a committed Final result.
The store MUST stamp receipt time; a supplied timestamp is not authority.
Identical retries MUST remain idempotent and conflicting replies MUST be rejected.
An accepted timely reply MUST remain valid if processing happens after expiry;
a late success MUST NOT defeat expiry.
Claiming a local effect and committing expiry or recovery evidence MUST atomically
check for an already accepted receipt. A receipt arriving after a read miss
requires evidence selection again, not a new effect or a competing conclusion.
Final acknowledgement MUST preserve the authoritative receipt time.
These checks also apply to previously recorded local tool output: admission MUST
reject contradictory reports before activation, while a matching report retains
that output's original durable receipt time. Conversely, recording local output
MUST NOT introduce contradictory recovery evidence alongside an admitted report
or prevent that accepted report from completing the Call.
Reselecting concurrent evidence MUST NOT suppress an execution exception.

### RUN-008 — Atomic creation decision

Creation MUST atomically decide whether a Session is new. Strict creation MUST
reject an existing identity without replacing its initial choices, metadata,
binding or execution ownership. Idempotent Harness creation MUST preserve
the original Session. A competing strict creator MUST NOT claim success with
another creator's configuration or mistake existence for a binding mismatch.

### RUN-009 — Coherent state inspection

An observation combining accepted history and pending inputs MUST use one
consistent storage snapshot. Inspection MUST NOT acquire execution ownership,
advance work, or require compatible execution capabilities. A snapshot may be
older than the state at delivery, but MUST NOT combine states from different
commit points. This is a Harness runtime read result, not a new domain Event.

### RUN-010 — Stable Call identity and trusted idempotency

Before calling a model or tool executor, Harness execution MUST persist the Call's
accepted start. The existing `(session_id, call_id)` pair identifies its logical
execution and MUST remain unchanged across retries, lease changes, activation
eviction and process restart. Distinct Sessions may reuse a Call ID; executors
sharing an external target MUST preserve the Session scope. The request input and
selected executor binding MUST remain unchanged for that pair.

The executor MUST receive these identities on every invocation. It contracts to
deduplicate repeated requests and return the same logical execution's result,
including when the first reply was lost after the effect occurred. The adapter
must propagate the pair or a deterministic encoding of it to the external system;
this is a protocol projection, not another stored domain identity. Idempotency is not inferred
from an in-memory handler cache. Event redelivery and effect retry are separate
concerns and MUST NOT allocate a new Call identifier.
Harness is responsible for preserving this contract, not detecting arbitrary
external noncompliance. Recoverable transport interruption MUST NOT be converted
into a definitive failed domain result.

### RUN-011 — Automatic, recoverable activation

While the host runs Runtime, new Input event admission and commits leaving
eligible work within the current turn MUST automatically attempt to activate the
addressed Session. Startup MUST rediscover pending input and interrupted eligible
work without a client `run` call, while honoring RUN-006. Old unfinished work
behind an exhausted turn is not activation readiness; its limit notification is
not new input. A pending new Input event or explicit resume restores eligibility.
Activation notifications may be duplicated or lost; durable readiness MUST allow
eventual rediscovery in the same process as well as after restart.

One Session MUST have at most one effective advancing owner across Runtime
instances. An activation restores accepted state, drains input events and advances
eligible work. New arrivals while processing MUST remain discoverable. Transition
to idle, lease release and eviction MUST NOT race with an arriving event into
lost work. Claiming an activation and acknowledging readiness must respect a
fence or equivalent atomic check; queue technology and table layout are not prescribed.
Best-effort post-commit observers MUST NOT be the sole activation mechanism.
Background errors MUST be observable, not swallowed or disguised as successful
admission; durable input and work must remain available for recovery.

### RUN-012 — Idle retention and reclamation

When there is no runnable work, or the current turn has reached its limit, the
execution instance becomes idle. Calls may still be unfinished or awaiting
external results. Runtime MAY retain that instance for a
configured interval so a new event can reuse it, then MUST reclaim it after the
interval without new activity. Idle instances MUST NOT busy-retry pending external
execution starts. Retention uses the infrastructure clock and is renewed by activity.

Reclamation removes only process-local execution state. It MUST NOT close the
Session, delete its history, Agent Inbox or execution evidence, cancel waiting Calls,
clear the exhausted turn boundary or alter Call identity. A later new Input event activates a
restored instance. Host shutdown releases
execution resources while preserving durable work; startup performs RUN-011.
Idle/active/absent are runtime observations, never new Session or Call statuses.

### RUN-013 — Visible failures and recoverable retry

A known model/tool invocation failure MUST be recorded as CallAttemptFailedEvent
before it is exposed as recoverable work. Extensions MAY contribute ordered
`RetryPolicy` callables on `CallContributions.retry_policies` to classify an
invocation exception into a `RetryDecision` (`retryable`, optional `retry_at` and
optional `reason`), or return `None` to defer to the next policy; when no policy
claims the exception, Harness falls back to treating `ConnectionError | TimeoutError`
as retryable without scheduling `retry_at`. A policy that raises or returns an
unsupported value fails the Call definitively. Recoverable failures retain
the accepted start and request, not a definitive failed result; when `RetryDecision`
supplies `retry_at`, Harness MUST atomically commit `CallRetryScheduledEvent`
(referencing that `CallAttemptFailedEvent`) alongside the failure fact. Definitive failure
also records the appropriate Final result and any required causal closure.
If an admitted report supersedes that failed Final result, the observed failure
fact MUST still be retained; selecting a report does not erase an invocation error.
Execution-wrapper failure without known output follows the same failure rules;
failure after producing valid output preserves that output for recovery instead.
Persisting either kind of fact MUST obey the Session version and authority checks;
a storage failure MUST be exposed, not relabeled as an executor failure.

An accepted retry arrangement MUST survive restart. Execution MUST NOT invoke
before `retry_at`, create a new logical Call, rerun before interception or reset
an exhausted budget. Before invocation it MUST atomically recheck accepted reports,
finality, authority and retry eligibility. A report accepted meanwhile takes
precedence over retry. This check MUST also hold at the terminal continuation after
an invocation wrapper has yielded; an earlier check before entering wrappers is
not sufficient. A failed infrastructure check MUST NOT be converted into an
invocation failure or overridden by a wrapper-supplied result.
Waiting for a due time MUST not busy-loop. A host-proposed
retry arrangement is not a new external input and does not grant another turn.
Explicit resume records a due-now arrangement for each unfinished failed Call
without an arrangement or known output, atomically with processing that resume.
It MUST NOT bring forward an existing scheduled retry. Merely running or
reactivating the Session does not authorize an unscheduled failed attempt.

### RUN-014 — Concurrent sibling Tool Call execution

Multiple `tool_calls` proposed by a single completed `ModelCall`'s `ModelResultEvent`
MAY be materialized and executed concurrently under the Session's exclusive execution
authority (`RUN-005`). Local tool handlers and their invocation wrappers MUST be able
to overlap concurrently, while Session history transitions, report staging, and final
commitments MUST remain atomic, serialized per Session, and race-free.

All sibling `ToolCall`s from the same `ModelResultEvent`, including any derived work
they `Await` (such as before/executing/after derivations), MUST settle before the
next `ModelCallRequestEvent` is proposed or accepted (`MOD-002`, `SES-005`). Execution
MUST NOT emit duplicate `ModelCallRequestEvent`s when concurrent siblings settle.

Failure, retry, or `Await` derivation on one sibling MUST NOT cancel already-started
sibling executions or strand the Session (`DEP-006`). Already-started siblings settle
independently under their own `Call` identities and durable outcomes; an unblocked
sibling MAY still advance while another sibling waits on derived work, an external
response, or a future `retry_at`. External cancellation or shutdown MUST propagate
`ToolContext.cancelled` to all active sibling handlers (`EXT-012`). When any sibling
in a concurrent batch raises an execution error, all launched siblings in that batch
settle their own durable outcomes before the error propagates to the caller.

Each sibling `ToolCall` advancement attempt consumes one operation against
`Session.config.max_operations_per_run` (`RUN-006`). When the remaining turn budget
is smaller than the sibling batch, at most that remaining number of siblings MAY
advance in the current turn, and `TurnLimitReachedEvent` MUST be committed only after
all in-flight siblings settle. `TurnState.inflight_call_ids` MUST durably retain all
currently reserved in-flight Call identities across crashes and restarts; recovery
MUST resume only unfinished in-flight siblings within their original budget slots
without re-executing already-completed siblings (`RUN-003`, `RUN-010`).

Both legacy sequential histories and interleaved concurrent histories MUST replay
deterministically to equivalent `Session` state (`SES-004`).

### RUN-015 — Multi-Session summaries and live Runtime observation

Runtime provides client-agnostic `SessionSummary` inspection (`summarize_session`,
`list_session_summaries`) across persisted Sessions from consistent storage
snapshots (`RUN-009`), without requiring N+1 per-Session store round-trips,
execution ownership, or execution binding compatibility checks. Each `SessionSummary` reports Session identity, configured model selector, current
metadata, derived execution state (`running`, `waiting`, `idle`), local
activation state, waiting call count, pending input count, latest wake-up source
(`user`, `external:<source>/<name>`, `subagent`, or `None`), whether the Session
needs external attention (`needs_attention`), history version, and
creation/update timestamps.

Runtime provides best-effort, process-local live observation (`subscribe_runtime`)
emitting immutable `RuntimeNotification` records (`session_created`,
`session_metadata_updated`, `session_state_changed`) carrying the updated
`SessionSummary`. Runtime notifications are never persisted to Session history;
subscriber failures MUST be isolated so they never abort Runtime execution or
prevent delivery to sibling subscribers.

## Extension mechanism

This is a Harness composition mechanism, not another domain aggregate or a
new kind of Agent. An Interceptor implements a rule at a before/after execution
point. A Wrapper surrounds an invocation, not the lifetime
of a Call. Neither is a synonym for Extension.

The following interface vocabulary is deliberately separate from ubiquitous
language. The classes in the extension diagram describe Harness extension contracts,
not extra domain entities.

The Harness retains the extension contracts, registry and composition mechanism.
Concrete extensions can ship as independently versioned Python distributions
depending on `duraagent-harness`; the Harness does not depend on these concrete distributions.
An embedding host or Service selects installed extensions through explicit
factories. A distribution's name and version are separate from its Python import
path and the extension identity/version recorded in Session bindings.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| ExtensionSpec | Declarative selection of an extension identity, version and configuration; never an import path. | EXT-001 |
| ExtensionRegistry | Allowlisted resolution of declarations through typed factories. | EXT-001 |
| Extension factory | Constructs a contribution bundle from validated configuration; must return the selected identity and version. | EXT-001 |
| Extension | An assembly-time bundle of providers, tools, model-input projectors, interception, invocation and optional host-managed lifecycle hooks; has no Session state of its own. | EXT-002, EXT-003, EXT-011 |
| LifecycleHook | Optional async callable `() -> Awaitable[None]` on an Extension for Runtime-owned `start()` / `stop()` resource management; never a durable Session binding point. | EXT-002, EXT-011 |
| ModelInputProjector | Synchronous pure projection hook transforming a detached ModelInput from accepted Session facts and request boundary without mutating persisted history. | EXT-002, MOD-001, MOD-002 |
| RetryPolicy | Synchronous error classifier `(session, call_id, error, now)` returning `RetryDecision` or `None` to classify retryability and optional `retry_at`. | EXT-002, RUN-013 |
| CallContributions | Ordered interceptors, execution wrappers, terminal observers and retry policies for model or tool work. | EXT-002, EXT-004, EXT-005, EXT-010, RUN-013 |
| BoundTool | Tool definition paired with validated input and an optional local ToolHandler; absence of a local handler means external result delivery, not success. | EXT-002, EXT-012 |
| ToolHandler | Async local tool callable `(arguments, context: ToolContext) -> Json` invoked after committed start and execution claim. | EXT-002, EXT-012 |
| ToolContext | Frozen, read-only execution context carrying `session_id`, `call_id`, deeply immutable `session_metadata`, immutable `session_config`, per-invocation cancellation signal `cancelled`, and optional `ToolRuntimeHandle`. | EXT-012 |
| ToolRuntimeHandle | Narrow host-supplied handle exposing only controlled sub-session operations (`create_session`, `submit_message`, `submit_event`, `wait_idle`, `inspect`, `inspect_state`, `inspect_activation`, `list_sessions`, `activate`) without mutable Session internals, RuntimeStore or Runtime lifecycle controls. | EXT-012 |
| BoundProvider | A stable configured provider identity and adapter type paired with an implementation of the Provider port. | EXT-002, MOD-003 |
| ProviderBinding | Accepted provider identity, type and owning required extension identity; the referenced extension requirement owns version and effective configuration. | EXT-003, MOD-003 |
| Interceptor | Before/after execution hook implementing an extension's rule. Returns decisions or proposed Events; cannot commit them itself. | EXT-004, EXT-008, EXT-009 |
| Wrapper | Invocation adapter reading an immutable Session version, selected Call identity and bound ExecutionPoint; its continuation remains process-local, not a durable wait. | EXT-005 |
| RunContext | Identity of one execution attempt, not a Session or a lease capability. | EXT-005 |
| ObservationContext | Read-only snapshot identifying the current process-local Runtime observation owner. Not configurable, persisted, exported or execution authority. | EXT-006, EXT-010 |
| HistoryEntry | Detached observation of an already committed Event, with recording position and time. | EXT-006 |
| EventObserver | A post-commit role of Wrapper, not an interceptor that can reject an Event. | EXT-006 |
| InvocationObserver | Synchronous start callback returning a synchronous completion callback; receives detached input/result information but no terminal continuation. | EXT-010 |
| Composition | Validates and combines contributions, preserving order and producing executable contracts and Session binding. | EXT-002, EXT-003 |
| SessionBinding | Replay-breaking execution requirements used to check forward-compatible restoration, separate from mutable runtime capabilities and optional observation. | EXT-003 |

### EXT-001 — Explicit, validated resolution

Declarations MUST resolve only registered identity/version pairs. Duplicate
registrations and duplicate declarations MUST be rejected. Unknown selections,
unknown configuration fields and invalid configuration types MUST fail before
execution. Factories MUST return the selected identity/version and an Extension;
validated defaults MUST be captured in the effective configuration.

Configuration MUST support global defaults and Session-scoped overrides for
host-selected extensions. An extension owns a typed dataclass schema, defaults and
validation; required fields, unknown fields, invalid nested types, bool-as-int and
non-finite JSON MUST be rejected before creation or execution. All selected
declarations MUST validate before any extension factory is called, including when
restoring saved declarations. Missing required selections MUST also be rejected
before construction. A factory implementation failure after successful validation
MUST retain its original cause, not be classified as invalid client configuration.
If typed construction revalidates a dependency during resolution, that validation
failure MUST retain its configuration category and cause: invalid creation input
or an incompatible saved required extension. Only errors raised inside typed
construction are classified this way; the subsequent factory call is outside that
boundary. Cancellation MUST propagate unchanged. Optional saved configuration
failures remain explicitly diagnosed and skipped, including at this second gate.
Clients MUST NOT select arbitrary Python imports or introduce unregistered extensions.

Precedence is schema/declaration defaults, global fields, then Session fields.
Absent fields inherit; explicit null/empty values are retained if valid.
Each supplied field replaces its whole value. Lists replace, and dictionary/nested
object fields do not deep-merge across scopes. A replaced nested typed object may
fill omitted members from its schema defaults, never from the lower-scope object.
An empty extension configuration object overrides no fields.
Provider factories MUST remain offline and must not allocate unmanaged long-lived
clients; per-Session reconstruction may occur at admission, restoration and execution.
Invocation-scoped resources belong to the concrete provider operation.

### EXT-002 — Unambiguous contributions

An Extension MUST contribute at least one supported capability. Supported points
are providers, tools, model input projection, model before/after interception, tool before/after interception,
model invocation wrapping, local tool consumption wrapping, model/tool retry policies, run wrapping,
post-commit observation, terminal invocation observation, and optional async `start`/`stop` lifecycle hooks. Composition MUST reject duplicate extension identities,
provider IDs, tool names and interceptor identities within a hook. Providers MUST
declare nonblank identity and type and implement callable `models` and `complete`
operations. The same interceptor identity
may serve different hooks. Phases MUST be nonempty, unique before/after values.
Interceptors MUST provide a callable `intercept` operation.
Model input projectors, retry policies, call, run, event wrappers and lifecycle hooks MUST be callable. External tools MAY omit a local
handler; they still require an execution start and a valid receipt.
Terminal observers and lifecycle hooks do not add required execution points.

### EXT-003 — Stable execution requirements

Providers, tools and durable interceptors MUST bind to the Session. Execution-affecting
wrappers and model input projectors MUST be bound unless explicitly declared nonbinding by the application.
Binding MUST retain identity, version, effective configuration, contribution
points and execution-significant order. Incompatible restoration MUST fail
before execution. Observation-only changes MUST NOT rewrite or prevent restoring
the Session. Nonbinding is a trusted application declaration, not a permission to
change durable behavior or bypass domain validation.

Restoration compatibility (`saved.matches(current)`) separates **replay-breaking
binding invariants** from **mutable runtime capabilities**:

- **Allowed capability evolution (safe resume)**:
  - Adding new non-conflicting tools, providers or non-deriving extensions (such as
    extensions contributing tools, providers or `model_input` projectors without adding
    new call wrappers or interceptors) to the host.
  - Updating non-breaking tool metadata such as `ToolDefinition.description`.
  - Adding new optional configuration fields with schema defaults to a required extension
    while preserving every previously accepted configuration key and value.
  - Adding new non-deriving contribution points (such as `model_input` projectors) to an
    existing required extension without removing or reordering previously accepted points
    or changing bound call execution points (`model_call:wrap:*`, `tool_call:wrap:*`).
- **Replay-breaking invariants (MUST reject with `SessionBindingError`)**:
  - Removing a required extension, downgrading it to optional, changing its required
    version, modifying or removing any previously accepted configuration key, removing
    any previously accepted contribution point, or reordering required extensions relative
    to one another.
  - Adding, removing or reordering call execution points (`model_call:wrap:*` or
    `tool_call:wrap:*`), which are validated as `CallOrigin.point` coordinates on live
    derivation and history replay.
  - Removing a previously bound provider, or changing its `provider_type` or owning
    `extension_id`.
  - Removing a previously bound tool, or changing its `version`, `input_schema` or
    `binding` (preserving JSON type distinctions).
  - Adding, removing, reordering or modifying any bound interceptor (`version`, `phases`
    or `config`).

Each recorded extension requirement includes its effective configuration and a
`required` flag. Optional observation records retain accepted settings but are
excluded from execution compatibility and domain execution points. Extension
configuration has one durable authority in these records, not a second copy in
Session choices. Required configuration is input to factory reconstruction;
derived provider identities/types/owners, tool contracts, interceptors and ordered
execution contributions must remain compatible. An existing Session MUST NOT silently
switch provider instances or accepted settings when host globals or schema defaults change.
Every bound provider MUST reference its owning required provider extension.
Moving a provider between extensions MUST reject restoration and input admission
before effects, even when the flattened provider identities, types and order and
every extension's identity, version and configuration remain unchanged.
The ownership reference MUST NOT duplicate the extension's version or configuration.
Structural conflicts between reconstructed and current contributions are binding
incompatibilities, not transient internal execution failures.
Comparing only today's default composition with the old binding is insufficient.
Different Sessions in one Runtime MUST use their own accepted compositions without
temporarily replacing Runtime-global settings. Direct prebuilt extensions remain
fixed capabilities, not configurable factories.

Compatible registered observers reuse accepted settings. Missing observers do not
prevent restoration; incompatible optional configuration is skipped with an explicit
diagnostic. New host observers may use current defaults without rewriting history.
An optional observer factory failure remains best-effort but MUST retain its actual
exception diagnostic without logging configuration payloads; it is not a schema
incompatibility.
Observation MUST NOT become required execution behavior during restoration.

### EXT-004 — Interception authority and order

Before and after interceptors MUST run in declared order within their hook and
only in their declared phases. Before execution they obey EXT-008; afterward
they obey EXT-009. Contributions retain their interceptor origin, distinct from
the containing bundle identity. Proposed Events, controlled parameter overrides,
report transformations and derived requests MUST still
pass Session ownership, derivation and commitment rules. Interceptors MUST NOT commit results
directly or silently mutate fixed input in place; any permitted override or transformation
MUST be returned explicitly on `Continue` and recorded as a durable domain fact so replay
reproduces the exact same state. Call participants read the same
Session model through `(session, call_id, point)`; after additionally receives
the current unaccepted `report`. No duplicate Call context or Session DTO is supplied.
Execution binds point identity, version and phase; contributions or derivations
claiming a different point MUST be rejected before persistence.

### EXT-005 — Invocation wrapping, not continuation storage

The first declared wrapper MUST be outermost: entry follows declaration order
and return unwinds it. Run, model and local tool wrappers surround their own
invocation boundaries. Tool consumption MUST follow committed execution start.
Model/tool wrappers MAY invoke their zero-argument continuation or supply a
result candidate; they MUST NOT substitute its Session, Call or point, change
fixed invocation input or return a candidate owned by another Call
or Session. Harness execution validates results and owns commitment. A wrapper is not
replayed durable state and MUST NOT be relied on for exactly-once execution.
Model and tool execution handlers/wrappers may request derived work as specified
by DEP-003. A wrapper's derived-work decision MUST NOT also contribute
Interceptor Events. The entire proposed request batch MUST satisfy Session
acceptance; a rejected batch is an execution-wrapper failure under RUN-013,
distinct from a storage failure while persisting valid requests.
Harness execution records requests with their source processing coordinates and
supplies local results and the same Call identity on re-entry. Blocking is
derived from those requests, not a stored wrapper stack or separate wait record.
After invoking its terminal effect, a wrapper MUST NOT suspend for new derived
work. If it raises after producing output, that output remains recoverable rather
than becoming a fabricated execution failure or being discarded.
Later mutation of wrapper-visible report payloads, including nested JSON, MUST NOT
alter the valid output retained for recovery.
Participants receive no storage port or authority credential. Producing a candidate
Session by calling a pure domain operation does not authorize committing it.
Trusted participants can inspect global Session facts; recipient-scoped result
delivery is not an extension confidentiality boundary.

### EXT-006 — Post-commit observation

Observers MUST receive detached, already committed Events. Observer failure MUST
be reported without rolling back or replacing those Events. Observation is
best-effort, not a delivery guarantee. Restoring/replaying a Session MUST NOT
republish historical observations. Observation cannot authorize, reject or
finalize work retroactively. Reliable Session activation belongs to RUN-011,
not to these disposable observation callbacks.
Authoritative creation MUST publish its newly stored `SessionCreatedEvent` entry
through this same observation path. Duplicate creation, `exist_ok`, restoration
and replay MUST NOT publish the creation again.

`current_observation_context()` returns a detached, read-only `ObservationContext`
or `None` outside Runtime observation. Every Runtime owns its own process-local
token. Run and event-commit entry bind that owner using the same scoped mechanism,
and restore the preceding context on normal exit, failure and cancellation.
Sharing Session IDs, settings or Extension objects MUST NOT merge Runtime
observation ownership. This token MUST NOT enter domain state, history, execution
bindings, user configuration or exported telemetry.

### EXT-008 — Before-execution decisions

Before interceptors may permit progress, override execution start parameters,
derive required Calls or reject work.
Rejection MUST establish failure without executing the Call. Permission alone is
not an Event. A before interceptor returning `Continue` MAY specify `model`
(`ModelSettings`, only on `model_call`) or `arguments` (JSON object validated
against the tool's input schema, only on `tool_call`); `Continue.report` MUST be
rejected in `before`. When multiple before interceptors override the same field,
later interceptors in declared order take precedence. Effective overrides MUST be
recorded durably on `CallStartedEvent` so recovery and replay use the accepted start
without re-running before interception. Derived requests carry their source position
and require no separate wait write. Contributions and rejection results still obey
atomic acceptance. The ordered chain MUST be reconsidered after derived work completes.
An existing Call start or staged response MUST NOT re-enter before interception.
A started tool's execution derivations resume its consumer, not a new
authorization or execution start.

### EXT-009 — Post-execution decisions

After interceptors receive the current unaccepted definitive `report` at bound
processing point `after:<interceptor.id>` and may permit finalization (`Continue`),
transform the report (`Continue(report=...)`), contribute descriptive Events, or
derive follow-up work (`Await`). They MUST NOT reject an already produced result,
mutate the supplied `report` in place, specify before-only overrides (`model` or
`arguments`), or change another Call.

When an after interceptor returns `Continue(report=...)`, the replacement report
MUST belong to the same Call family and owner, carry a definitive outcome, preserve
any staged tool `received_at` timestamp, and satisfy any accepted tool `result_schema`.
Each accepted transformation MUST be recorded explicitly as a
`CallReportTransformedEvent` with the interceptor's bound origin and passed as the
input `report` to subsequent after interceptors; `CallReportTransformedEvent`,
contributions, the Final result and acknowledgement of the staged report MUST commit
atomically.

When an after interceptor returns `Await`, Harness commits its valid contributions
and derived requests (carrying `status="executing"` and `point="after:<id>"`)
without finalizing the Call or consuming the staged report. Completion of those
derived Calls re-enters finalization with the retained staged report and MUST NOT
repeat the original executor. Only definitive reports enter after interception.
Interceptor failure MUST preserve the report and expose the failure; recovery
MUST NOT repeat a known effect or publish a resultless completion.

### EXT-010 — Read-only terminal invocation observation

`CallContributions.invocation` observes the actual Provider or local tool handler,
inside the existing execution wrappers and after authority revalidation. Execution
short-circuits, Await decisions, external tool starts/waits and recovery from a
known report MUST NOT trigger this boundary. Input is a separate `ModelInvocation`
or `ToolInvocation` snapshot for each observer, not a second mutable Session.
The start callback returns a completion callback; Harness alone invokes the
terminal exactly once, without exposing it to observers. Starts follow declaration
order and completions unwind that order. Each completion receives its own detached
`InvocationResult`. Observer mutation MUST NOT alter the terminal input, returned
report, another observer's snapshot or persisted facts. Ordinary initialization,
completion and cleanup failures MUST be diagnosed without skipping the terminal,
replacing its result or masking its exception. Cancellation MUST propagate after
cleanup. Callbacks are synchronous and MUST NOT perform blocking I/O.
Valid response evidence rejected as nondefinitive follows MOD-004: completion may
carry a neutral failed report together with the rejection's exception category,
without partial content or tool proposals. Its original reported stop reason is
not replaced by a generic error reason.
Observation alone MUST NOT become a required execution binding.

### EXT-011 — Host-managed extension lifecycle

Extensions MAY declare optional async `start()` and `stop()` `LifecycleHook`
callables to manage process-local long-lived resources (such as connection pools,
watchers or external tool servers). Lifecycle hooks belong to the Runtime's host
composition (`Runtime.composition.extensions`: direct extensions followed by
globally configured `extension_specs`) and are NOT invoked on transient
per-Session composition reconstructions during admission, restoration or execution.
Lifecycle hooks are process-local runtime hooks, not durable Session binding
points, and do not require `bind_to_session=True`.

`Runtime.start()` MUST invoke `start()` hooks in extension declaration order
before starting the activation loop. If any `start()` hook fails (including
cancellation), `Runtime.start()` MUST stop every already-started extension in
reverse declaration order on a best-effort basis, log rollback stop failures
without masking the original startup error, leave Runtime cleanly stopped
(never half-started) and re-raise the startup error.

`Runtime.close()` MUST cancel and await active Session workers and the
activation loop before stopping started extensions in reverse declaration order,
ensuring in-flight work does not access torn-down resources. Shutdown MUST
attempt to stop all remaining started extensions even if an earlier `stop()`
raises; a single shutdown error is re-raised directly and multiple shutdown
errors are raised together in an `ExceptionGroup`.

`Runtime.start()` and `Runtime.close()` MUST be idempotent: calling `start()` on
an already-started Runtime MUST NOT re-invoke `start()` hooks, and calling
`close()` before `start()` or multiple times MUST NOT invoke `stop()` hooks.
`Runtime` MUST also support async context management (`__aenter__` / `__aexit__`)
delegating to `start()` and `close()`.

### EXT-012 — Read-only ToolContext and cancellation propagation

Local `ToolHandler` callables MUST accept `(arguments, context: ToolContext)`
where `ToolContext` is a frozen value containing `session_id`, `call_id`,
deeply read-only `session_metadata` (recursively frozen `MappingProxyType` /
`tuple` snapshot of `Session.metadata`), immutable `session_config`
(`SessionChoices`), a per-invocation `cancelled: asyncio.Event` signal (with an
`is_cancelled` property), and an optional `runtime: ToolRuntimeHandle | None`.

Mutating `ToolContext` attributes or nested `session_metadata` containers MUST
fail immediately and MUST NOT alter `Session` or `Runtime` state.
`ToolContext.emit_progress(text=None, *, data=None)` MAY emit optional
best-effort `tool_progress` ephemeral updates scoped to `session_id` and
`call_id`; emission failures MUST NOT abort or alter durable Tool execution, and
emitted chunks MUST NOT be persisted to `Session.history` or `Store`.
`ToolRuntimeHandle` exposes only controlled sub-session operations
(`create_session`, `submit_message`, `submit_event`, `wait_idle`, `inspect`,
`inspect_state`, `inspect_activation`, `list_sessions`, `activate`) and
MUST NOT expose mutable `Session` internals, `RuntimeStore`, `ToolExecutions` or
`Runtime` lifecycle controls (`start`/`close`). During `Runtime.start()`,
`current_runtime_handle()` binds the same controlled `ToolRuntimeHandle` so
extension `start()` hooks can recover or monitor child Sessions without direct
`Runtime` or `RuntimeStore` access.

When the executing task or `Runtime.close()` cancels an in-flight local
`ToolHandler`, Harness execution MUST set `context.cancelled`, cancel the
handler task, await its completion/cleanup without leaking background tasks and
propagate `asyncio.CancelledError`.

## Builtin extension vocabulary

These are concrete capability terms, not Harness extension interfaces or new core
domain types. `duraagent-harness-extensions-builtin` implements them through the
public derivation, Call start and interception contracts.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Inquiry tool | Builtin ordinary Tool Call collecting a typed human answer through a host executor and an ordinary receipt. | EXT-007, DEP-005 |
| Tool approval | Builtin before interceptor deriving inquiry work and interpreting its result without performing the original tool action. | EXT-007 |
| GenAI telemetry | Separately selected, nonbinding builtin observation that emits SDK spans and LogRecords for invocations and committed facts. | TEL-001, TEL-002 |
| Content capture | Explicit per-signal opt-in to export supported structured model messages and tool content, independent of execution and durable history. | TEL-002 |
| Agent Skills | Separately selected builtin tools discovering standard local SKILL.md documents and progressively returning instructions and relative text resources. | SKL-001, SKL-002 |
| Skill source binding | Optional strict content and filesystem provenance fingerprint (`pin_snapshot`) in ordinary tool definitions; by default valid skill updates allow safe resume while unsafe or invalid sources still fail explicitly. | SKL-003 |
| Context compaction | Separately selected builtin Model Call interceptor and ModelInput projector that records durable compaction summaries through derived Model Calls without mutating Session history. | CMP-001 |

### EXT-007 — Inquiry-based tool approval

Builtin MUST expose an inquiry tool and a before approval interceptor independently
of core. The interceptor derives an inquiry Call only when configured rules require
it, and reuses its stable position on re-entry. A negative answer is successful
inquiry but rejects the original work before execution start. Inquiry failure or an
answer that is not a boolean MUST reject approval, never grant permission.
A positive answer permits reassessment of the remaining before chain, not
bypassing it. Inquiry results used by approval MUST stay local; a model-proposed
inquiry returns normally to the model's result recipient.

`builtin(require_approval=("tool-name", ...))` selects protected tools;
`builtin()` exposes inquiry alone. Configuring approval for `inquire` itself MUST
be rejected. Inquiry takes `prompt` and returns `{"answer": ...}`; general
inquiries may return any JSON answer, while approval requires a boolean.

### TEL-001 — Optional builtin invocation telemetry

`builtin.telemetry` MUST be separately selectable from required `builtin`
inquiry/approval. Its typed configuration MUST use the existing global/Session
resolution, remain optional in execution bindings and default to disabled.
All OpenTelemetry SDK, semantic mapping, exporter and content policy dependencies
belong to `duraagent-harness-extensions-builtin`; Harness and Service MUST NOT
import them. Core diagnostic errors remain available without telemetry.

Enabled observation MUST emit actual SDK spans for each leased run invocation,
each actual model invocation and each local tool consumption. SDK LogRecords MUST
describe newly committed facts (including creation, failures, retry arrangements, derived
waits and turn limits) and model invocation details. Include Session, Call and
event identities where available. Within a run, invocation spans are children
of its run span and invocation logs share the current invocation's trace/span.
Post-commit logs share the current run context; admission outside a run has no
fabricated span. Concurrent Sessions MUST NOT share accidental context.
Scope reuse requires a matching Runtime observation owner and Session, and an open
SDK scope. Admission into another Runtime uses that Runtime's settings and a short
scope without an invented parent, even inside an identically named Session's tool.
Disabled/failed run spans and out-of-run admission MUST NOT borrow an unrelated
embedding context; observation MUST restore the caller's context on exit.
Each explicit retry/resume is a new invocation, not an extension of a durable span.
Derived work carries source Call identity without pretending the source invocation
is still active. External inquiries/waits and replay/inspection MUST NOT emit
local tool effect spans or re-emit historical observations.

The factory MUST only construct contributions, not SDK providers or network
clients. A run owns its SDK resources; admission outside a run owns a short log
scope. Ordinary SDK initialization/recording/export/cleanup failure MUST produce
a payload-free diagnostic without altering business results, committed facts or
exception identity. Cancellation closes active spans and propagates. Providers
MUST NOT be process-global, register accumulating handlers or retain active spans
across shutdown. Buffers MUST be bounded with explicit drop diagnostics, and
export/closure MUST have a finite deadline. Console uses stderr, not CLI stdout.
The 8 MiB per-scope, per-signal limit applies to complete serialized OTLP batches
and actual UTF-8 console output including record separators. Oversized console
signals MUST be diagnosed and dropped before writing, never truncated into broken
records. The two signals have independent budgets.
OTLP/HTTP MUST use real SDK protobuf encoding and report export/partial failures;
telemetry is best-effort, not a second durable history or guaranteed delivery.

### TEL-002 — GenAI mapping and content policy

The implemented Development subset follows
[`semantic-conventions-genai` revision e6658f14c9d9ea0760825f029cb82e7673f48fab](https://github.com/open-telemetry/semantic-conventions-genai/tree/e6658f14c9d9ea0760825f029cb82e7673f48fab):
internal `invoke_agent`, client `chat {model}`, internal `execute_tool {name}`,
and the DEBUG LogRecord event `gen_ai.client.inference.operation.details`.
No schema URL is declared while upstream leaves it undefined.
Required operation/provider/tool fields MUST follow the respective convention.
`gen_ai.provider.name` identifies the selected adapter type; configured provider
identity and model vendor use `duraagent.*` fields. `gen_ai.tool.call.id` MUST
only contain a model/provider-supplied ID, never a runtime Call ID. Response model,
ID and token totals use only MOD-004 metadata. Errors use exception class names
or the bounded `model_failed` / `tool_failed` categories, not exception text.
Successful spans remain UNSET; cancellation is explicitly marked without an
invented success or default error status.

Content defaults to `NO_CONTENT`; support `SPAN_ONLY`, `EVENT_ONLY` and
`SPAN_AND_EVENT`. Supported model content is the prepared Harness input's system
instructions, user messages and successful model/tool messages, plus successful
model output. It is structured AnyValue, not a JSON string or provider wire
transcript. Failure text is excluded even when content capture is enabled.
Tool arguments and object results use the GenAI attributes; scalar/array/null
results use `duraagent.tool.result` instead of violating the standard object
schema. The custom `duraagent.tool.invocation.details` event permits those
execute-tool attributes on logs when event capture is selected.
Committed-event logs never copy arbitrary event payloads or configuration.
No secret-redaction guarantee is made for explicitly captured content.

Collector endpoints and authorization MUST come from trusted host environment,
not readable Session configuration/history or client overrides. Standard OTLP
base/per-signal endpoints and percent-encoded headers are supported; endpoint
userinfo/query/fragment and redirects are rejected. Default-disabled telemetry
MUST NOT contact a collector merely because environment variables are present.
This telemetry subset excludes metrics, streaming, evaluation and content upload.
Skill load/resource invocations are ordinary tool reads; they MUST NOT imply script
execution. Their instructions and resource bytes obey the same content-capture
policy and are absent until actual tool results exist.

### SKL-001 — Explicit standard local skills

`builtin.skills` MUST be a separately registered, required extension in
`duraagent-harness-extensions-builtin`. Parsing dependencies and filesystem
discovery belong to builtin, never Profile, Harness core or Services.
Use the existing typed global/Session configuration: `roots: list[str]` defaults
to `[]`, `selected: list[str] | None` defaults to null (all discovered skills).
Fields replace across scopes; `selected: []` selects none. Unknown fields, invalid
types, duplicate normalized roots/names and unknown selected names MUST fail
explicitly. Accepted relative roots MUST become stable absolute paths, not be
reinterpreted against a later process working directory. There is no implicit
HOME, repository or client-specific directory scan.

Each configured collection contains child directories, each with `SKILL.md`.
All entries, including hidden entries and unselected skills, undergo bounded
validation; malformed/missing documents MUST NOT be silently skipped. Canonical
name collisions across roots MUST be rejected independently of discovery order.
Follow the [Agent Skills format](https://agentskills.io/specification):
YAML frontmatter delimited by `---`, followed by an unrestricted Markdown body.
Name and description are required strings. Names are stripped, NFKC-normalized,
1-64 lowercase Unicode alphanumeric/hyphen characters, with no edge or consecutive
hyphens, and must match the NFKC directory name. Description is nonblank and its
complete parsed value, including surrounding whitespace or a block scalar's
trailing newline, is at most 1024 characters. Display may strip surrounding
whitespace only after validation. Optional license and allowed-tools are strings;
compatibility is a nonblank string of at most 500 characters; metadata is a
string-to-string mapping. Preserve optional metadata as data. Reject duplicate
keys, unknown fields, aliases/anchors, tags, merges, sequences, invalid types and
malformed YAML; never repair it. Every decoded frontmatter string, including
metadata keys/values and optional fields, MUST encode as strict UTF-8. Escaped
surrogates are invalid even in an ASCII source file; rejection diagnostics must
also be safely UTF-8 encodable, without replacement or dropping characters.
Valid Unicode, including non-BMP code points, remains supported. The recommended
500 lines/5000 tokens are not format limits.

### SKL-002 — Progressive ordinary tool disclosure

The initial model input MUST disclose only skill names and descriptions through
the `ModelInput` projection pipeline (composed into `ModelInput.system_prompt`
when `load_skill` is available in the effective tool catalog), while `load_skill`
carries concise usage/safety guidance. Full instructions and resources MUST NOT
be inserted into system prompts, profiles, tool definitions or configuration.
`load_skill(name)` returns instructions,
standard metadata and file metadata with relative path, byte size and text/binary
format. `read_skill_resource(name, path)` returns one bounded UTF-8 text file.
Both are normal BoundTools: actual successful results become durable ToolResults
and subsequently enter the ordinary model conversation. A direct resource read
is also a real tool call, not an implicit load.

Binary assets may be listed; invalid UTF-8 or binary control content MUST fail
explicitly through the text reader, not be decoded lossily, truncated or claimed
to be multimodal. Empty text files are valid. Missing files and unknown/unselected
skills are explicit failures. Scripts are files only: no implicit exec, import,
subprocess or general shell runner. Skill instructions are not host authorization.
allowed-tools is informational and cannot install/select tools or grant permission.
SessionChoices.tools stays authoritative. Existing builtin require_approval MUST
derive an ordinary inquiry, wait and resume normally for either skill tool.
Only the approved original result enters the model conversation; the approval
answer remains processing-local.

### SKL-003 — Safe bounded reads and optional snapshot pinning

Extension requirements alone own effective configuration (`roots`, `selected`, and
optional `pin_snapshot`, defaulting to `false`). Do not add another persisted skill
registry, embed all file bytes in configuration or introduce a core skill entity.

By default (`pin_snapshot=false`), non-breaking updates to valid skill files or catalog
entries MUST NOT fail an existing Session on restore or execution; restored Sessions
read the current valid files within their accepted `roots` and `selected` scope while
retaining all path-containment, symlink-rejection, bounded-read and UTF-8 safety
invariants. Missing, unavailable, invalid or unsafe saved sources (such as malformed
frontmatter, symlink escapes, missing roots or missing explicitly selected skills)
MUST still reject admission or execution before using them.

When `pin_snapshot=true` is explicitly configured, accepted tool definitions MUST carry
a deterministic content/provenance fingerprint through their existing binding field,
and execution wrappers MUST verify that bound sources have not changed. The fingerprint
covers selected SKILL.md bytes, all selected resources and directory entries, canonical
collection paths, and filesystem identity/ownership/mode. Same unchanged files across
restart remain compatible; replacement even with identical bytes is conservatively
incompatible under `pin_snapshot=true`. A new Session may adopt changed valid files.

History and inspection remain readable even when sources are unavailable or changed.
Saved completed/staged results MUST reuse existing recovery evidence, without repeating
completed tool or model effects.

Discovery may read bytes for validation/fingerprinting: progressive disclosure
constrains model context, not zero disk reads. Verify actual bytes and anchored
open identities again at use before local effect consumption. Source traversal MUST
stay in explicit roots. This implementation requires POSIX descriptor-relative access,
opens each ancestor with no-follow, rejects all symlinks and nonregular files, compares
pre-open and opened identity before reading, and detects replacement/change during a
read. It is read-only.

Each discovery/verification pass is limited to 16 roots, 128 skills, 4096 entries
(child skill directories plus every file/subdirectory), depth 8 relative to a
skill directory, 1 MiB per file and 16 MiB total file bytes over all configured
roots, including unselected skills. Limits are inclusive. Frontmatter is limited
to 4096 YAML parse events and two mapping levels. Oversized, missing, unavailable,
invalid or changed (when pinned) sources MUST produce explicit errors, never skipped
entries, partial text or success-shaped empty fallbacks. New invalid configuration maps
to creation's invalid_request/400; incompatible saved sources map to binding_mismatch/409.

### CMP-001 — Durable projection-based context compaction

`builtin.compaction` MUST be a separately selectable, required extension in
`duraagent-harness-extensions-builtin` built solely on public Harness extension
primitives (`before` Model Call interception, derived Model Calls, `ContributedEvent`
and `ModelInput` projection), without adding compaction logic to `duraagent-harness`.

When a conversation Model Call approaches `context_window_tokens` (from Session model
settings or configured fallback), the `before` interceptor derives one deterministic
processing-local summarization Model Call (with tools stripped and never recursing on
derived calls) covering older events up to an atomic boundary that never splits a
`ModelResultEvent(tool_calls=...)` from its `ToolCallRequestEvent` and `ToolResultEvent`
pairs. Upon completion, it records a durable `ContributedEvent` (`context_compacted`)
while preserving the complete raw `Session.history`. `ModelInput` projection
deterministically substitutes the summarized range with the latest applicable summary
in `system_prompt` and retains only events after the cutoff across restarts and
successive compactions.

## Public behavior contracts

This table binds public behavioral-contract APIs to their model roles. Scenarios may use
aliases and module-qualified imports, but not implementation-internal modules.
Test-local data, provider/interceptor doubles and forwarding fault injectors are
not production contracts. Concrete store selection belongs to
`duraagent.services.testing`, outside the pure Harness suite.

| Public contract | Responsibility | Model anchor |
| --- | --- | --- |
| duraagent.harness.domain.Profile | Instructions, model and unique named tool choices | harness/domain/model.class:profile |
| duraagent.harness.domain.SessionChoices | Effective choices recorded at Session creation | harness/domain/model.class:profile |
| duraagent.harness.domain.ModelSettings | The model-choice value within Profile and Session choices | harness/domain/model.class:profile |
| duraagent.harness.domain.ModelResponseMetadata | Validated provider-reported response identity and token totals | harness/domain/records.class:metadata |
| duraagent.harness.domain.Event | Immutable candidate or accepted Session fact, including lifecycle-neutral facts | harness/domain/records.class:events |
| duraagent.harness.domain.Session | Aggregate root owning accepted Events, Calls and atomic transitions | harness/domain/records.class:events |
| duraagent.harness.domain.ModelCall | Session-owned model entity with typed request/result and model-specific validation | harness/domain/model.class:calls |
| duraagent.harness.domain.ToolCall | Session-owned tool entity validating Call identity, start, finality, result schema and deadline | harness/domain/model.class:calls |
| duraagent.harness.domain.CallOrigin | Immutable source Call/status/point/key coordinates carried by a derived request | harness/domain/model.class:derivation |
| duraagent.harness.domain.CallStartedEvent | Shared accepted execution start; records durable before overrides (`model`/`arguments`) and Tool result constraints | harness/domain/call.state:start |
| duraagent.harness.domain.SessionRepository | Domain-owned atomic creation and committed-history persistence contract | architecture/layers.component:repository |
| duraagent.harness.domain.SessionCreatedEvent | Creation Event with choices, binding and metadata | harness/domain/records.class:events |
| duraagent.harness.domain.SessionMetadataUpdatedEvent | Durable shallow-merge metadata update Event for an existing Session | harness/domain/records.class:events |
| duraagent.harness.domain.UserInputEvent | User-provided conversation Event | harness/domain/records.class:events |
| duraagent.harness.domain.ResumeRequestedEvent | Input event requesting a new processing turn without adding a prompt | harness/runtime/session-activation.sequence:limit |
| duraagent.harness.domain.TurnLimitReachedEvent | Persisted user-facing notification of an exhausted turn, never a self-activation input | harness/runtime/session-activation.sequence:limit |
| duraagent.harness.domain.ModelReportedEvent | Input event carrying a model report, not a Final result | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ToolReportedEvent | Input event carrying a Tool response, not a Final result | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ExternalInputEvent | Source-named external notification admitted through the owning Session's Agent Inbox | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ModelCallRequestEvent | Model variant of Call request | harness/domain/records.class:request |
| duraagent.harness.domain.ToolCallRequestEvent | Tool variant of Call request, preserving its sole source relationship in origin | harness/domain/records.class:request |
| duraagent.harness.domain.ModelToolCall | Model-supplied tool call ID, name and arguments, scoped to its response | harness/domain/records.class:proposal |
| duraagent.harness.domain.ToolResponse | Tool-report payload requiring validation; arrival is a ToolReportedEvent | harness/domain/records.class:start |
| duraagent.harness.domain.ModelResultEvent | Definitive model variant of Final result | harness/domain/records.class:final |
| duraagent.harness.domain.ToolResultEvent | Definitive tool variant of Final result, referencing its accepted Call | harness/domain/records.class:final |
| duraagent.harness.domain.ContributedEvent | Descriptive extension-owned Event, not a lifecycle command | harness/extensions/contracts.class:interception |
| duraagent.harness.domain.CallReportTransformedEvent | Durable record of an after-interceptor report transformation before finalization | harness/domain/records.class:process |
| duraagent.harness.domain.CallAttemptFailedEvent | Known invocation failure without final completion | harness/domain/records.class:process |
| duraagent.harness.domain.CallRetryScheduledEvent | Durable retry arrangement under the same Call identity | harness/domain/records.class:process |
| duraagent.harness.runtime.ExecutionPoint | Bound participant metadata without copied domain state | harness/execution/contracts.class:participants |
| duraagent.harness.runtime.ModelInput | Execution-side input projected for a Model Call | harness/execution/contracts.class:input |
| duraagent.harness.runtime.ModelResponse | Unaccepted model report, including truncated output | harness/execution/call-execution.activity:report |
| duraagent.harness.runtime.ModelInvocation | Detached actual model invocation snapshot | harness/execution/contracts.class:observation |
| duraagent.harness.runtime.ToolInvocation | Detached local tool invocation snapshot | harness/execution/contracts.class:observation |
| duraagent.harness.runtime.InvocationResult | Detached terminal completion and exception category | harness/execution/contracts.class:observation |
| duraagent.harness.runtime.InvocationContext | Model/tool terminal snapshot union | harness/execution/contracts.class:observation |
| duraagent.harness.extensions.api.InvocationObserver | Read-only synchronous start/finish observation, without a continuation | harness/extensions/contracts.class:terminal-observation |
| duraagent.harness.extensions.api.ModelInputProjector | Synchronous pure projection hook composing ModelInput at the execution boundary | harness/extensions/contracts.class:projection |
| duraagent.harness.extensions.api.RetryPolicy | Synchronous invocation-failure classifier returning an optional RetryDecision | harness/extensions/contracts.class:retry |
| duraagent.harness.runtime.RunContext | One process-local leased invocation identity | harness/extensions/contracts.class:wrapping |
| duraagent.harness.runtime.ObservationContext | Detached process-local Runtime observation ownership, not durable identity | harness/extensions/contracts.class:observation |
| duraagent.harness.runtime.current_observation_context | Read the current Runtime observation owner without execution authority | harness/extensions/contracts.class:observation |
| duraagent.harness.runtime.EphemeralUpdate | Best-effort non-durable model token delta or tool progress chunk, never persisted | harness/extensions/contracts.class:observation |
| duraagent.harness.runtime.emit_ephemeral | Emit an optional best-effort EphemeralUpdate to active local subscribers | harness/extensions/contracts.class:observation |
| duraagent.harness.runtime.has_ephemeral_subscribers | Check whether any ephemeral subscriber is active for a Session | harness/extensions/contracts.class:observation |
| duraagent.harness.runtime.SessionSummary | Client-agnostic persisted and local-activation summary for one Session | harness/runtime/session-access.sequence:inspection |
| duraagent.harness.runtime.RuntimeNotification | Best-effort process-local Runtime notification carrying an updated SessionSummary | harness/extensions/contracts.class:observation |
| duraagent.harness.extensions.builtin.telemetry.TelemetryConfig | Validated optional observation settings | extensions/builtin/telemetry.sequence:invocation |
| duraagent.harness.extensions.builtin.telemetry.telemetry | Construct an optional observation bundle without SDK resources | extensions/builtin/telemetry.sequence:invocation |
| duraagent.harness.extensions.builtin.telemetry.register | Register builtin.telemetry through the ordinary typed registry | extensions/builtin/telemetry.sequence:invocation |
| duraagent.harness.extensions.builtin.skills.SkillsConfig | Typed explicit roots and optional selected names | extensions/builtin/skills.sequence:discovery |
| duraagent.harness.extensions.builtin.skills.skills | Construct required ordinary skill load/resource tools | extensions/builtin/skills.sequence:disclosure |
| duraagent.harness.extensions.builtin.skills.register | Register builtin.skills through the ordinary typed registry | extensions/builtin/skills.sequence:discovery |
| duraagent.harness.extensions.builtin.compaction.CompactionConfig | Validated context compaction thresholds, retention and prompt settings | extensions/builtin/compaction.sequence:compact |
| duraagent.harness.extensions.builtin.compaction.compaction | Construct required durable compaction interceptor and ModelInput projector | extensions/builtin/compaction.sequence:compact |
| duraagent.harness.extensions.builtin.compaction.register | Register builtin.compaction through the ordinary typed registry | extensions/builtin/compaction.sequence:compact |
| duraagent.harness.extensions.builtin.compaction.COMPACTION_EVENT_NAME | Stable ContributedEvent name for durable context compaction facts | extensions/builtin/compaction.sequence:projection |
| duraagent.harness.extensions.builtin.compaction.DEFAULT_SUMMARY_PROMPT | Default summarization instruction for derived compaction Model Calls | extensions/builtin/compaction.sequence:compact |
| duraagent.harness.runtime.ModelDescriptor | Discoverable model identity within a configured provider instance | harness/execution/contracts.class:catalog |
| duraagent.harness.runtime.Provider | Abstract model discovery and prepared-input invocation port | harness/execution/contracts.class:provider |
| duraagent.harness.runtime.parse_model_selector | Decode only a canonical percent-encoded provider/vendor/model selector, without discovery | harness/execution/contracts.class:catalog |
| duraagent.harness.runtime.ToolResultSpec | Tool result schema and optional deadline, without a second copy of requested input | harness/execution/call-execution.activity:delivery |
| duraagent.harness.runtime.Continue | Interceptor permission, proposed contributions, and controlled before/after overrides | harness/execution/call-execution.activity:before |
| duraagent.harness.runtime.RetryDecision | Classified retryability, optional scheduled retry time and optional failure reason | harness/execution/call-execution.activity:retry |
| duraagent.harness.runtime.Reject | Interceptor rejection and proposed descriptive Events | harness/execution/call-execution.activity:reject |
| duraagent.harness.runtime.Await | Proposed derived requests; requests themselves establish blocking | harness/execution/call-execution.activity:derive |
| duraagent.harness.runtime.RunLeaseLostError | Report lost execution authority | harness/runtime/session-activation.sequence:lease |
| duraagent.harness.runtime.prepare_model_input | Project accepted domain facts into bounded execution input | harness/execution/contracts.class:input |
| duraagent.harness.runtime.create_runtime | Assemble Harness execution around injected infrastructure ports | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.Runtime | Harness environment and Session-coordination facade with host-supplied ports | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.SessionAlreadyExistsError | Strict creation did not create the requested Session | harness/runtime/session-access.sequence:creation |
| duraagent.harness.runtime.SessionNotFoundError | The requested Session has no accepted history | harness/runtime/session-access.sequence:inspection |
| duraagent.harness.runtime.SessionBindingError | Reject execution with capabilities that differ from the accepted Session binding | harness/extensions/contracts.class:binding |
| duraagent.harness.runtime.SessionConfigurationError | Reject invalid settings before Session creation without masking storage failures | harness/extensions/contracts.class:resolution |
| duraagent.harness.runtime.InputRejectedError | Reject invalid or conflicting input without reclassifying storage or execution failures | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.create_runtime_for_profile | Apply Profile defaults only to new Sessions | harness/domain/model.class:profile |
| duraagent.harness.extensions.api.ExtensionSpec | Selected extension identity, version and configuration | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.ExtensionRegistry | Validate and resolve explicitly registered factories | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.ExtensionConfigurationError | Preserve typed validation failure category and cause separately from factory failures | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.typed_value | Validate finite JSON against an extension-owned dataclass, including nested defaults | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.Extension | Bundle supported contributions | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.LifecycleHook | Optional async extension start/stop hook | harness/extensions/contracts.class:lifecycle |
| duraagent.harness.extensions.api.CallContributions | Ordered interception and wrapping contributions | harness/extensions/contracts.class:interception |
| duraagent.harness.extensions.api.BoundTool | Tool declaration with optional local execution | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.ToolHandler | Typed local tool callable receiving arguments and ToolContext | harness/extensions/contracts.class:tool-context |
| duraagent.harness.extensions.api.ToolContext | Frozen read-only tool execution context and cancellation signal | harness/extensions/contracts.class:tool-context |
| duraagent.harness.extensions.api.ToolRuntimeHandle | Controlled sub-session operations exposed to local tool handlers | harness/extensions/contracts.class:tool-context |
| duraagent.harness.extensions.api.BoundProvider | Ordinary provider-instance contribution | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.ProviderBinding | Required provider identity, adapter type and owning extension identity | harness/extensions/contracts.class:binding |
| duraagent.harness.extensions.api.ToolDefinition | Name, description and input contract within BoundTool | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.InterceptorBinding | Hook, identity, version, phases and configuration within binding | harness/extensions/contracts.class:binding |
| duraagent.harness.extensions.api.SessionBinding | Required execution capabilities, not current Profile defaults | harness/extensions/contracts.class:binding |
| duraagent.harness.extensions.builtin.builtin | Factory exposing inquiry and configured tool approval through public contracts | extensions/builtin/tool-approval.sequence:approval |
| duraagent.harness.extensions.builtin.BuiltinConfig | Typed inquiry/approval settings owned by builtin | extensions/builtin/tool-approval.sequence:approval |
| duraagent.harness.extensions.builtin.register | Register builtin's typed factory and return its trusted declaration | extensions/builtin/tool-approval.sequence:approval |
| duraagent.harness.codec.encode_event | Serialize a proposed or accepted record without a storage envelope | harness/domain/records.class:events |
| duraagent.harness.codec.decode_event | Validate and reconstruct the serialized record | harness/domain/records.class:events |
| duraagent.harness.testing.MockModelProvider | Scripted provider exercising the real execution path | harness/execution/call-execution.activity:report |
| duraagent.harness.testing.MOCK_MODEL | Explicit canonical model choice for scripted execution scenarios | harness/execution/contracts.class:catalog |
| duraagent.services.testing.create_store | Select the real persistence adapter outside the Harness for its contract suite | harness/execution/call-execution.activity:after |
| duraagent.services.bootstrap.create_app | Compose authenticated transports, mount endpoints and manage initialized Runtime lifetimes | services/protocol/session-interaction.sequence:routing |
| duraagent.services.application.runtime.RuntimeEndpoint | Transport-neutral Service use cases accepting optional creation overrides | services/protocol/session-interaction.sequence:rest |
| duraagent.services.protocol.SessionOverrides | Optional Service creation fields preserving omission separately from explicit values | services/protocol/session-interaction.sequence:rest |
| duraagent.services.protocol.RequestError | Expected Service request rejection, distinct from an execution outcome or internal fault | services/protocol/session-interaction.sequence:rest |
| duraagent.services.protocol.SessionIdentity | Persisted Session identity without reconstructed state or presentation metadata | services/protocol/session-interaction.sequence:discovery |
| duraagent.services.protocol.EphemeralUpdateItem | Transport-independent best-effort ephemeral progress update without a history index | services/protocol/session-interaction.sequence:stream |
| duraagent.clients.cli.transport.HttpConnection | Client implementation of REST operations and live Event subscriptions | services/protocol/session-interaction.sequence:rest |
| duraagent.clients.cli.transport.ServiceError | Explicit transport failure, never a successful agent result | services/protocol/session-interaction.sequence:failure |
| duraagent.clients.web.create_app | Compose the independent local Web host and explicitly mapped upstream transport | clients/web/browse.sequence:read |

### Record and transition surface

Event types end in `Event`; their encoding uses version `1`, `session_id` and
`event_id`, with `call_id` on Call records. Unsupported encodings are rejected.
`ModelReportedEvent(report=...)` and `ToolReportedEvent(report=...)` carry
wire-neutral reports; `ExternalInputEvent(source, name, value)` carries a named
finite-JSON observation. Resume and turn-limit records follow RUN-006. Fresh
identities may be allocated when omitted; their generation format is unspecified.

| API | Observation or transition |
| --- | --- |
| `Session.replay(history)`, `Session.accept(*events)` | Reconstruct or atomically validate accepted facts |
| `Session.version` | Number of committed or candidate facts represented, including state-neutral facts |
| `Session.call(call_id)`, `Session.calls` | Materialized current-work entities; unknown or retired identities are rejected |
| `Session.quiescent` | No outstanding domain work or continuation, independently of Runtime residency |
| `Session.next_request()` | Propose the next request without accepting or executing it |
| `Session.failure_results(call_id, reason)` | Propose the complete causal failure batch under DEP-006, without changing history |
| `call.request`, `start`, `result`, `status` | Typed lifecycle observations; model suggestions are `result.tool_calls` |
| `call.attempt_failure`, `call.retry` | Latest observed failed attempt and its optional accepted retry arrangement |
| `call.derived`, `recipient`, `waiting`, `received(point)` | Aggregate-owned relationship observations |
| `call.derive(request, point=..., key=...)` | Propose through `Session.derive_call`; reuse equal work at a stable position or reject a conflict |

Session builds its entities by applying facts; querying does not construct an
event wrapper. Session implements relationship queries through
`derived_calls`, `call_recipient`, `call_waiting` and `received_calls`; the latter
accepts an optional point, with omission selecting all recipients at the current status.
Derivation acceptance revalidates source coordinates against that Session.

Before points are bound interceptor IDs; `execution` denotes the Harness base
execution point above the external adapter;
`result` denotes model output, with its response-scoped `tool_call_id` as key.
Wrapper points are `extension-id:model_call:wrap:index` or
`extension-id:tool_call:wrap:index`, using the zero-based position within that
extension's wrappers at the hook. Binding contracts construct and query these
identities; `SessionBinding.execution_points(hook)` includes the base execution point
and bound wrappers, not interceptor or run roles. Forwarding preserves the recipient.
The source pair is stored only in request `origin`; binding versions/configuration
remain in SessionBinding. CAL-002 and DEP-001–DEP-006 define these identities and routing.

`SessionChoices.tools` records an ordered selection of tool names. `None` uses
the bound catalog; an empty tuple selects no tools. Profile tool choices become
these initial Session choices, so changing a Profile cannot change an existing
Session's prepared tool catalog.

`ModelResponse.final_result()` and `ToolResponse.final_result()` construct candidate
result Events, not accepted facts. Tool conversion requires an authoritative receipt
time. `Session.accept(*events)` applies a candidate fact batch and validates
ownership, start, deadline, schema and finality. A response is not itself an Event.
Report admission stamps the authoritative receipt time and checks report identity,
start, schema and deadline through domain rules before committing the report Event
and pending disposition. Receipt eligibility is not finalization readiness:
outstanding derived work may delay completion without invalidating a started
Call's otherwise valid report.
Final acknowledgement compares the candidate produced by
the same response conversion, preserving the committing Event's own metadata.
`Session.accept` MUST NOT mistake a report Input event for a Final result.
The Harness execution flow records report arrival in the Session stream, stages it, applies
after interception, and atomically accepts resulting Events with input acknowledgement.
Nondefinitive reports are rejected at ingress. After interception receives the
staged report; recovery and final commitment follow RUN-002–RUN-004.

`Interceptor.intercept(session, call_id, point, *, report=None)` receives a read-only
Session version, Call identity and ExecutionPoint. Its `phase` is `before` or `after`;
model/tool invocation wrappers receive phase `execution`. ExecutionPoint contains
`origin_id`, `origin_version`, `hook`, `phase` and `point` only.
Participants query `session.call(call_id).received(point.point)` for routed work,
derive through `session.derive_call(call_id, request, point=point.point, key=...)`,
and, for interceptors, construct ContributedEvent with the bound origin metadata. Execution validates
every returned coordinate; full Session access does not authorize impersonation.

Call wrappers use `wrapper(session, call_id, point, call_next)`; `call_next()` binds
the next point internally and accepts no replacement inputs. Run and observation
wrappers use their RunContext or HistoryEntry and continuation, not a Call context.
Model input projectors use `projector(session, request, model_input) -> ModelInput`
and run synchronously inside `prepare_model_input(request, session, tools, *, projectors=())`
in extension declaration order.
The terminal Provider uses `complete(model_input, *, session_id, call_id)` and
returns ModelResponse, never derived work. BoundTool handlers receive fixed typed
arguments and a frozen read-only `ToolContext`; deriving tool behavior belongs
in wrappers above that handler. EXT-004, EXT-005, EXT-008, EXT-009 and EXT-012 define decisions and context.
Retryable transport failures use `ConnectionError` or `TimeoutError` with a
safe, client-visible reason; adapters translate provider-specific transient errors.
The independent `Provider.models()` operation returns `tuple[ModelDescriptor, ...]`
under MOD-003; it takes no Session or Call argument.

### Event ingress and activation surface

| Runtime API | Contract |
| --- | --- |
| `models()` | Query and validate provider model identities without Session access, under MOD-003 |
| `submit_event(event)` | Admit to the Agent Inbox identified by `event.session_id` under SES-006, EVT-003 and RUN-001 |
| `submit_message`, `submit_tool_result` | Typed conveniences over that ingress |
| `initialize()` | Initialize storage without execution |
| `start(idle_retention=...)`, `close()`, `async with` | Idempotent host-owned activation and extension lifecycle under EXT-011; nonnegative retention in seconds |
| `activate(session_id=...)` | Coalescible hint, without resume input or budget reset |
| `run(session_id=...)` | Low-level bounded turn for embedding and recovery drivers |
| `wait_idle(session_id=...)` | Wait without owning/cancelling execution; propagate logged execution errors |
| `inspect_activation(session_id=...)` | Read `active`, `idle` or `absent` and retained `activation_id` (`None` when absent) |

RUN-006, RUN-011 and RUN-012 define turn eligibility and residency. Starting,
restarting or waking Runtime does not bypass exhaustion. Service owns Runtime
lifetime independently of client connections; hosts authorize external notifications.

### Storage and test-driver surface

`SessionRepository` owns atomic creation and detached committed-history reads;
an absent Session has empty history. `HistoryEntry` contains `index`, `recorded_at`
and `event`. `RuntimeStore` extends that port; `ToolExecutions` records effect evidence.
The Agent Inbox is implemented through the existing Session-scoped operations below,
not a separately created mailbox, independent repository or additional public API.

| Operations | Contract |
| --- | --- |
| `create_session(event=...)` | Return whether creation won atomically (RUN-008) |
| `list_sessions()` | Return all persisted Session IDs as a unique tuple in ascending, case-sensitive lexical order, without replay or activation (SVC-006) |
| `read_snapshot` | Coherent `SessionSnapshot(history, pending_inputs)` (RUN-009) |
| `enqueue(item=...)`, `pending_inputs`, `read_response` | The addressed Session's Agent Inbox: atomic history admission, pending disposition and readiness; report payload access (SES-006, RUN-001, RUN-007) |
| `stage_result(response=...)`, `staged_result` | Admit a report once, then retain its pending acknowledgement handle (RUN-002) |
| `append(events=..., expected_next_index=..., consume_result=..., consume_inputs=...)` | Atomic new facts, optional report acknowledgement and ordinary input dispositions under the execution fence; never reappend admitted inputs (SES-002, RUN-002) |
| `acquire_run`, `release_run` | Execution authority (RUN-005) |
| `read_turn`, `begin_turn`, `begin_operation`, `finish_operation`, `mark_idle` | Durable turn boundary and attempt reservations (RUN-006) |
| `pending_sessions` | Discover eligible durable work (RUN-011) |
| `read_tool_call`, `claim_tool_call`, `complete_tool_call` | Known-effect evidence and trusted retry (RUN-003, RUN-010) |

`Runtime.create_session` is idempotent by default; `exist_ok=False` raises
`SessionAlreadyExistsError` when creation loses. `Runtime.inspect_state` reconstructs
the coherent snapshot without requiring execution ownership or matching bindings.
Admission returns `created` and the admitted `item`. Staging's opaque `result_id`
identifies that input acknowledgement, not the Final Event. Input admission,
staging and consumption are processing states of the same durable report.
`StagedResult.created` identifies newly admitted reports for post-commit observation,
not another durable state. Pending dispositions must reference matching committed facts.
The ports do not prescribe database tables.

Final-result, observed-failure and derivation commits settle the corresponding
attempt reservation atomically. History and effect ports share authority and the
injected receipt clock. An admitted receipt superseding a stale read is signalled
by `ReceiptPendingError`; execution reselects evidence.
`SessionVersionConflictError` requires reloading and deciding against the current
facts instead of committing stale interception decisions.
RUN-006, RUN-007 and RUN-011 govern concurrent input, exhaustion and readiness,
including arrivals during commitment.

`create_store(location=..., now=...)` selects a real adapter; reopening the location
recovers its records. `MockModelProvider` binds scripted reports to the current
Session/Call, records prepared input and raises scripted errors. Neither implements
domain transitions. Fault injectors forward public ports and may fail before or
after a write, rather than subclassing an adapter or simulating its business logic.
Adversarial tests may alter public values, but accepted state remains isolated
under SES-003. GOV-001 defines the suite's evidence boundaries.

## Service transport

The v1 baseline uses REST for commands/queries and WebSocket for newly committed
Events plus optional best-effort ephemeral progress updates. It does not expose
a second agent engine, arbitrary remote method invocation, runtime scheduler
controls or cancellation commands.
Automatic activation is a Harness guarantee hosted by Service, not a client command.
This network API is an adapter over Service capabilities, not the contents of
`duraagent-services-protocol`. That package contains only transport-independent
Service input/output contracts, which Services and Clients may both use. Neither
the Service data contracts nor the network API define presentation summaries,
conversation-answer selection or user interaction flows. Clients own those
interpretations and any decision to wait, refresh, retry or reconnect.

**Boundary between ephemeral progress streams and durable committed Events:**
Durable committed Events (`type="event"` with zero-based `index`, closed by
`type="checkpoint"` with `cursor`) are the sole authoritative record of
`Session` state, replay, and reconnect catch-up. Ephemeral updates
(`type="ephemeral"` carrying an `EphemeralUpdateItem` with `session_id`,
`call_id`, `kind` of `"model_delta"` or `"tool_progress"`, `text`, `data`, and
`timestamp`) are best-effort, transient live signals from active providers or
local tools. Ephemeral updates have no history `index` or `cursor`, MUST NOT be
persisted to `Session.history` or `Store`, MUST NOT advance `after_sequence` or
WebSocket `checkpoint` cursors, MUST NOT be replayed on reconnect, and MUST NOT
block, fail, or alter durable `ModelCall` or `ToolCall` execution when delivery
fails or subscribers are slow or absent.

### SVC-001 — REST resources preserve Harness semantics

`GET /v1/runtimes/{runtime}/models` returns `ModelResource[]` for the selected
Runtime's globally configured provider contributions. Each resource contains `name`, `provider_id`, `provider_type`,
`vendor` and `model_id`, following MOD-003. It requires no Session and performs no
Session admission or execution. Discovery failures use the request-handler failure
boundary, not a successful empty list. Resources contain identity data, not picker
selection, presentation order, a recommended model or client interaction policy.

All Session paths below start with `/v1/runtimes/{runtime}/sessions`. Path identifiers are
URL-encoded strings. POST bodies MUST be finite JSON objects with the declared
fields; unknown fields, duplicate keys and wrong types are rejected before Harness
admission. Collection discovery returns `SessionIdentity[]`; creation and inspection
return `SessionResource`; input submission returns `InputReceipt`; history returns
`HistoryItem[]`.
Service input/output types are in `duraagent.services.protocol`. HTTP body schemas
belong to the endpoints; JSON decoding and response schemas belong to each
transport adapter, not to the shared input/output package.
`SessionResource` contains `session_id`, the committed fact-count `version`, fixed
`config`, `metadata`, current-work `calls` and pending-input identity/type
references. Calls include their identities, domain status and derived-work waiting
relation, request, start, result, latest attempt failure and retry arrangement.
Completed Calls retained by the current work segment MUST also be represented;
retirement removes them from this resource, not from history. Configuration,
Calls, version and pending dispositions MUST come from one coherent snapshot.
This resource MUST NOT collapse domain progress, execution residency and previous
outcomes into a synthetic Session state or select a "latest answer".
Historical results remain available through complete history.

`InputReceipt` contains exactly `session_id`, `event_id` and `created`. It confirms
durable admission, not processing or Call success. Every input operation, including
resume, returns the accepted identity; duplicate admission returns the original
identity with `created=false`. The response MUST NOT wait for a processing turn,
model invocation, tool execution or idle boundary.

| Method and suffix | Body | Result |
| --- | --- | --- |
| `GET` collection (no trailing slash) | None | 200, persisted `SessionIdentity[]` ordered by `session_id` (SVC-006) |
| `POST` collection (no trailing slash) | `session_id`, `model`; optional `SessionOverrides` fields described below | 201, strict creation |
| `GET /{session_id}` | None | 200, coherent state inspection |
| `GET /{session_id}/history` | None | 200, all accepted Events with zero-based `index`, `recorded_at`, `event` |
| `POST /{session_id}/messages` | `content`; optional `input_id` | 200, InputReceipt |
| `POST /{session_id}/events` | `event` (versioned Input event encoding) | 200, InputReceipt; not arbitrary domain-event injection |
| `POST /{session_id}/continuations` | Optional `input_id` | 200, InputReceipt for a ResumeRequestedEvent |
| `POST /{session_id}/calls/{call_id}/receipts` | `outcome`, `result` | 200, InputReceipt for an ordinary Tool response |

Expected rejections use `{"error":{"code":...,"message":...}}`: invalid request
400, missing Runtime/Session 404, and state/binding/execution conflicts 409.
Authentication uses 401. HTTP 200 MUST NOT imply a successful Final result.
Recovery diagnostics are execution-layer information, not a fourth Call status.
An `input_id` retries the same admission without replacing its first payload.
Inquiry responses use the ordinary
receipt endpoint; no core question-answer or domain confirmation endpoint is required.
Creation also accepts optional `context_window_tokens`, `max_operations_per_run`,
`tools` and `extension_config` (extension ID to field object). Omitted optional
fields MUST inherit Runtime-global values; default arguments MUST NOT silently
replace them with `""` or `null`. Explicit empty prompts, empty tool lists and
nullable model choices retain their distinct meanings. `SessionResource.config`
includes the effective `extension_config` projected from recorded extension
requirements. Invalid overrides MUST NOT create a Session or invoke an effect.
Global file selection, parsing and trusted registration belong to host composition,
not the domain or transport-independent Service types. Host secrets including
Service tokens, provider credentials and exporter authorization MUST NOT be
persisted as Session configuration or copied into history/logs.
Automatic execution belongs to the started Runtime, separately from the admission
response, and survives disconnection. The
continuations endpoint is explicit durable resume input, not a volatile activation
hint. Its optional `input_id` deduplicates retries; a new request without that field
receives a fresh event identity. It is one way to continue after a turn limit;
a new prompt or any other new Input event also resumes the Session.

### SVC-002 — Explicit routing and shared host ownership

`GET /v1/runtimes` lists the host's configured names. A request addresses a Service,
a Runtime name and a Session identity; Session identity alone is not sufficient.
Several clients MUST be able to inspect/use the same initialized Runtime, while
one client may select different Runtime names or different Service URLs.
Multiple clients may concurrently subscribe to and operate on the same Session.
The Session belongs to the host, not to a connection; each client owns its local
read model and synchronization progress, not an independent execution of that Session.
The Service composition root initializes Harness instances, not individual requests.
Clients closing their HTTP sessions or subscriptions MUST NOT stop shared Harness
instances. Store selection is host configuration; deliberately sharing storage
also shares its Session namespace and execution authority.

### SVC-003 — Live Events and client-owned synchronization

`GET /v1/runtimes/{runtime}/sessions/{session_id}/events` upgrades to a
read-only subscription. The client first sends
`{"type":"authenticate","token":"..."}`; authentication precedes target lookup.
Subscription query parameters are rejected. The server reads the current committed
history tail and sends `{"type":"checkpoint","cursor":N}` to establish readiness.
That read defines the subscription boundary: Events at or before `N` MUST NOT be
pushed. Each subsequently committed Event is sent in order as
`{"type":"event","item":HistoryItem}`, followed by a checkpoint for each nonempty
batch. Events MUST NOT be coalesced into only the last Event of a batch.
The durable source is the complete durable Session stream, not best-effort
observers or transient model tokens. It includes admitted input/report facts
even while their processing is pending, and known failure/retry facts without
Call completion. Each connection has an independent delivery position.

After readiness (`checkpoint`), the server MAY additionally forward best-effort
ephemeral progress updates as `{"type":"ephemeral","item":EphemeralUpdateItem}`
frames between durable batches (never splitting a durable batch from its closing
`checkpoint`). Ephemeral frames carry no history `index` and MUST NOT advance
`cursor`, emit a `checkpoint`, or write to `Store`. Slow or disconnected
WebSocket subscribers MUST drop ephemeral updates rather than blocking Harness
execution. Reconnection starts at the durable tail without replaying missed
ephemeral chunks; clients reconcile live ephemeral text/progress against durable
committed `ModelResultEvent` / `ToolResultEvent` records and fall back to REST
history catch-up on reconnect.

History positions and Event identities identify overlap between a history response
and live delivery. The protocol does not prescribe a client read model, display
order, local persistence or reconnect workflow. Pending-processing dispositions
are queried separately; their corresponding received facts are already in history.

Reconnection starts at the current tail; the server does not replay missed Events
or persist client synchronization progress. REST history remains available for
client-driven catch-up; the baseline retains full Harness history with no silent
truncation. Neither subscription nor history inspection executes tools.
Client frames after authentication are rejected; commands use REST.
Errors use `{"type":"error","error":...}` and close
1008 for request/authentication rejection, 1011 for internal failure. Host shutdown
closes subscriptions with 1001; clients decide whether and when to reconnect.

### SVC-004 — Transport failure is not agent completion

Unexpected request-handler failures MUST be logged by the Service and returned
as HTTP 500 `internal_error`, without putting private exception diagnostics in
that response. Background execution failures MUST remain logged and observable
through durable facts and current Call data under RUN-013; they MUST NOT change
a successful admission into an HTTP execution failure. Cancellation is not converted
into success. Disconnecting an HTTP
client MUST NOT itself cancel an admitted Harness run; the Service runner disables
handler cancellation on disconnect. The Harness remains responsible for durable
outcomes and interruption recovery. A lost
HTTP reply does not undo admission or effects. Shutdown drains HTTP handlers for
up to 30 seconds in the standalone host, then Harness interruption/recovery rules
apply. Transport does not replay side-effecting requests.

### SVC-005 — Local, explicit host authority

The standalone host listens on loopback and requires a host-configured random
secret of at least 32 characters (`DURA_AGENT_TOKEN`). REST uses
`Authorization: Bearer ...`; WebSocket uses the first authentication frame so
browser clients do not need credentials in URLs. No history or Runtime names
are disclosed before authentication. Clients do not follow HTTP or WebSocket
redirects to forward host authority. Cross-origin browser requests are rejected;
same-origin browser integrations may use this protocol. Unauthenticated WebSocket
peers have five seconds to authenticate. HTTP bodies are limited to 1 MiB and
incoming WebSocket frames to 64 KiB.

This is one trusted host authority with access to all configured Runtimes, not
per-user or per-Session authorization. Remote deployment, TLS termination,
multi-user identity and cross-origin UI hosting require a separate deployment
policy; the baseline does not claim to implement them.

### SVC-006 — Persisted Session identity discovery

`GET /v1/runtimes/{runtime}/sessions` returns every Session identity persisted in
the selected Runtime's store as `SessionIdentity[]`. Each item contains exactly
`session_id: str`; an empty store returns `[]`. IDs appear once, in ascending,
case-sensitive lexical (Unicode code point) order, without locale collation or
normalization. A successful creation is visible to subsequent queries.
The directory includes idle Sessions, Sessions whose current work segment has
settled, Sessions waiting for external tool input and Sessions with pending work.
It survives reopening the store and Runtime; it is neither the pending-work queue
nor the resident activation set.

The application queries `RuntimeStore.list_sessions()` directly. Discovery MUST
NOT reconstruct Sessions, require matching execution bindings, query model catalogs,
invoke providers/tools, activate work, acquire execution authority, admit inputs or
change history or processing dispositions. Normal host-owned activation remains
independent of this read. Different stores have separate directories; Runtimes
deliberately sharing one store see the same persisted identities.

The operation uses the existing authentication-before-lookup and error boundary:
401 for absent/invalid authority, 404 `runtime_not_found` for an unknown Runtime,
and logged HTTP 500 `internal_error` for unexpected storage failures. Failures MUST
NOT be converted to an empty directory. The response has no state summary, title,
pagination, search, archive/delete semantics or client presentation policy.

Client `Connection.sessions()` and `HttpConnection.sessions()` return the same
identity list. `dura-agent --runtime NAME sessions` prints this JSON array on stdout
and exits 0 on success; request, transport and response-validation failures use
stderr and exit 1 without success output. The CLI needs no Harness or local store.

## Local Web client

### WEB-001 — Independently installed browsing entry

`duraagent-clients-web` MUST install and run independently of the Harness,
Service implementation and CLI, including all browser assets in its wheel.
`dura-agent-web` and `python -m duraagent.clients.web` start the same local client
host, using aiohttp and bundled HTML/CSS/JavaScript without a Node build or CDN.
Defaults are `127.0.0.1:8766` and upstream `http://127.0.0.1:8765`.
The Service MUST NOT import, mount or install this client.

The browser MUST let a user connect with an existing Service token, discover and
select a Runtime, discover its saved Sessions, and inspect a selected
`SessionResource` plus ordered `HistoryItem[]`. Refresh reloads discovery and
selected resources; disconnect clears local connection and presentation state.
The directory may be empty. History MUST retain every received event, including
unrecognized types, with position, recorded time, available type/identity and
expandable original JSON. Presentation MUST NOT invent a domain Session state or
collapse history to a latest answer. Resource and history are separate reads and
MUST NOT be presented as one atomic snapshot. Labels, keyboard-operable controls,
announced loading/error state and a narrow-screen layout MUST support basic access.

### WEB-002 — Fixed operation transport and transient authority

The Web-owned host MUST bind only to loopback, selecting a single HTTP(S) upstream
origin at startup through `--service-url`. Upstream credentials, paths, query and
fragments are not configuration inputs. Client-owned local GET resources
`/api/runtimes`, `/api/models?runtime=...`, `/api/sessions?runtime=...`,
`/api/session?runtime=...&session=...` and
`/api/history?runtime=...&session=...` forward only their corresponding public
Service GET resources. Local POST operations `/api/create?runtime=...`,
`/api/send?runtime=...&session=...`, `/api/resume?runtime=...&session=...` and
`/api/answer?runtime=...&session=...&call=...` forward only to public Session
creation, messages, continuations and the selected Call's `/receipts`, respectively.
The host MUST distinguish GET discovery from POST creation on the same upstream
Sessions path. Runtime, Session and Call identities MUST be individually path encoded,
preserving slash, Unicode, percent and dot-only identities.
Extra/duplicate parameters, arbitrary URLs, non-allowlisted methods/operations,
generic event submissions MUST NOT be forwarded. Call receipts accept exactly
`outcome` (`succeeded` or `failed`) and `result` (finite JSON), never `input_id`.
The sole live route is
GET WebSocket `/api/events?runtime=...&session=...`, mapped to the selected
Session's public `/events` subscription, with no arbitrary target or query.
Writes MUST use uncompressed `application/json` objects within the 1 MiB request
bound, with the public operation's allowed/required fields and primitive types;
duplicate keys, malformed JSON and extra fields MUST fail before forwarding.
The Service remains authoritative for semantic validation.

The Service token MUST exist only in page memory, per-request Authorization
headers and the first WebSocket authentication frame: no browser storage, cookies, URL, file persistence, server-rendered token
or access logging. Connect clears the input field; disconnect/reload discards the
token. Shared transport connections MUST NOT store default authority or cookies
that leak between browser clients. Redirects MUST be rejected without sending
the token to their destination. Cross-origin browser requests and non-loopback
Host headers MUST be rejected, without adding broad Service CORS.
All external content MUST render as text, never executable HTML.

This is a trusted local single-authority client, not remote hosting or multi-user
authorization. The Web process sees forwarded credentials, and the token still
grants full Service authority. Operators MUST trust that process and upstream;
remote upstreams require HTTPS to protect tokens in transit.

### WEB-003 — Explicit failure and obsolete-read isolation

The browser MUST distinguish loading, empty, unauthorized, unavailable and invalid
response states. Network, upstream, authentication, malformed resource and
noncontiguous history errors MUST NOT appear as successful empty data.
Unauthorized reads clear authority and require a new connection. Reads exceeding
the 15-second upstream deadline or 16 MiB response bound MUST fail explicitly,
not silently truncate history.

Runtime/Session changes, refresh and disconnect MUST invalidate outstanding reads.
Older success or failure results MUST NOT replace current selection, restore
disconnected data or clear a newer connection. The page MUST clear the previous
resource while loading and publish detail only after both selected reads succeed.
Only the selected Session identity may be rendered. Unknown event payloads remain
visible; response validation belongs to the Web client, not Service protocol types.

### WEB-004 — Model discovery and explicit Session inputs

Selecting a Runtime MUST expose its advertised `ModelResource[]` independently of
saved-Session browsing. Creation uses the exact selected `ModelResource.name`,
not a client-constructed selector. Empty, failed or malformed model discovery
MUST be explicit and MUST NOT invent an available model. The creation form
requires nonblank Session ID and model. Untouched optional fields inherit global
settings; an explicitly cleared prompt is an empty override, and reasoning text
`null` clears that model choice. Other reasoning values are free text with no
client capability enum or invented default. A JSON input exposes the remaining
Session overrides, including extension-owned configuration, without a visual
configuration editor. Conflicting duplicate inputs, malformed/duplicate/non-finite
JSON and invalid settings MUST fail explicitly, without creating a Session.
Entered configuration JSON MUST retain its numeric type semantics through browser
submission and proxy forwarding: `1.0` and `1e0` MUST NOT be rewritten as integer
`1`. Captured creation requests and explicit retries MUST preserve the original
JSON body rather than reserialize parsed numeric values.
A successful creation refreshes discovery and selects that Session only if the
user has not moved to another selection or connection meanwhile.
`session_exists` is a rejection, never successful creation or permission to overwrite.

The selected Session supports user-message submission and explicit Resume.
`InputReceipt` confirms only durable input admission; `created=false` identifies
an already admitted input, not a second execution. Success MAY trigger a resource/
history read, but failure of that read MUST NOT change admission into write failure.
Overlapping post-admission and manual refresh reads MUST restore both discovery
controls and the selected resource on success, never leave a ready view with
disabled loading placeholders.
Manual refresh remains available alongside WEB-006 live observation; there is no history polling.
Browsing, refreshing and turn-limit notifications MUST NOT trigger Resume.

### WEB-005 — Immutable write identity and uncertain outcomes

Each logical message or Resume MUST generate one `input_id` before sending.
The Runtime, Session and payload of a write MUST be captured independently of
mutable selection/read state. Pending writes disable duplicate submission for
that target. Refresh and target changes MUST NOT rewrite or automatically replay
the request. Late results MUST NOT replace another target's receipt/draft or
select a created Session over a newer user selection.

Definitive structured 4xx rejections retain the original request and draft.
A retry rejection describes that attempt only and MUST NOT clear unresolved
admission uncertainty from an earlier attempt of the same logical request.
The page MUST retain and show that uncertainty separately from the latest
attempt's rejection, including through disconnect/reconnect. Until an authoritative
receipt resolves it, editing as new input still requires duplication confirmation.
Lost connections, timeouts, 5xx replies and invalid/mismatched success responses
MUST be shown as **result unknown**, since admission may already have occurred.
Explicit retry MUST reuse the original operation, target, payload and `input_id`;
editing as a new input is a distinct action, with an explicit duplication warning
and confirmation when discarding an uncertain input's retry identity.
Creation has no input ID; retrying it MUST preserve the payload and MUST NOT treat
an existing Session conflict as evidence that the earlier creation succeeded.
No write retry is automatic.

Disconnect clears authority and displayed content, marks pending writes unknown,
and MUST NOT imply server-side cancellation. Target-scoped drafts and original
requests remain only in page memory for explicit reconnect/reselection/retry;
reload discards them. Late pre-disconnect replies MUST NOT resolve these requests
or alter a newer connection. This is not a persistent outbox.

### WEB-006 — Read-only live observation and gap-free catch-up

Selecting a Session MUST authenticate a read-only stream and validate its initial
checkpoint before requesting full history. New stream facts MUST be buffered
while catch-up reads complete, then merged by contiguous zero-based index.
The history snapshot MUST cover the initial checkpoint (including `-1` for an
empty tail); it may lead or lag later live delivery. Identical overlap MUST be
deduplicated, conflicting overlap MUST fail, and history behind the initial
checkpoint MUST NOT be accepted as caught up. Events before readiness,
noncontiguous events, regressing/repeated/jumping batch checkpoints, invalid
shapes, non-text frames and unknown envelopes MUST fail explicitly.
Valid `{"type":"ephemeral","item":EphemeralUpdateItem}` frames received after
readiness for the selected Session MAY be rendered in a separate transient live
progress region without altering the durable history buffer or cursor. Ephemeral
entries for a `call_id` MUST be cleared when the corresponding durable
`ModelResultEvent` or `ToolResultEvent` commits, and all ephemeral buffers MUST
be cleared on disconnect, reconnect catch-up, observation stop, or selection
change so no stale ephemeral text or duplicated output persists.
Unknown event payloads MUST remain original inspectable JSON, not domain objects.

New facts MUST become visible without manual refresh. Each stream batch MAY
trigger a public Session-resource GET; concurrent refreshes MUST be coalesced,
not rebuilt from event interpretations. Resource and history remain separate
snapshots. A healthy idle stream MUST NOT cause periodic history GETs.
Observation connection states connecting/live/reconnecting/stopped/error MUST
remain distinct from domain Call status and input receipt status.

Transient disconnects MAY retry only observation, with bounded backoff and a
finite retry budget. Every reconnect MUST resubscribe before full-history catch-up
to include offline facts, without regressing or replacing already observed facts.
The current target's observed-fact baseline MUST survive socket retirement and
retry-budget resets. Explicit reconnect, full Refresh, post-admission rereads and
static snapshot reads MUST validate that baseline too; none may replace or drop
its established prefix. Changing selection or disconnecting clears the baseline.
Authentication/malformed-stream failures MUST stop
automatic retries; explicit reconnect and full Refresh remain available.
If streaming transport remains unavailable during explicit Refresh, a one-shot
REST snapshot MAY be displayed with the stream error and an explicit lack of live
coverage. Such a read MUST NOT claim caught-up/live status or become polling.
Stopping observation, switching selection, refreshing, disconnecting and page
exit MUST retire obsolete sockets, timers and reads. Late callbacks MUST NOT
revive old targets, clear drafts/receipts, resubmit inputs or Resume execution.
User-requested observation stop MUST survive late successful write receipts and
their full catalog refresh. Such receipts still resolve admission and MAY trigger
a one-shot snapshot, but MUST NOT silently reopen a subscription. Only explicit
Reconnect/Refresh or a new selection enables observation again.
Last displayed facts after stream failure MUST be identified as potentially stale.

The loopback host MUST enforce existing Host/Origin checks and exact identity
query/method rules. Authentication is one exact first JSON frame within five
seconds, bounded to 64 KiB; no token in URL/subprotocol/cookie/log.
Additional application messages MUST NOT be forwarded. Redirects MUST be blocked
before a second handshake or token forwarding. Host subscription concurrency is
bounded to eight with a separate HTTP pool; upstream handshakes and forwarding
writes are bounded to five seconds, frames to 1 MiB. Healthy streams MUST NOT
inherit the HTTP total deadline. Either peer's closure, cancellation or host
shutdown MUST close the paired connection and retire relay tasks.
The browser bounds initial/batch checkpoint waits to ten seconds and both
catch-up buffers and uncheckpointed batches to 4,096 facts / 8 MiB, failing
explicitly on overflow. Automatic reconnect permits at most five retries,
delayed 0.5/1/2/4/8 seconds, per explicit observation cycle.

### WEB-007 — Public-fact inquiry answers and builtin approval boundary

The Web client MUST recognize answerable builtin `inquire` Calls only from
version-1 public request/start facts: tool kind, executing status, matching
Session/Call identities, a declared start/result specification, text prompt,
and no final result. Duplicate or inconsistent identities and unsupported
encodings/schemas MUST NOT generate a new-answer form; the original facts remain
inspectable. Question wording and `waiting` alone MUST NOT infer answerability
or approval permission. Available structured origin/parent information MUST be
displayed as text along with the inquiry Call identity and question.

The user MUST be able to submit a text string or an explicit JSON value,
including real boolean true/false distinct from their string spellings.
Malformed/non-finite JSON and integers outside the browser's exact range MUST
fail explicitly. The browser wraps the answer as `{answer: value}` with outcome
`succeeded`, targeting only the inquiry Call's existing receipt endpoint.
It MUST NOT submit a final result to the guarded parent or bypass its builtin
hook. Only that hook interprets an approval inquiry result and permits/rejects
the original tool. No client presentation fields belong in Service contracts.

### WEB-008 — Stable per-Call drafts and receipt retry semantics

Each answer MUST capture immutable Runtime/Session/Call/outcome/result and
prevent double submission. Call receipts have no client `input_id`; the
Service-generated receipt event ID MUST be nonblank and the receipt Session
must match the captured target. Explicit retry reuses the same Call and full
payload, relying on Service result deduplication rather than a new event identity.
Receipt admission MUST NOT be presented as approval permission or completion.
Conflicting, foreign and stale answers MUST be rejected without overwriting facts.

The existing unknown-outcome and obsolete-reply rules apply to answers too.
Later 4xx responses MUST NOT clear an earlier unknown; only an authoritative
receipt resolves it. Disappearance/retirement of a Call or another client's
result MUST NOT imply that the local draft was submitted. Pending/unknown
originals and explicit retry MUST survive disappearance from current resources.
Unknown answers remain immutable; editing is allowed only after definitive
rejection without prior uncertainty and only for a currently answerable Call.

Live resource updates MUST preserve each pending Call's draft, mode and focus.
Same-target background write-follow-up refreshes MUST retain the editing DOM,
cursor and ability to type throughout the read window, not hide and later
refocus it. New-answer submission MUST remain gated until the refreshed resource
confirms answerability; selection/authority changes MUST still retire old controls.
Final results or retirement MUST hide new-answer controls without losing
original submission status. Multiple Calls and Runtime/Session selections have
independent drafts/attempts. Disconnect clears authority/display and marks pending
answers unknown; same-page reconnect/reselection restores originals, while reload
discards them. No persistent outbox or automatic retry is introduced.
Successful answers refresh the full catalog and selected resources, respecting
user-stopped observation and the existing observed-history prefix invariant.

### WEB-009 — Installed local delivery and process recovery

The local product MUST be usable from built wheels outside the checkout, with
Service and builtin installed separately from the CLI/Web client environment.
Client environments MUST NOT require Harness or Service implementation packages.
The repository entry guide MUST describe source development, clean local-wheel
installation, separate host startup, model discovery and shutdown/recovery without
assuming a published package, bundled example module or test-only production mode.
API authority and model-provider login MUST be distinguished.

Acceptance MUST drive installed Web assets in a real browser and an independently
invoked CLI against a Service subprocess. Deterministic test-only Provider/tool
composition through public host APIs controls external conditions; it MUST NOT
stand in for live model-provider authentication or access verification.
Replacing the Service process with the same storage and capability binding MUST
preserve pending builtin approval and completed execution facts. The guarded tool
MUST NOT execute before approval, and completed effects MUST NOT repeat after
restart. Automatic live reconnection and explicit reconnection after the retry
budget is exhausted MUST restore an ordered, consistent observed prefix. CLI
history and browser history MUST agree after catch-up.

Restarting Web and reloading the page MUST require re-entering the API token;
page-memory drafts and retry identities do not survive reload. Reconnecting with
authority MUST discover saved Sessions and their durable history. Restarting only
the Web process does not clear an already loaded page's memory. Process acceptance
MUST clean up its own hosts and report startup/exit failures without logging tokens.

## Executable contracts and change discipline

### GOV-001 — Traceable behavioral contracts and supporting checks

Behavioral contract scenarios establish conformance to the numbered requirements.
Their purpose is independent of test level: a pure domain rule can be a unit test,
real Runtime/storage cooperation an integration test, and an installed client
workflow a system test. Acceptance tests establish explicit consumer acceptance
goals against documented delivery criteria. Public APIs, requirement markers and
multiple components alone do not make a scenario an acceptance test.

Every numbered requirement MUST have independently authored evidence tagged
`@pytest.mark.requirement("ID")`; every referenced ID must exist. Every behavioral
requirement (outside ARC/GOV) MUST have a scenario explicitly marked
`pytest.mark.contract`, on the module or test function, at its appropriate level.
Architecture and documentation references alone cannot satisfy behavioral
evidence. ARC requirements use dependency checks and, where applicable,
installation or public-boundary contracts; GOV requirements use documentation
checks. Structural checks MUST NOT claim the contract marker.

Each contract scenario states the relevant precondition, consumer action and
observable outcome. Derive assertions from vocabulary, ownership and numbered
rules, not incidental implementation behavior. Check rejected operations leave
accepted state intact, and check restart, identity and external effects where the
criterion requires them. Use the real subject through declared public contracts;
deterministic providers, tool handlers and fault injection at infrastructure ports
control external conditions rather than replacing the behavior being accepted.

Scenarios may adapt to a new implementation without prescribing its inheritance,
backing fields, freezing mechanism or private layout. Construct inputs through
public APIs; object corruption that bypasses constructors belongs to defensive
implementation regressions. Unmodeled internal types need not have globally unique
names. Contract failures remain failures: no skips, expected failures or
test-local replacement implementations. Structural checks establish dependency or
documentation consistency, not behavior. Review definitions, guards and recovery
branches against linked assertions, including rejections; traceability alone does
not establish acceptance.

| Location | Evidence |
| --- | --- |
| `tests/unittests/<distribution>/` | Isolated modules and domain rules, including public contracts and defensive regressions |
| `tests/integration/<owner>/` | Real component cooperation, including Runtime, extension, SQLite and transport contracts |
| `tests/system/<owner>/` | Complete browser, process and installed-distribution flows |
| `tests/acceptance/system/` | Explicit installed-product recovery and composed-capability acceptance goals |
| `tests/unittests/duraagent-workspace/` | Package dependency, workspace/build and specification consistency checks |
| `tests/_support/harness.py` | Shared pure Harness fixtures, unchanged in isolated-wheel execution |
| `tests/_support/runtime.py` | Concrete storage/network fixtures imported only by projects that require them |

Each kind/owner directory is an independent pytest project. The root runner
aggregates separate pytest processes; recursive collection does not merge nested
pytest configurations. See the [test guide](../tests/README.md) for owner names,
unit target mapping, fixture boundaries and commands.

Discover contract evidence recursively across projects, identifying scenarios and
diagrams by relative path rather than basename. Public-import and no-bypass
checks include each contract's helpers, project-local fixtures and copied process
workers. The isolated Harness wheel runs the same pure contract scenarios and
shared fixtures outside the checkout, with no outer package fixtures or source
imports. Implementation regressions may inspect private details but do not
thereby become normative evidence; platform guards on non-contract process tests
remain intact. Client-only tests remain independent of Harness/Service
implementation. Shared process helpers use explicit support imports.

Each vocabulary term must justify at least one rule, appear in a diagram as a
class, state or explicit role, and have scenarios covering all its requirements.
Use exact vocabulary, `@models` for code-name mappings and `' @role Term` for roles.

| Vocabulary | Diagram boundary annotation | Scenario marker |
| --- | --- | --- |
| Domain | Default | `terms` |
| Execution | `' @boundary execution` | `mechanism` |
| Extension interfaces | `' @boundary extension` | `mechanism` |
| Architecture | `' @boundary architecture` | `architecture` |
| Builtin capability | `' @boundary builtin` | `builtin` |

These vocabularies remain distinct. All have the same coverage and reference
checks; execution/runtime views can reference domain concepts without owning
their rules. Domain views exclude execution/composition requirements; Runtime
views delegate Call, derivation, model-input and interception semantics.

Each relationship, transition and execution/recovery branch belongs to a region
delimited by `' @contract name REQUIREMENT-ID ...` and `' @contract-end`.
Link it with `@pytest.mark.diagram("relative/path/topic.type:name")`, relative to
`docs/specs` without `.puml`. References resolve in both directions and cover the
region's requirements. Shared member references follow the rules at the start
of this document; prose-only behavior is permitted.

Only actual PlantUML delimiters may match `@start` or `@end` followed by a word:
VS Code scans raw comments too. The `@contract-end` spelling preserves complete
previews. Annotations provide traceability, not generated semantics.

### Validation

Use the affected project from the evidence table for focused changes. Full validation:

```bash
uv run --no-sync python tools/test_projects.py
uv run --no-sync pyright
uv run --no-sync ruff format --check packages tests examples tools/test_projects.py
uv run --no-sync ruff check packages tests examples tools/test_projects.py
uv build --all-packages
```

All test levels are required for full validation. Within a project,
`pytest -m contract` selects normative behavioral evidence; `-m acceptance`
selects only consumer acceptance scenarios. Requirement markers provide
traceability, not a test-level classification. A project with no selected cases
keeps pytest's nonzero empty-selection result.
State-sequence scenarios compare
every valid prefix and replay with an independent oracle, including invalid batch
prefixes. Distribution system tests use isolated installs constrained by `uv.lock`
and never invokes a model. Process-recovery regressions interrupt real workers at
admission, staging, effects and commits, then reopen SQLite using a deterministic
lease clock; they do not prove power-loss durability or external exactly-once effects.

The `Core validation` workflow runs locked installation, static checks, every project
and distribution builds on Python 3.12 and 3.13. Behavior changes require an explicit
specification decision and aligned UML/scenarios; refactoring does not justify
weakening requirements. New concepts need definitions, ownership, lifecycle and evidence.

Self-contained UML sources render locally through `tools/plantuml.py`, without
remote includes or public rendering servers. Component/class/state views use
Graphviz; activity/sequence views use PlantUML layout. Check syntax and render:

```bash
tools/plantuml.py cli --check-syntax 'docs/specs/**/*.puml'
tools/plantuml.py render --format svg -o rendered 'docs/specs/**/*.puml'
```

Rendered files are previews, not specification sources. Layout links do not declare
dependencies; reduce crossings without removing transitions or associations.
