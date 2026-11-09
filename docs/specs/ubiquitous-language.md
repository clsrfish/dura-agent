# dura-agent architecture, ubiquitous language and Harness specification

This is the normative vocabulary and behavioral baseline for dura-agent.
**MUST** and **MUST NOT** express required behavior. Requirement IDs are stable;
changing an implementation does not change a requirement.

The product has three boundaries: an infrastructure-independent **Harness**, a
Harness-backed **Service** exposing a **RESTful + WebSocket** client protocol, and
**Clients** implementing that protocol. The Harness is a complete agent execution
implementation, not just domain records or an HTTP client. It defines the agent's
capability boundary; neither a Service nor a Client supplies a second agent engine.

The domain and execution requirements below govern the Harness. Architecture
requirements govern ownership and dependencies across the three boundaries.
Network transport is outside the Harness, not outside the product. Performance,
distributed scheduling, compression algorithms and billing remain outside this
baseline. The Service protocol section defines the v1 REST resources, shared-host
authentication and live committed-Event subscriptions. It is a local,
single-authority service baseline, not a multi-tenant deployment or a web/desktop UI.

## Reading the specification

The three complementary representations are:

| Representation | Purpose |
| --- | --- |
| This document | Definitions, ownership, invariants and required behavior |
| [Logical architecture](architecture/layers.component.puml) | Product ownership and abstract dependency directions, without selected implementations |
| [Current package composition](architecture/packages.component.puml) | Distribution dependencies, concrete adapters and the Web shell |
| [Domain entities](harness/domain/model.class.puml) | Session ownership, independent ModelCall/ToolCall and derivation relationships |
| [Domain records](harness/domain/records.class.puml) | Actual request, start, result and boundary-value types; record inheritance is separate from entities |
| [Call state machine](harness/domain/call.state.puml) | Call status, derived blocking and mandatory final results |
| [Session progression](harness/domain/session-progress.activity.puml) | Domain work selection, derivation, result recipients and conversation continuation |
| [Derivation collaboration](harness/domain/derivation.sequence.puml) | A domain interaction: propose work, accept facts, settle local descendants and read results |
| [Session execution](harness/execution/session-execution.activity.puml) | Drive one bounded turn using domain decisions and durable attempt accounting |
| [Execution contracts](harness/execution/contracts.class.puml) | Execution responsibilities, durable turn/report/effect values and infrastructure port operations |
| [Call execution](harness/execution/call-execution.activity.puml) | Apply Policy, execute, stage reports and commit final results |
| [Result commitment](harness/execution/result-commit.sequence.puml) | Staging before after-interception, atomic facts plus acknowledgement, then observation |
| [Execution recovery](harness/execution/execution-recovery.activity.puml) | Choose a re-entry point from durable evidence after interruption |
| [Session access](harness/runtime/session-access.sequence.puml) | Creation and read-only coherent inspection, not execution |
| [Session activation](harness/runtime/session-activation.sequence.puml) | Durable ingress, wake-up, idle retention and restart discovery |
| [Extension contracts](harness/extensions/contracts.class.puml) | Core extension interfaces and permitted contributions |
| [Extension composition](harness/extensions/composition.activity.puml) | Resolve, validate and assemble capabilities without executing Calls |
| [Builtin tool approval](extensions/builtin/tool-approval.sequence.puml) | Concrete inquiry-based approval using the generic mechanisms |
| [Service interaction](services/protocol/session-interaction.sequence.puml) | Authentication, resource routing, live Events and transport failures |
| [`tests/specs/`](../../tests/specs/) | Pure Harness contracts, cross-package integration, independent distribution acceptance and traceability; these are distinct kinds of evidence |

Diagram paths express ownership; filenames express a topic and diagram type:
`<owner>/<topic>.<class|state|activity|sequence|component>.puml`.
Concrete capabilities belong under `extensions/<package>`, outside `harness`.
`services/protocol` describes the client boundary. Logical architecture and current
package composition are separate views under `architecture`.

### Complementary UML views

Directory ownership and diagram type answer different questions. Choose a type
for the information being explained; do not make every directory contain every
type or retell the complete execution in each view.

| View | Primary information | Does not establish |
| --- | --- | --- |
| Class | Concepts/contracts, attributes, responsibilities, ownership, multiplicity and static invariants | Invocation order, branching algorithms or transaction timing |
| Activity | Decisions, guards, loops, work selection and return paths; partitions may identify responsibility | A chronological exchange between concrete participants |
| Sequence | A bounded interaction: who calls whom, what is returned, and which actions must precede others; include transaction and failure boundaries where relevant | The complete decision space or the ownership/type model |
| State | Legal transitions of one subject, their triggering facts and guards | A Session-wide orchestration algorithm |
| Component | Ownership and dependency direction between software boundaries | Domain inheritance or an execution timeline |

Use the views together:

| Topic | Structural or decision view | Interaction view |
| --- | --- | --- |
| Session and derivation | The entity class view establishes Session ownership; the records class view expands typed facts; the Call state view defines transitions; Session progression selects admissible work | The derivation sequence shows proposal versus acceptance, local Model/Tool work, result delivery and reuse of the original request |
| Execution and recovery | Execution contracts define responsibilities and durable evidence; Call execution covers advancement branches; recovery is an evidence-based decision tree | Result commitment shows storage, after interceptors, domain validation and observers in temporal order, including lost write acknowledgement |
| Extensions | The contracts class view defines contribution types and authority limits; composition activity defines resolution and assembly decisions | Execution interactions show where the assembled contracts participate; no duplicate assembly sequence is required |

A sequence can contain an `alt` or `loop` fragment when an interaction needs it,
but a list of recovery conditions and self-calls is an activity, not a useful
sequence. A class view may state a protocol constraint, but detailed temporal
rules belong in a state, activity or sequence view. The same requirement may link
to complementary views; each region still needs behavioral evidence. The filename
type MUST match the diagram notation.

Sequence participants may denote logical identities across immutable aggregate
snapshots; a lifeline does not imply independently mutable state or a separate
repository. Domain interactions show accepted facts, not hidden model/tool I/O.

### Shared model members across views

Class, activity and sequence views MUST share definitions, not merely requirement
IDs. Class views use actual code type names and declare their attributes and operations with significant
inputs and outputs. Activity actions reference those operations; guards reference
those attributes. Sequence messages reuse the same operations on the corresponding
participant. Explanatory prose may clarify a reference, but MUST NOT replace it with
a second name for the same responsibility.

Visible monospace references use PlantUML's `""Class.member""` notation, including
`""Class.operation(arguments)""` for calls. Every activity contract region MUST
reference a declared member; references in all behavioral views must resolve to
the corresponding class declarations and distinguish attribute access from operation invocation.
An instance reference such as `call.status` declares its types visibly in the legend,
for example `call: ModelCall | ToolCall`; its member MUST exist on every listed type.
For example, Session progression expands `Session.next_request()`, returns
`call.request`, and tests `call.status` and `call.waiting`. The derivation sequence
uses `ToolCall.derive(...)`, `ModelCall.derive(...)`, `Session.accept(...)`
and `ToolCall.received(...)` on its concrete participants.

Diagrams show selected actual members, including private execution methods where
needed. They MUST NOT invent a class or method to name a responsibility, or place
a concrete result's fields on its base record. Signatures may omit incidental
plumbing, not semantic constraints. `Runtime` delegates each leased turn to internal
`SessionExecution`, whose `_advance`, `_tool`, `_finalize` and `_commit` implement
individual work progression. Recovery is re-entry into these methods, not a
separate `recover` method. Assembly uses `Composition.__init__`.
Callable type aliases such as `Wrapper` and unions such as `Report` are labeled
as type aliases, not entities. Domain terms remain readable prose; `@models`
annotations bind actual diagram type names to vocabulary for traceability.

### Harness diagram responsibilities

Harness is the complete execution system; Runtime is its environment and Session
coordination role. The following directories separate responsibilities, not Python
modules, deployment units or a required inventory of classes.

| Directory | Owns | Delegates or excludes |
| --- | --- | --- |
| `harness/domain/` | Session ownership and accepted facts; Call state transitions; derivation, blocking, result recipients and next-work decisions | No executor invocation, asynchronous scheduling, turn accounting, persistence transactions or residency management |
| `harness/execution/` | The per-Session execution turn; applying Policy and composed invocation chains; model/tool execution, report validation, atomic result commitment and evidence-based recovery | Asks the domain what work is legal; uses the environment and authority supplied by Runtime; does not manage multiple Sessions or their residency |
| `harness/runtime/` | The running environment, injected ports and bound capabilities; Session creation/inspection, input admission, activation, execution authority, retention and reclamation | Delegates each Session's turn to execution; does not redefine domain work selection, Policy decisions or Call recovery algorithms |
| `harness/extensions/` | Public extension contracts, resolution, validation, composition and execution-affecting bindings | Describes permitted contributions and assembly, not execution of a Session or a concrete capability's behavior |

Read the domain Session progression diagram to understand how accepted facts lead
to the next request, including processing-local work rather than only the
conversation Model/Tool cycle. Selecting or proposing a request does not accept or
execute it; each accepted transition causes a fresh domain evaluation.

Read Session execution for how one turn applies those decisions, Call execution
for one advancement, and execution recovery for evidence-based re-entry. Runtime
activation instead answers which Session can run, with what authority, and when its
process-local instance can be reclaimed. Durable turn accounting belongs to the
execution flow; Runtime observes that boundary to avoid scheduling exhausted work.
Extension composition builds the capabilities that execution uses.

These are specification views. The public `duraagent.harness.runtime` API stays
the host entry point. Its `Runtime` supplies ports, composed capabilities, execution
authority and a Session restoration function to the internal `SessionExecution`.
Restoration retains the same missing-Session and binding checks on every reload;
execution does not duplicate those access rules or depend on the Runtime object.
The execution component handles turn accounting, Call advancement, interception,
invocation, commitment and recovery without owning activation workers or leases.
It is constructed for each run; Runtime retains the logical Session activation
identity independently. Diagram ownership does not prescribe a Python package move
or introduce another engine alongside Harness.

Core diagrams MUST use generic Calls, processing points, reports and recipients,
not inquiry names, approval payloads or selected storage/provider implementations.
Model/Tool distinctions remain core domain concepts. Concrete diagrams may explain
how an implementation uses these mechanisms, but do not redefine them.

Diagrams describe concepts, not a required Python class hierarchy. States in the
state machine diagrams are derived views, not additional persisted status fields.
Tests assert observable behavior through the public contracts listed below,
not private attributes, filenames, cache strategies or a particular database
schema. Constructing an Event proposes a record; only acceptance changes Session
history, and execution commitment makes that change durable. Reports and definitive
result events have different contracts.

Behavioral acceptance establishes implementation conformance. Diagram layout or
file organization is not evidence that a runtime contract works; failing scenarios
MUST NOT be skipped, marked expected-failing or replaced by test-local implementations.

## Architecture vocabulary

These are software-boundary terms, not new domain entities. The package names
`duraagent.harness`, `duraagent.services` and `duraagent.clients` identify target ownership;
workspace members have independent distribution metadata and version constraints.

Concrete adapters are grouped by capability under `duraagent.services.infrastructure`:
`storage.sqlite` implements Harness storage ports, and `llm.providers.copilot` implements the
Harness model provider port. Port contracts remain in the Harness, not in concrete
adapter packages. The common Python namespace is `duraagent`; distribution and
workspace directory names use hyphens, such as `duraagent-harness`.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Harness | `duraagent.harness`: the agent implementation, including its domain, execution, Policy, extension composition and recovery, operating through abstract infrastructure contracts. | ARC-001 |
| Runtime | The Harness running environment and Session coordinator: supplies bound capabilities and infrastructure ports, manages execution authority and residency, and delegates Session execution; not a second agent engine, network server or client connection. | ARC-001 |
| Infrastructure port | A Harness-owned abstract contract for model invocation, storage, execution evidence or another external capability. | ARC-001 |
| Session repository | Domain-owned persistence contract for atomic Session creation and detached, ordered committed history. Execution-specific transactions extend it through runtime ports; it is not a repository for individual Calls. | ARC-001 |
| Infrastructure adapter | An implementation of a Harness port, composed outside the Harness by the Service or another embedding application. | ARC-001, ARC-002 |
| Service | `duraagent.services`: hosts Harness instances, composes adapters, and owns the client-facing RESTful and WebSocket boundary. It delegates agent semantics to the Harness. | ARC-002 |
| Client protocol | Service-owned resource operations, wire data and errors, and WebSocket interaction rules. It is not the Harness's Python API or an in-process Runtime Protocol. | ARC-002, ARC-003 |
| Client | CLI, web, desktop or another presentation/integration implementation using the Service's client protocol, not Harness objects or infrastructure ports. | ARC-003 |
| Client connection | A Client's transport relationship with a Service; it is not a domain Session, Call or execution lease. | ARC-003 |
| Concrete extension | An independently distributed implementation of Harness extension contracts, selected by its host rather than installed by Harness. | ARC-004 |
| Builtin extension | Separately installed inquiry tools and approval rules using public Harness contracts, without a reverse dependency from Harness. | ARC-005 |

### ARC-001 — Complete Harness, abstract infrastructure

The Harness MUST own agent execution semantics as well as the domain model: model and
tool execution, Policy sequencing, extension composition, durable continuation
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
Runtime storage extends that contract with execution-specific operations, without
moving inboxes, leases or tool execution ledgers into the domain.

### ARC-002 — Service ownership and delegation

The Service MUST depend inward on the Harness, compose infrastructure adapters and own
the RESTful + WebSocket client protocol. Hosting, transport routing and projection
of Harness results belong here; domain transitions, execution authority and recovery
MUST NOT be reimplemented in transport handlers. The Service MUST NOT import a
concrete Client. Shared protocol data MUST be usable without importing the
Service's runtime, Harness objects or concrete infrastructure.

Service use cases belong to `duraagent.services.application`; transport-independent
result and error contracts live in `duraagent.services.protocol.contracts`.
REST/WebSocket adapters belong to `duraagent.services.interfaces`. The Service-owned
public protocol is independently distributed as `duraagent-services-protocol`,
without Harness, server or concrete-adapter dependencies.
Interfaces MUST delegate to application use cases. Application use cases MUST
depend inward on the Harness, not on interfaces, concrete adapters or clients.
The public protocol may expose application contract types, but importing it MUST
NOT load application execution, the Harness or server implementation.

The architecture checks establish package ownership and dependency direction,
not REST or WebSocket behavior. Transport acceptance is separately tracked below.
An in-process facade is not evidence that these transports have been implemented.

### ARC-003 — Clients use the Service contract

Clients MUST depend on the Service's client protocol, not on Harness Runtime/Session
objects, Harness ports, service internals or concrete infrastructure. CLI is one
Client, not the Service composition root. A Client may connect to several Services;
several Clients may use one Service and its hosted Harness instances. Transport
connection identity MUST NOT become the identity or lifecycle of a domain Session.

An application directly embedding the Harness is a **Harness caller**, not a Client in
this architecture. Sharing a Python process does not remove these boundaries.
The earlier many-to-many Client/Runtime relationship is mediated by the Service;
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
| Session | The aggregate owning one continuing interaction, its agreed instructions, Events and Calls. It reconstructs accepted facts and supplies owned Call views. Later input or Profile changes do not replace its initial choices. | SES-001, PRO-002, CAL-001 |
| Event | An immutable, identified record of input or a proposed/accepted domain fact. Durable input admission is distinct from acceptance into Session history. | EVT-001, SES-002 |
| Input event | An Event carrying user input, an execution report or an external-system notification into the durable inbox; receipt does not itself complete a Call. | EVT-003, RUN-001 |
| Call | Collective term for Model Call or Tool Call: requested work owned by a Session with fixed intent and at most one Final result. It does not imply a common entity class or interface. | CAL-001, CAL-002 |
| Call request | An Event establishing a Call and fixing what it must do. It does not establish that the work has been performed. | CAL-001, CAL-002 |
| Model Call | A Call asking a model to respond. Its response may include Tool proposals. | CAL-004, MOD-001 |
| Tool proposal | A model's suggestion to use a tool with particular input, identified within that Model Call's response. Accepting it establishes a distinct Tool Call and preserves its origin. | CAL-002 |
| Tool Call | A Call asking a tool to perform an action. A Tool proposal alone does not authorize or deliver that action. | CAL-002, CAL-003 |
| Call start | The Event beginning execution of an established Model or Tool Call under a stable execution identity. A Tool start also fixes the result schema and deadline. It does not duplicate requested work or prove completion. | CAL-003, CAL-005 |
| Tool response | An executor's reported outcome for a Tool Call's execution identity, requiring validation and acceptance before it establishes a Final result. It is an input value, not another Call state. | CAL-003, CAL-004 |
| Call status | The accepted progress position: before execution, executing, or completed. Completed requires a Final result; blocking is derived separately. | CAL-005 |
| Derivation | A new Call's immutable source: source Call, source status, bound processing point and local key. It expresses provenance and result routing, not nested ownership. | DEP-001, DEP-002 |
| Waiting for derived calls | A before/executing Call cannot cross its current processing position while work derived there is unfinished. Completion removes this blocker, not Policy or result interpretation. | DEP-003 |
| Policy | A rule deciding whether a Call may proceed, must wait or must fail. After execution it may contribute Events, but cannot change the result or request more work. | POL-001, POL-002 |
| Final result | The accepted success with returned value or failure with reason. It completes exactly one Call and cannot be replaced. Failure also satisfies waiting for that Call to finish. | CAL-001, CAL-004, DEP-003 |

Use these terms in the domain diagram and behavior scenarios. Do not introduce a
second concept merely because an implementation uses a different name. The
execution/recovery diagram describes Harness execution mechanisms; its participants
are not additions to the domain vocabulary.

The shared lifecycle is **Call request -> Call start -> Final result**, for both
Model and Tool Calls. A rejected request may complete without starting.
Tool proposals belong to model output; Tool responses belong to executor input.
Neither is an additional lifecycle stage or an entity owned by Call.
The request is the authority for tool name and arguments; Session binding fixes
the tool version. Start records only execution identity and, for Tools, the result
schema and deadline. It does not carry a second copy of the requested work.

Derivation records where work came from; it does not
make the source its aggregate owner. An inquiry obtains a result; an approval
Policy interprets it. These are builtin semantics, not special core transitions.
Durable recovery handles interrupted execution without a separate domain
uncertainty state or a domain confirmation command.

In particular, a Session is not an HTTP/WebSocket connection; a Call is not an
HTTP request; and a Final result is not a successful transport response.
`SessionView` is a Service projection, not an additional Session aggregate or
persisted domain status. A Service request rejection is distinct from a failed
Model/Tool Call. Harness post-commit observation is best-effort (EXT-006), not an
implicit WebSocket delivery or replay guarantee.

## Ownership and model boundaries

- Session is the sole aggregate root. It owns event ordering, Call identities,
  cross-Call derivation validity and the atomic acceptance boundary.
- Call is an entity within that aggregate. It owns its request, status and the
  validity of events describing that Call, but has no independent repository.
- Profile declares defaults; creation commits effective configuration. Restoring a
  Session does not consult a changed Profile to rewrite those choices.
- Harness execution owns per-Session turns, Policy sequencing, invocation,
  commitment and evidence-based recovery. It follows Session domain decisions.
- Runtime supplies the running environment and owns event admission, Session
  activation, execution authority and idle retention. Storage implements atomic
  persistence and fencing; it does not invent business identity or choose Policy.
- Providers and consumers return report payloads. Harness execution processes their
  arrival as Input events, validates them and proposes domain result Events. Inbox
  acknowledgement and the corresponding accepted facts commit atomically.
- Extensions own their payload semantics. Core owns shared identity, derivation,
  status and finality rules even when an extension proposes the events.

The current domain source defines ModelCall and ToolCall independently.
Each owns its lifecycle and concrete rules; neither inherits a shared Call
class, mixin or protocol. Similar observations are not a separate entity abstraction.
The module map describes the implementation, not a required class inventory or
direct Python inheritance layout:

| Module under `duraagent.harness.domain` | Classification and responsibility |
| --- | --- |
| `aggregate_roots` | `Session`: creates owned Call views, reconstructs the aggregate, and validates cross-Call relationships and transitions |
| `entities` | Independent `ModelCall` and `ToolCall`: each owns its typed request/result views and lifecycle validation. Relationship queries and derivation proposals delegate to their owning Session |
| `value_objects` | Profile, choices, binding values, Tool result constraints, boundary proposals/responses and derivation coordinates |
| `events` | Immutable input and domain progress Events; validated domain transitions enter Session history |
| `repositories` | `SessionRepository` contract and `HistoryEntry` read envelope; no concrete persistence or execution coordination |
| `model_input` | Prepared `ModelInput` value and the pure domain service selecting its bounded input |

Value objects have no independent mutable lifecycle; they may carry references or
proposal identities. Event identities support ordering, causality and deduplication,
not independent entity mutation. Inquiry questions and answers are extension
payloads, not additional core records. Repository envelopes are
read metadata, not domain Events. DDD classifications describe these roles, not
additional business concepts in the ubiquitous language.

The class diagram uses the actual types: Session owns accepted Events, ModelCall
and ToolCall. Each entity fixes its own request and finality. CallRequestEvent,
CallStartedEvent and FinalResultEvent describe record structures; their inheritance
does not imply entity inheritance. Only ModelResultEvent contains tool_calls.
ToolProposal and ToolResponse are boundary values. CallOrigin describes derivation;
Policy is a rule, shown as a note rather than an invented domain class.

Model Calls and Tool Calls can both derive either kind of work. A processing
point can derive several Calls, distinguished by stable local keys. Source
status and point are captured when the request is accepted and never reinterpreted
from the source's later status. Before/executing derivations block that source;
completed-result derivations do not reopen it. Their results belong to the
source result's recipient (the Session conversation for conversation work).
Calling these relationships parent/child would incorrectly imply nested ownership
or blocking for every derivation.

Call status and blocking are separate observations of accepted facts, not two
writable status fields. No separate Call wait/resume Event is needed: accepting a derived
request establishes blocking; accepting its Final result may remove it.
This is distinct from an explicit Session resume Input event after a turn limit.
A Session remains open for later interactions. Interruption is handled by the
durable execution layer and does not add a Call status.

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
Transport-specific commands normalize into the same event ingress.

The durable inbox and accepted domain history serve different purposes. An
admitted Input event is not permission to append arbitrary Call transitions or
declare a Call completed. Processing validates its identity, authority, schema and
current state. Accepted facts and acknowledgement of the consumed input MUST
commit atomically; rejected input MUST receive an explicit durable disposition,
not be silently dropped or retried forever. An ingress rejection before admission
leaves the inbox and history unchanged.

### SES-001 — Creation and fixed configuration

A Session MUST begin with exactly one creation event. Its identity, configuration,
binding and metadata MUST be recoverable from that event. Later input MUST NOT
replace its creation configuration.

### SES-002 — Atomic transitions

Applying a batch MUST either produce a fully valid next Session or reject the
batch. The original Session MUST remain unchanged in both cases. Replay MUST
reject the same invalid event sequence as incremental application.
Session MUST enforce cross-Call consistency, not only the validity of individual
Call transitions. A source failure and the required causal failures of queued
work form one atomic transition; an incomplete prefix of that batch is not an
accepted aggregate snapshot.

### SES-003 — Isolated observations

Mutating an input object or a returned history, configuration, metadata, Call or
tool-input view MUST NOT change committed events or another prepared Session.

### SES-004 — Replay equivalence

For every valid history prefix, replay and incremental application MUST yield
equivalent configuration, Calls, pending work, derivations and outcomes.
Replay MUST NOT invoke Providers, tools, interceptors or event observers.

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
Compatibility concerns the tools, Policies and execution extensions required
by that Session, not equality with today's template. Binding MUST NOT duplicate
the template as a second authority over those choices.

## Call requirements

### CAL-001 — Identity, family and finality

A Call MUST refer to a committed request. Its progress events MUST match its
Session, operation and model/tool family. A Session MUST NOT start another root
while one is unfinished. A Call with a Final result MUST NOT accept another
status transition or be reopened. A completed result may cause new Calls without
reopening its source.
Session owns aggregate reconstruction and supplies Call views from its accepted
facts. Creating or querying a Call MUST NOT construct or replay a Session.
A Call may read its own accepted facts and query its owning Session, but MUST NOT
maintain a second aggregate or independently decide cross-Call consistency.
Session supplies a Model Call for an accepted model request and a Tool Call for
an accepted tool request. Each concrete entity exposes its own request and result
types and independently validates its identity, start and finality rules.
ModelCall MUST NOT interpret tool proposal provenance, result schemas or deadlines.
ToolCall MUST NOT interpret model response content or tool suggestions.
They have no common entity base, protocol or mixin. Session and execution APIs
that handle either kind use the explicit `ModelCall | ToolCall` union.

### CAL-002 — Stable requested input

A root tool request MUST preserve the originating Model Call, proposal identity,
tool name and arguments. Proposal identity is unique within one Model Call
response, not across the Session. Distinct responses MAY reuse a proposal
identity. Each accepted proposal MUST establish its own Session-unique Call
identity and MUST NOT establish a second Call when accepted again. Call identity
does not have to equal or differ from the proposal's text; their scopes differ.
A Call start or derivation MUST preserve the requested input.
Attaching a derivation MUST NOT rewrite the proposed work.

### CAL-003 — Shared execution start and Tool responses

Model and Tool Calls MUST use the same Call start contract. A Call MUST NOT start
twice, and distinct Calls in one Session MUST NOT share an execution identity.
A Tool start MUST fix a result schema and optional deadline; a Model start MUST NOT
carry Tool-only result constraints. The start references the accepted request
without duplicating its tool name or arguments.
A Tool Call MUST NOT finish successfully before Call start. Failure before
execution start is valid. A Tool response MUST match the Session, Call and
execution identity, expected result schema and authoritative receipt-time constraints.
Report correlation MUST use the execution identity rather than looking up an Event identity.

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
complete it directly from `before`. An authoritative Model Final result may also
establish completion without a separately recorded start; Harness execution MUST record
start before invoking a model, rather than infer an in-flight execution from a
missing result. Every completed Call MUST have an accepted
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
bound execution handlers/wrappers. The `result` point on a completed Model Call
uses the original Tool proposal identity as its local key. One point may derive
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
local results. Execution resumption MUST keep the original execution start/execution
start and MUST NOT re-run before Policy. Results MUST NOT leak to unrelated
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
must finish under its existing execution identity before the source may fail.
No synthetic failure may stand in for an already delivered effect.

An accepted local Model result's unmaterialized Tool proposals also prevent source
failure. Materialize those proposals before deciding which registered Calls can
be abandoned; source failure MUST NOT silently discard accepted proposed work.

Once all remaining blocking work is queued and undispatched, source failure MAY
abandon it with explicit failed results. Each abandoned Call's failure MUST name
its receiving source's failed result as its cause. The source failure and all
required causal closures MUST be accepted atomically; omission of any unfinished
addressed work rejects the whole batch.

These relationships follow immutable result recipients, recursively, not a
parent/child ownership tree. A result-derived Tool may therefore be abandoned
because its receiving source fails, even though its producing Model already
completed. It MUST NOT be abandoned merely because that producing Model is
completed. Completed results remain unchanged and no delivered effect is rolled
back. All Calls remain owned by Session.

## Model input and policy requirements

### MOD-001 — Bounded conversation input

Conversation model input MUST contain only the selected conversation events through
the model request's committed boundary. Before/executing derived model input MUST use an explicit
prompt rather than inheriting the root conversation implicitly. Both MUST carry
Session settings and the effective tool catalog. Extension events and
processing-local output MUST NOT leak into conversation input.
Tool-result pairing uses the originating Model Call and proposal identity,
not an assumption that a model-generated identifier is a Session-wide Call ID.

### MOD-002 — Complete, stable input

Model input MUST reject mixed Sessions, duplicate identities, unmatched or missing
tool results and nonfinal reports. A suspended model Call's input MUST remain
stable across replies and later input. Policy checks MUST NOT silently alter the
prepared input sent to execution.
A new root Model Call MUST NOT be accepted while the preceding root model's
Tool proposals remain unrequested or unfinished.

### POL-001 — Policy decisions

Before execution, Policy may permit progress, derive required Calls or reject
work. Rejection MUST establish failure without executing the Call. Permission
alone is not an Event. A derived request carries its source position, so it
requires no associated wait write. Descriptive contributions and rejection results
still obey atomic acceptance. Policy MUST be reconsidered after derived work completes.
Before Policy governs work not yet started. An existing Call
start or a staged response MUST NOT re-enter before Policy. A started
tool's execution derivations resume its consumer, not a new authorization or execution start.

### POL-002 — Post-execution events

After execution, Policy may only contribute Events. It MUST NOT reject, wait,
alter the result or request execution-local Calls retroactively. Its Events MUST be accepted
together with the Final result and acknowledgement of the received output.
Only definitive reports enter after Policy. After Policy may contribute descriptive
Events, not progress Events that change another Call. Failure of after Policy
MUST preserve the report and expose the failure; durable recovery MUST NOT repeat
the known effect or publish a resultless completion. Consuming an already accepted
result to derive work is distinct from after interception.

## Execution mechanism

These are Harness execution responsibilities, values and ports, not new domain
entities. Their members are defined in the execution contracts class view and
reused by execution activities and interactions. They use the `mechanism` evidence
marker alongside the separate extension interface vocabulary.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| SessionExecution | Drives one bounded Session turn, advances selected ModelCall or ToolCall work, stages reports, commits accepted facts and recovers from durable evidence; does not own domain state or coordinate multiple Sessions. | RUN-002, RUN-003, RUN-006 |
| RuntimeStore | Harness execution port extending Session history with durable input, turn accounting, report staging and fenced atomic commitment. | RUN-002, RUN-006 |
| TurnState | Durable turn identity, charged attempt count, in-flight Call identity and exhaustion; not a domain Session status. | RUN-006 |
| StagedResult | Durable definitive Report paired with the input acknowledgement handle consumed by final commitment. | RUN-002 |
| Report | Model output or a Tool response supplied to result processing; distinct from an accepted Final result. | RUN-002 |
| ToolExecutions | Port for claiming local Tool execution and retaining its definitive outcome across interruption. | RUN-003 |
| ToolExecution | Durable claim or completed effect evidence, including the original receipt time; not the Call's domain status. | RUN-003 |

## Durable execution requirements

These are Harness execution and runtime-coordination contracts preserving the
domain, not responsibilities of the Session aggregate or additional domain states.
The stable `RUN-*` identifiers cover both roles; they are not directory names.

### RUN-001 — Durable event admission

Admitted Input events MUST survive a new Runtime instance. Retrying the same
event identity MUST be idempotent and preserve the first accepted payload.
Admission MUST retain event identity even after consumption. Execution identity
and event identity are distinct: several events may relate to one execution.
Admitted input and reports MUST NOT be confused with committed Call completion.

External inquiry answers use ordinary tool-report Input events (RUN-007), not a
separate core answer inbox or question command. Admission MUST atomically leave
recoverable activation intent; a volatile notification alone is insufficient.

### RUN-002 — Atomic final commitment

Execution output MUST be staged before post-execution interception. Final
commitment MUST atomically include contributed Events, the Final result and inbox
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
An interrupted execution without a recorded report is retried using the same
execution identity and immutable input under RUN-010, not a new logical execution.

### RUN-004 — Interruption is an execution concern

Interruption MUST leave the same unfinished Call recoverable through durable
execution evidence, not introduce OutcomeUnresolvedEvent, OutcomeConfirmation or
a separate domain status. Recovery MUST reuse recorded output and retain fixed
input, derivations and execution start identity. No completed Call may lack a result.
External systems/tools are required to honor the idempotency contract in RUN-010.
Harness trusts that contract: a lost response permits retry with the same execution
identifier, without an additional manual confirmation or uncertainty gate.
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

### RUN-010 — Stable execution identity and trusted idempotency

Before calling a model or tool executor, Harness execution MUST persist a unique execution
identifier with its accepted Call start. It MUST remain unchanged across
retries, lease changes, activation eviction and process restart. Different logical
executions MUST have different identifiers, including across Sessions using the
same external target. The request input and selected executor binding MUST remain
unchanged for that identifier.

The executor MUST receive this identifier on every invocation. It contracts to
deduplicate repeated requests and return the same logical execution's result,
including when the first reply was lost after the effect occurred. The adapter
must propagate the identifier to the external system; idempotency is not inferred
from an in-memory handler cache. Event redelivery and effect retry are separate
concerns and MUST NOT allocate a new execution identifier.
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
Session, delete history/inbox/evidence, cancel waiting Calls, clear the exhausted
turn boundary or alter execution identity. A later new Input event activates a
restored instance. Host shutdown releases
execution resources while preserving durable work; startup performs RUN-011.
Idle/active/absent are runtime observations, never new Session or Call statuses.

## Extension mechanism

This is a Harness composition mechanism, not another domain aggregate or a
new kind of Agent. A domain Policy expresses a rule; an Interceptor adapts that
rule to an execution point. A Wrapper surrounds an invocation, not the lifetime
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
| Extension | An assembly-time bundle of tools, interception and invocation contributions; has no Session state or execution lifecycle of its own. | EXT-002, EXT-003 |
| CallContributions | Ordered interceptors and wrappers for one model or tool execution point. | EXT-002, EXT-004, EXT-005 |
| BoundTool | Tool definition paired with validated input and an optional local handler; absence of a local handler means external result delivery, not success. | EXT-002 |
| Interceptor | Before/after adapter for Policy. Returns decisions or proposed Events; cannot commit them itself. | EXT-004 |
| Wrapper | Invocation adapter receiving a detached context and continuation; it is not a durable wait or a recovery mechanism. | EXT-005 |
| CallContext | Detached execution input for the selected Call; does not expose Session mutation or execution authority. | EXT-005 |
| RunContext | Identity of one execution attempt, not a Session or a lease capability. | EXT-005 |
| HistoryEntry | Detached observation of an already committed Event, with recording position and time. | EXT-006 |
| EventObserver | A post-commit role of Wrapper, not an interceptor that can reject an Event. | EXT-006 |
| Composition | Validates and combines contributions, preserving order and producing executable contracts and Session binding. | EXT-002, EXT-003 |
| SessionBinding | Fixed execution requirements used to reject incompatible restoration, separate from optional observation. | EXT-003 |

### EXT-001 — Explicit, validated resolution

Declarations MUST resolve only registered identity/version pairs. Duplicate
registrations and duplicate declarations MUST be rejected. Unknown selections,
unknown configuration fields and invalid configuration types MUST fail before
execution. Factories MUST return the selected identity/version and an Extension;
validated defaults MUST be captured in the effective configuration.

### EXT-002 — Unambiguous contributions

An Extension MUST contribute at least one supported capability. Supported points
are tools, model before/after interception, tool before/after interception,
model invocation wrapping, local tool consumption wrapping, run wrapping and
post-commit observation. Composition MUST reject duplicate extension identities,
tool names and interceptor identities within a hook. The same interceptor identity
may serve different hooks. Phases MUST be nonempty, unique before/after values.
Call, run and event wrappers MUST be callable. External tools MAY omit a local
handler; they still require an execution start and a valid receipt.

### EXT-003 — Stable execution requirements

Tools and durable interceptors MUST bind to the Session. Execution-affecting
wrappers MUST be bound unless explicitly declared nonbinding by the application.
Binding MUST retain identity, version, effective configuration, contribution
points and execution-significant order. Incompatible restoration MUST fail
before execution. Observation-only changes MUST NOT rewrite or prevent restoring
the Session. Nonbinding is a trusted application declaration, not a permission to
change durable behavior or bypass domain validation.

### EXT-004 — Interception authority and order

Before and after interceptors MUST run in declared order within their hook and
only in their declared phases. Before execution they obey POL-001; afterward
they obey POL-002. Contributions retain their interceptor origin, distinct from
the containing bundle identity. Proposed Events and derived requests MUST still
pass Session ownership, derivation and commitment rules. Interceptors MUST NOT
commit results, silently rewrite fixed input or turn a received result into a
new request for work.

### EXT-005 — Invocation wrapping, not continuation storage

The first declared wrapper MUST be outermost: entry follows declaration order
and return unwinds it. Run, model and local tool wrappers surround their own
invocation boundaries. Tool consumption MUST follow committed execution start.
Wrappers MAY invoke their continuation or supply a result candidate; they MUST
NOT change fixed invocation input or return a candidate owned by another Call
or Session. Harness execution validates results and owns commitment. A wrapper is not
replayed durable state and MUST NOT be relied on for exactly-once execution.
Model and tool execution handlers/wrappers may request derived work as specified
by DEP-003. Harness execution records requests with their source processing coordinates and
supplies local results and the same execution identity on re-entry. Blocking is
derived from those requests, not a stored wrapper stack or separate wait record.

### EXT-006 — Post-commit observation

Observers MUST receive detached, already committed Events. Observer failure MUST
be reported without rolling back or replacing those Events. Observation is
best-effort, not a delivery guarantee. Restoring/replaying a Session MUST NOT
republish historical observations. Observation cannot authorize, reject or
finalize work retroactively. Reliable Session activation belongs to RUN-011,
not to these disposable observation callbacks.

## Builtin extension vocabulary

These are concrete capability terms, not Harness extension interfaces or new core
domain types. `duraagent-harness-extensions-builtin` implements them through the
public derivation, Call start and interception contracts.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Inquiry tool | Builtin ordinary Tool Call collecting a typed human answer through a host executor and an ordinary receipt. | EXT-007, DEP-005 |
| Tool approval | Builtin before interceptor deriving inquiry work and interpreting its result without performing the original tool action. | EXT-007 |

### EXT-007 — Inquiry-based tool approval

Builtin MUST expose an inquiry tool and a before approval interceptor independently
of core. The interceptor derives an inquiry Call only when configured rules require
it, and reuses its stable position on re-entry. A negative answer is successful
inquiry but rejects the original work before execution start. Inquiry failure or an
answer that is not a boolean MUST reject approval, never grant permission.
A positive answer permits reassessment of the remaining before chain, not
bypassing it. Inquiry results used by approval MUST stay local; a model-proposed
inquiry returns normally to the model's result recipient.

## Public behavior contracts

The following is the public acceptance API, derived from the model. Domain records are immutable
values; only Session and its owned Calls are entities. Record variants do not
add domain concepts or independent lifecycles. Supporting values describe
parts of a modeled object. Application contracts and test drivers are not
domain entities. Internal modules, inheritance and validation libraries remain
implementation choices.

Each public name below has a semantic role and a model anchor. Behavior tests
may import only these names from the implementation. Test-local data,
interceptor/provider doubles and forwarding fault injectors are not
production classes. These declarations do not generate the diagrams or tests.
The table binds behavior scenarios to public Harness and Service APIs; it is not the
Service wire schema. The real-store test factory is outside the Harness, under
`duraagent.services.testing`. Harness tests retain real persistence/recovery assertions
without making the Harness depend on that adapter or the network server.

| Public contract | Responsibility | Model anchor |
| --- | --- | --- |
| duraagent.harness.domain.Profile | Instructions, model and unique named tool choices | harness/domain/model.class:profile |
| duraagent.harness.domain.SessionChoices | Effective choices recorded at Session creation | harness/domain/model.class:profile |
| duraagent.harness.domain.ModelSettings | The model-choice value within Profile and Session choices | harness/domain/model.class:profile |
| duraagent.harness.domain.Event | Immutable proposed or accepted domain record, without independent entity mutation | harness/domain/records.class:events |
| duraagent.harness.domain.Session | Aggregate root owning accepted Events, Calls and atomic transitions | harness/domain/records.class:events |
| duraagent.harness.domain.ModelCall | Session-owned model entity with typed request/result and model-specific validation | harness/domain/model.class:calls |
| duraagent.harness.domain.ToolCall | Session-owned tool entity validating proposal origin, execution identity, result schema and deadline | harness/domain/model.class:calls |
| duraagent.harness.domain.CallOrigin | Immutable source Call/status/point/key coordinates carried by a derived request | harness/domain/model.class:derivation |
| duraagent.harness.domain.CallStartedEvent | Shared accepted execution start; Tool starts also fix result constraints | harness/domain/call.state:start |
| duraagent.harness.domain.SessionRepository | Domain-owned atomic creation and committed-history persistence contract | architecture/layers.component:repository |
| duraagent.harness.domain.SessionCreatedEvent | Creation Event with choices, binding and metadata | harness/domain/records.class:events |
| duraagent.harness.domain.UserInputEvent | User-provided conversation Event | harness/domain/records.class:events |
| duraagent.harness.domain.ResumeRequestedEvent | Input event requesting a new processing turn without adding a prompt | harness/runtime/session-activation.sequence:limit |
| duraagent.harness.domain.TurnLimitReachedEvent | Persisted user-facing notification of an exhausted turn, never a self-activation input | harness/runtime/session-activation.sequence:limit |
| duraagent.harness.domain.ModelReportedEvent | Input event carrying a model report, not a Final result | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ToolReportedEvent | Input event carrying a Tool response, not a Final result | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ExternalInputEvent | Source-named external notification admitted through the same inbox | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.domain.ModelCallRequestEvent | Model variant of Call request | harness/domain/records.class:request |
| duraagent.harness.domain.ToolCallRequestEvent | Tool variant of Call request, preserving proposal origin | harness/domain/records.class:request |
| duraagent.harness.domain.ToolProposal | Suggested input and response-scoped proposal identity | harness/domain/records.class:proposal |
| duraagent.harness.domain.ToolResponse | Tool-report payload requiring validation; arrival is a ToolReportedEvent | harness/domain/records.class:start |
| duraagent.harness.domain.ModelResultEvent | Definitive model variant of Final result | harness/domain/records.class:final |
| duraagent.harness.domain.ToolResultEvent | Definitive tool variant of Final result, preserving proposal origin | harness/domain/records.class:final |
| duraagent.harness.domain.ContributedEvent | Descriptive extension-owned Event, not a lifecycle command | harness/domain/model.class:policy |
| duraagent.harness.runtime.ModelInput | Fixed prepared input of a Model Call | harness/execution/call-execution.activity:delivery |
| duraagent.harness.runtime.ModelResponse | Unaccepted model report, including truncated output | harness/execution/call-execution.activity:report |
| duraagent.harness.runtime.ToolResultSpec | Tool result schema and optional deadline, without a second copy of requested input | harness/execution/call-execution.activity:delivery |
| duraagent.harness.runtime.Continue | Policy permission and proposed contributions | harness/execution/call-execution.activity:policy |
| duraagent.harness.runtime.Reject | Policy rejection and proposed descriptive Events | harness/execution/call-execution.activity:reject |
| duraagent.harness.runtime.Await | Proposed derived requests; requests themselves establish blocking | harness/execution/call-execution.activity:derive |
| duraagent.harness.runtime.RunLeaseLostError | Report lost execution authority | harness/runtime/session-activation.sequence:lease |
| duraagent.harness.runtime.prepare_model_input | Select and validate fixed conversation or processing-local input | harness/execution/call-execution.activity:delivery |
| duraagent.harness.runtime.create_runtime | Assemble Harness execution around injected infrastructure ports | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.Runtime | Harness environment and Session-coordination facade with host-supplied ports | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.SessionAlreadyExistsError | Strict creation did not create the requested Session | harness/runtime/session-access.sequence:creation |
| duraagent.harness.runtime.SessionBindingError | Reject execution with capabilities that differ from the accepted Session binding | harness/extensions/contracts.class:binding |
| duraagent.harness.runtime.InputRejectedError | Reject invalid or conflicting input without reclassifying storage or execution failures | harness/runtime/session-activation.sequence:admission |
| duraagent.harness.runtime.ExecutionNotFoundError | Reject a receipt referencing an absent execution start | harness/domain/records.class:start |
| duraagent.harness.runtime.create_runtime_for_profile | Apply Profile defaults only to new Sessions | harness/domain/model.class:profile |
| duraagent.harness.extensions.api.ExtensionSpec | Selected extension identity, version and configuration | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.ExtensionRegistry | Validate and resolve explicitly registered factories | harness/extensions/contracts.class:resolution |
| duraagent.harness.extensions.api.Extension | Bundle supported contributions | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.CallContributions | Ordered interception and wrapping contributions | harness/extensions/contracts.class:interception |
| duraagent.harness.extensions.api.BoundTool | Tool declaration with optional local execution | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.ToolDefinition | Name, description and input contract within BoundTool | harness/extensions/contracts.class:contributions |
| duraagent.harness.extensions.api.InterceptorBinding | Hook, identity, version, phases and configuration within binding | harness/extensions/contracts.class:binding |
| duraagent.harness.extensions.api.SessionBinding | Required execution capabilities, not current Profile defaults | harness/extensions/contracts.class:binding |
| duraagent.harness.extensions.builtin.builtin | Factory exposing inquiry and configured tool approval through public contracts | extensions/builtin/tool-approval.sequence:approval |
| duraagent.harness.codec.encode_event | Serialize a proposed or accepted record without a storage envelope | harness/domain/records.class:events |
| duraagent.harness.codec.decode_event | Validate and reconstruct the serialized record | harness/domain/records.class:events |
| duraagent.harness.testing.MockModelProvider | Scripted provider exercising the real execution path | harness/execution/call-execution.activity:report |
| duraagent.services.testing.create_store | Select the real persistence adapter outside the Harness for its contract suite | harness/execution/call-execution.activity:after |
| duraagent.services.interfaces.server.create_app | Mount initialized Harness instances behind authenticated transports | services/protocol/session-interaction.sequence:routing |
| duraagent.services.protocol.RequestError | Expected Service request rejection, distinct from an execution outcome or internal fault | services/protocol/session-interaction.sequence:rest |
| duraagent.clients.cli.transport.HttpConnection | Client implementation of REST operations and live Event subscriptions | services/protocol/session-interaction.sequence:rest |
| duraagent.clients.cli.transport.ServiceError | Explicit transport failure, never a successful agent result | services/protocol/session-interaction.sequence:failure |

### Record and transition surface

All domain event types derive from `Event` and end in `Event`, including
`SessionCreatedEvent`, `ModelCallRequestEvent`, `CallStartedEvent` and `ToolResultEvent`.
A Tool proposal, Tool response or derivation coordinate is a
value object, not an Event, and does not receive this suffix. This does not exempt
report arrival from event ingress: `ToolReportedEvent(report=ToolResponse(...))`
and `ModelReportedEvent(report=ModelResponse(...))` carry those payloads with
`session_id` and `event_id`. Report event payload types describe a wire-neutral
contract; their definitions MUST NOT introduce a domain-to-runtime import.
`ExternalInputEvent(source=..., name=..., value=...)` carries a nonblank source,
nonblank event name and finite-JSON payload. It records an external observation,
not an implicit user message, permission or tool completion.
`ResumeRequestedEvent` carries only ordinary input identity and causal metadata,
not a new user prompt. `TurnLimitReachedEvent(turn_id=..., limit=..., operations=...)`
records a nonblank execution turn identity, its positive configured limit and the
number of charged attempts at exhaustion. It is committed once per exhausted
turn and is visible in history and live Event streams. Neither record belongs
in model conversation input or changes Call status/finality by itself.
Turn accounting belongs to Session execution, not a new domain aggregate or status.
Records use `session_id` and `event_id`; Call records additionally use `call_id`.
`ToolResponse.execution_id` references `CallStartedEvent.execution_id`, not its
`event_id`. Event identity identifies a record; execution identity identifies the work.
Accepted Call starts record `execution_id`, available
as `ModelCall.execution_id`, `ToolCall.execution_id` and `CallContext.execution_id`. This identifier names the
logical external execution, not a processing turn or delivery attempt. Its format
is unspecified but MUST satisfy RUN-010. Report ownership validates the referenced
Session, Call and execution rather than accepting an unrelated execution's output.
Each entity's `execution_id` is `None` before an accepted start.
Call request identities remain fixed after acceptance. A root `ToolCallRequestEvent`
and its `ToolResultEvent` preserve `model_call_id` and `proposal_id`; the pair identifies
the originating suggestion. Records may allocate omitted fresh identities;
tests do not prescribe UUIDs, hashing or an ID storage format.

`Session.replay(history)` and `Session.accept(*events)` validate accepted facts.
`Session.call(call_id)` obtains an owned view of an accepted Call or rejects an
unknown identity; `Session.calls` provides the collection. Neither query replays
the aggregate. Concrete `ModelCall` or `ToolCall` construction takes its existing
Session and an accepted identity of the matching family, never a separate history.
There is no public `Call` type. `Session.call` and collections expose
`ModelCall | ToolCall`; each has typed `request` and `result` observations.
`next_request()` proposes work without accepting it. Each entity's `request`, `result`,
`status`, `waiting`, `derived` and `start` are detached
observations. `status` is `before`, `executing` or `completed`; `waiting` is a
boolean derived from unfinished work, not an accepted wait Event. `derived`
contains Calls directly sourced at this Call, including completed-result work.
`tool_proposals()` returns suggestions.

Session owns the relationship queries `derived_calls(call_id)`,
`call_recipient(call_id)`, `received_calls(call_id, point=None)` and
`call_waiting(call_id)`. Omitting `point` selects all recipients at the Call's
current status. Call's corresponding observations delegate to these queries.
Own request/progress facts remain distinct from aggregate-wide relationships.

`ModelCall.derive(request, point=..., key=...)` and
`ToolCall.derive(request, point=..., key=...)` delegate to Session, preserving proposed identity and input,
attaches `CallOrigin(call_id, status, point, key)` as the request's `origin`, and
resolves an occupied position to its original request when work is equal.
Conflicting work raises `ValueError`. It does not accept a request, mutate the
Session or start execution. It delegates to
`Session.derive_call(call_id, request, point=..., key=...)`, which owns stable
position lookup and source/binding validation. Acceptance independently revalidates
the origin against the new aggregate state.
Before points are bound interceptor IDs; `execution` denotes the bound executor;
`result` denotes accepted model output and uses a proposal ID as key. Execution
wrappers needing separate local results use their bound point identities.
Wrapper points are `extension-id:model_call:wrap:index` or
`extension-id:tool_call:wrap:index`, where the zero-based index belongs to that
extension's ordered wrappers at the hook. The terminal executor retains
`execution`; forwarding through a wrapper does not change the result recipient.
Binding versions/configuration remain in SessionBinding, not copied into a
second mutable origin authority.

`SessionChoices.tools` records an ordered selection of tool names. `None` uses
the bound catalog; an empty tuple selects no tools. Profile tool choices become
these initial Session choices, so changing a Profile cannot change an existing
Session's prepared tool catalog.

`Session.accept_tool_response(response)` validates a definitive Tool response and creates
the corresponding ToolResultEvent; a response cannot be passed as an Event to `accept`.
This is a pure domain operation, not an alternate public input channel.
`Session.accept` MUST NOT mistake a report Input event for a Final result.
The Harness execution flow persists report arrival as an Input event, stages it, applies
after Policy, and atomically accepts resulting Events with input acknowledgement.
Interrupted execution recovery belongs to the execution flow using its evidence
ports, not a Session confirmation transition. Runtime coordinates when to resume it.
ModelResponse and ToolResponse have no authority to become Final results merely
by being constructed. After interception receives the staged report, not a
committed result record.
Nondefinitive reports are rejected at ingress rather than staged as permanent
unresolved work. A local provider returning incomplete output fails validation:
its partial content and proposals are not accepted as successful output.

Before interceptors and execution handlers may return `Await(calls=(...))`
with derived requests from `context.derive(request, key=...)`. The context fixes
the current bound point; callers cannot impersonate another point.
Consumers receive `context.request`, `start` and processing-local `derived`
Calls; the local view includes result-derived Calls inheriting that point's
recipient, but excludes work addressed to other points. Each entity's `derived` remains
the direct provenance view, whereas this context view is recipient-scoped.
Model invocation/interception also receives `model_input`.
`context.event(...)` proposes a ContributedEvent, not permission to commit.
After interception accepts only
descriptive ContributedEvents. Declared configurations and tool arguments may be
plain typed dataclasses; no validation framework is prescribed.

### Event ingress and activation surface

`Runtime.submit_event(event)` admits supported Input events to the durable inbox
and returns admission identity, not proof of completed processing. It rejects
arbitrary creation, execution start, Final-result or limit-notification injection
through this input API. Explicit resume submits a `ResumeRequestedEvent` through
this same durable ingress.
`submit_message` and `submit_tool_result` are typed conveniences over the same
ingress, not separate reliability mechanisms. `stage_result` also persists a
report Input event; report reads may project its payload without changing identity.
External notifications require source authorization at the host boundary.

`Runtime.initialize()` initializes storage without executing work.
`Runtime.start(idle_retention=...)` starts the host-owned activation loop, scans
durable readiness and returns; retention is a nonnegative number of seconds.
Repeated start is idempotent. `Runtime.close()` is idempotent, stops local processing and releases
resources without deleting pending work. Service starts/stops its Runtime
instances with its own process lifetime, not with a client connection.
`Runtime.wait_idle(session_id=...)` waits for the current host-owned activation
without taking execution ownership. Cancelling that wait does not cancel Session
processing; execution errors propagate to the waiter and are logged by the host.

`Runtime.activate(session_id=...)` is a coalescible wake-up hint; durable readiness
remains authoritative. It does not create a resume input or reset a turn budget.
`Runtime.run()` may remain a low-level bounded-turn API for embedded drivers and
precise recovery tests, but also honors the durable turn boundary: calling it
again is not an implicit resume. Normal callers never need it after new input
admission; restarting alone does not resume a turn that stopped at its limit.
`Runtime.inspect_activation(session_id=...)` returns a read-only runtime observation:
`state` is `active`, `idle` or `absent`; `activation_id` identifies the retained
in-memory instance and is `None` when absent. Inspection does not activate a
Session. These observations are not domain Events or persisted business statuses.

`builtin(require_approval=("tool-name", ...))` provides an external `inquire`
tool and a tool-before approval interceptor. `inquire` accepts `prompt` and returns
a JSON object containing `answer`. For approval, `answer` MUST be a boolean;
other information inquiries may use other JSON answers. Approval is opt-in by
configured tool name and MUST reject configuration that recursively requires
approval of `inquire`. `builtin()` exposes inquiry without requiring approval.
These are extension payload semantics, not Harness parsing rules.

### Storage and test-driver surface

The domain owns `SessionRepository`, whose `create_session` and `read_history`
operations preserve aggregate identity and provide committed history for replay.
An absent Session has empty history. Reads are detached and do not acquire a lease,
execute work or include pending input. Its `HistoryEntry` envelopes carry recording
position and time without changing the domain Events.

`RuntimeStore` extends this contract with execution/recovery operations.
Atomic updates still use `append`, committing Events and inbox acknowledgement
under one execution fence; there is no separate unprotected `save` operation or
Call repository. Concrete storage implements both contracts outside the Harness.
`create_store(location=..., now=...)` selects the real
adapter and injects its authoritative clock. Reopening the same location must
recover the same records. The test driver MUST NOT substitute a second domain
implementation or a fake persistence implementation to make acceptance pass.
The scripted provider records prepared inputs, binds output templates to the
current Call and Session, and raises scripted exceptions. It does not implement
Session transitions, Policy, recovery or tool execution.

The port provides creation/history access (`initialize`, `create_session`,
`read_history`, `read_snapshot`), admission (`enqueue`, `pending_inputs`, `read_response`),
protected result staging
(`stage_result`, `pending_result`, `staged_result`), atomic commitment (`append`), execution
authority (`acquire_run`, `release_run`) and the effect ledger
(`read_tool_call`, `claim_tool_call`, `complete_tool_call`). `staged_result`
returns both the report and its acknowledgement handle; `pending_result` reads
only the report. These operations correspond to the
execution/recovery diagram; they do not prescribe tables or backend classes.
`enqueue(item=...)` accepts Input events, not naked report values. Admission and
commits with remaining eligible work retain activation readiness atomically.
Exhaustion retains the stopped turn's boundary and notification without creating
readiness from that notification or old work. A newer unconsumed Input event must
survive the same commit and permit the next turn.
The activation loop discovers candidate Sessions through `pending_sessions()`
and checks live inbox/history under execution authority. Readiness is runtime
metadata reconstructible from durable work, not a Session status or a domain
event demanding a second unprotected write. Consuming one readiness observation
MUST NOT erase a newer arrival. History replay stays pure and never replays effects.
`read_turn` observes durable turn identity, charged attempts, an in-flight Call
and exhaustion. Under the execution fence, `begin_turn` reuses interrupted work
or starts a turn eligible for fresh input; `begin_operation` reserves one attempt
before execution, and `finish_operation` settles its reservation. Final-result and
derivation commits settle the corresponding reservation atomically. `mark_idle`
retains the turn boundary and any concurrent input readiness. These are execution
metadata operations, not accepted domain Events.
Storage `create_session` atomically persists the creation Event and returns `True`,
or returns `False` without changing an existing Session. Harness
`Runtime.create_session` remains idempotent by default; `exist_ok=False` requests
strict creation and raises `SessionAlreadyExistsError` when the transaction did
not create the Session. Client protocol creation uses this strict mode so a
concurrent loser cannot report success with another request's choices or binding.
`read_snapshot` returns a `SessionSnapshot` containing history entries and pending
inputs from one consistent, read-only view. This is a Harness runtime read result,
not a domain Event or another aggregate. `Runtime.inspect_state` reconstructs
the Session and returns it together with those pending inputs without requiring
execution ownership or matching capabilities. Client state projections use this
joint read instead of combining independently read history and inbox contents.
`append` accepts an expected history position, proposed Events and an optional
`consume_result` handle in one atomic operation. `stage_result(response=...)`
returns that opaque `result_id`; it is not the final Event's identity.
History entries expose `event`. Admission returns `created` and `item`, the
admitted Input event, whose processing may still be pending. Receipt time comes
from the injected clock.
For local effects, the ledger records that clock's durable report time; recovering
the report later does not change it. External consumer timestamps have no authority.
History and effect ports share execution authority and the authoritative clock.
They also share the atomic receipt-consistency boundary: commitment and claims
must reject a stale read miss when a receipt has already been accepted. The
adapter signals this retryable condition with `ReceiptPendingError`; execution
reselects evidence without treating the condition as a definitive result.
A registered execution derivation permits continuation after its results arrive.
It is not proof that a later interrupted effect never occurred; execution must
consult current durable execution evidence before resuming.

Tests may forward this port and interrupt an operation before delegation or
after a successful delegated write. They must not subclass a concrete database
adapter, replace its module globals or simulate the business transition itself.
Codec contracts require lossless finite-JSON round trips, not library methods.
Event encoding uses format version `1`, suffixed event type names and `event_id`.
History envelopes expose `event`; WebSocket Event frames have type `event`.
Unsupported encoding versions are rejected, not silently migrated.
Adversarial tests may copy and alter public fields to check boundary validation;
they do not require a production copy API or a particular dataclass hierarchy.
Public views may expose immutable containers or detached copies; mutation
attempts must never change accepted state.

## Product ownership and evidence

The target follows inward dependencies. No separate aggregates are introduced for
records, waiting states, transport connections or extension bundles.

| Owner | Responsibility |
| --- | --- |
| Harness domain | Session aggregate root, owned Calls, accepted facts, next-work decisions, derivation and result recipients, repository contract and pure model-input selection |
| Harness execution | Per-Session turns, Policy sequencing, model/tool invocation, report processing, atomic commitment and evidence-based recovery |
| Harness runtime | Bound environment and infrastructure ports, event ingress, Session access, activation, execution authority and residency coordination |
| Harness extensions | Capability declaration, validation and composition, not a transport plugin mechanism |
| Builtin extension | Inquiry tool schema and before approval rules, packaged outside Harness |
| Harness record codec | Lossless durable record encoding; not a Service wire envelope or an execution engine |
| Service application | Use cases delegating to Harness execution, request rejections and detached read projections |
| Service interfaces | RESTful + WebSocket adapters and routing |
| Service protocol | Independently installable transport contracts, schemas and detached result types |
| Service composition | Harness hosting, adapter selection and process lifecycle |
| External infrastructure adapters | SQLite and Copilot/LiteLLM or other implementations of Harness ports; their distribution is not prescribed |
| Clients | CLI, web, desktop and other protocol consumers, with presentation and connection management |
| Test composition | Real infrastructure selection plus deterministic providers/clocks, outside the Harness's production dependency boundary |

Domain-owned binding values and Tool result constraints contain no executable callbacks.
Their public exports through the runtime/extension namespaces do not introduce
outward domain imports. Harness orchestration depends on ports, not SQLite or LiteLLM.
`create_runtime` composes those ports explicitly; merely importing a package
creates no database, starts no work and performs no network access.
Response-schema references resolve locally; domain validation never retrieves
remote schema resources.

| Implementation | Ownership | Acceptance evidence |
| --- | --- | --- |
| `duraagent.harness.domain`, `.runtime`, `.extensions.api` | Complete Harness execution through injected ports | Independent behavior scenarios and real-adapter recovery |
| `duraagent.services.infrastructure`, `.bootstrap`, `.testing` | Concrete integration, process composition and real test-store selection outside Harness | ARC-001/ARC-002 structural checks and existing adapter/process regressions |
| `duraagent.services.application` | Harness-delegating use cases | ARC-002 inward-dependency checks and request/snapshot scenarios |
| `duraagent.services.interfaces` | REST/WebSocket transport | ARC-002 plus SVC-001 through SVC-005 over real loopback sockets |
| `duraagent.services.protocol` | Independently installed public protocol and result contracts | ARC-002/ARC-003 checks and isolated wheel installation |
| `duraagent.clients.cli` | Network CLI, console and Python connection implementation | ARC-003, real CLI subprocess and shared-instance network scenarios |
| `duraagent.harness.extensions.arithmetic` | Independently packaged arithmetic tools | Tool execution and isolated plugin installation |
| `duraagent.harness.extensions.builtin` | Independently packaged inquiry and approval | ARC-005 and EXT-007 scenarios (target implementation) |
| Creation, receipt admission and coherent inspection | Harness guarantees, not transport-specific business rules | RUN-008, RUN-007 and RUN-009 plus real SQLite race tests |

`tests/specs/test_architecture.py` guards repository-wide ownership, dependency
directions (including Harness inner layers), domain Event naming and repository
responsibilities. It does not prescribe exact class locations, direct base
classes or literal PlantUML declarations.
`tests/specs/test_distribution.py` verifies workspace membership, wheel ownership
and independent installation, including running pure Harness contracts without the host.
Source checks are intentionally limited to structural evidence: they cannot
prove that a handler delegates correctly, nor that a network endpoint works.
The [CLI guide](../cli.md) describes separate Service/Client processes and an
optional shared-process example that still communicates over HTTP.
The optional Copilot adapter remains a
single-completion provider; it does not own tools, approval or continuation.

## Service protocol

The v1 baseline uses REST for commands/queries and WebSocket for newly committed
Events. It does not expose a second agent engine, arbitrary remote method
invocation, token streaming, runtime scheduler controls or cancellation commands.
Automatic activation is a Harness guarantee hosted by Service, not a client command.

### SVC-001 — REST resources preserve Harness semantics

All paths below start with `/v1/runtimes/{runtime}/sessions`. Path identifiers are
URL-encoded strings. POST bodies MUST be finite JSON objects with the declared
fields; unknown fields, duplicate keys and wrong types are rejected before Harness
admission. Session responses use `SessionView`; history returns `HistoryItem[]`.
The machine-readable request/response shapes are in `duraagent.services.protocol`.

| Method and suffix | Body | Result |
| --- | --- | --- |
| `POST` collection (no trailing slash) | `session_id`, `model`; optional `system_prompt`, `reasoning_effort` | 201, strict creation |
| `GET /{session_id}` | None | 200, coherent state inspection |
| `GET /{session_id}/history` | None | 200, all accepted Events with zero-based `index`, `recorded_at`, `event` |
| `POST /{session_id}/messages` | `content`; optional `input_id` | 200, admission plus Harness advancement |
| `POST /{session_id}/events` | `event` (versioned Input event encoding) | 200, durable admission plus automatic activation; not arbitrary domain-event injection |
| `POST /{session_id}/continuations` | Optional `input_id` | 200, admit a ResumeRequestedEvent and activate without a new prompt |
| `POST /{session_id}/calls/{call_id}/receipts` | `execution_id`, `outcome`, `result` | 200, ordinary Tool response admission and advancement |

Expected rejections use `{"error":{"code":...,"message":...}}`: invalid request
400, missing Runtime/Session 404, and state/binding/execution conflicts 409.
Authentication uses 401. HTTP 200 MUST NOT imply a successful Final result:
`pending`, `waiting` and `failed` are valid response states. Recovery diagnostics
are execution-layer information, not a fourth Call status.
An `input_id` retries the same admission without replacing its first payload.
Clients MUST NOT automatically retry mutations. Inquiry responses use the ordinary
receipt endpoint; no core question-answer or domain confirmation endpoint is required.
HTTP handlers may await the operation's normal response boundary, but automatic
execution belongs to the started Runtime and survives disconnection. The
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
The source is durable accepted history, not best-effort observers, pending inputs
or transient model tokens. Each connection has an independent delivery position.

Clients MUST maintain their own local read model. On initial connection or
reconnection, establish the subscription and receive its initial checkpoint
**before** querying REST history. Buffer incoming Events during that query,
rebuild or catch up local state from history, then apply subsequent pushes in order.
The overlap MUST be deduplicated by position/Event identity; a position gap requires
explicit history catch-up rather than silently advancing local state. The Python
client's `events(...)` async context manager waits for readiness before yielding
the live iterator, so callers can query history inside that context without a
subscription gap. Non-event state, such as pending inputs, is queried separately.

Reconnection starts at the current tail; the server does not replay missed Events
or persist client synchronization progress. REST history remains available for
client-driven catch-up; the baseline retains full Harness history with no silent
truncation. Neither subscription nor history inspection executes tools.
Client frames after authentication are rejected; commands use REST.
Errors use `{"type":"error","error":...}` and close
1008 for request/authentication rejection, 1011 for internal failure. Host shutdown
closes subscriptions with 1001; clients decide whether and when to reconnect.

### SVC-004 — Transport failure is not agent completion

Unexpected handler/execution failures MUST be logged by the Service and returned
as HTTP 500 `internal_error`, without putting private exception diagnostics in
that response. Cancellation is not converted into success. Disconnecting an HTTP
client MUST NOT itself cancel an admitted Harness run; the Service runner disables
handler cancellation on disconnect. The Harness remains responsible for durable
outcomes and interruption recovery. Inspect after an ambiguous response; a lost
HTTP reply does not undo admission or effects. Shutdown drains HTTP handlers for
up to 30 seconds in the standalone host, then Harness interruption/recovery rules
apply. No automatic replay of side-effecting requests is introduced.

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

## Executable acceptance and change discipline

### GOV-001 — Traceable, independent contracts

Behavior scenarios MUST be derived from this vocabulary, the model's ownership
and transition rules, and the numbered requirements, not from an existing API.
Every production import MUST have a declared public-contract role and model
anchor. A test MUST NOT add a stronger business constraint solely because an
implementation happened to enforce it.

Every numbered requirement in this document MUST have an independently authored pytest
scenario under `tests/specs/`, tagged `@pytest.mark.spec("ID")`. Every referenced
ID MUST be defined here. Contract scenarios MUST be independently authored and
exercise public behavior or, for architecture requirements, inspect ownership
and dependencies. A structural scenario is not transport behavior evidence.
Skipped or expected-failing scenarios do not establish acceptance. Unimplemented
numbered contracts remain ordinary failing tests, not `skip`/`xfail` exceptions.
Traceability means a scenario exists; conformance additionally requires it to pass.
Scenario adapters may evolve with a new implementation; existing
Python import paths and constructors do not prescribe its architecture.

Scenarios are grouped by their evidence boundary, not duplicated per distribution:

| Location | Evidence |
| --- | --- |
| `tests/specs/harness/` | Pure Harness behavior using only Harness public contracts |
| `tests/specs/conftest.py` | Shared Harness-only fixtures, reusable in isolated-wheel acceptance |
| `tests/specs/integration/` | Runtime, extension, repository and network behavior with concrete SQLite/Service adapters |
| `tests/specs/integration/conftest.py` | Concrete storage and network fixtures, unavailable to sibling suites |
| `tests/specs/test_distribution.py` | Virtual workspace and real-wheel installation, coexistence and removal |
| `tests/specs/test_architecture.py` | Repository-wide ownership, dependency directions and architectural naming/role constraints |
| `tests/specs/test_specification.py` | Vocabulary, requirement and diagram traceability |

Governance MUST discover all nested specification modules and fixtures. Scenario
identities include their relative path, so equal filenames in different evidence
groups cannot overwrite one another. Isolated Harness acceptance copies the same
`harness/` scenarios and shared fixtures outside the checkout; it does not substitute
a second, weaker set of smoke assertions. SQLite-backed execution and recovery
remain integration evidence even though their behavioral requirements belong to
the Harness.

Implementation regressions outside `specs/` remain separate from normative
acceptance. They may inspect concrete adapters, private implementation details
or platform-specific behavior; they are not automatically specification evidence.
Their placement follows the tested boundary:

| Location | Regression scope |
| --- | --- |
| `tests/services/` | Service application and concrete provider behavior |
| `tests/clients/` | Client protocol handling and console behavior without Harness or host implementations |
| `tests/integration/` | Cross-package composition, SQLite races, real processes and example workflows |

Client-only cases are separated from Service-backed cases even when they exercise
similar commands. Process workers and the test Service harness live beside their
integration callers, not at the test root. These tests complement specs; moving
them does not change domain assertions or turn implementation details into
normative requirements.

Each vocabulary term MUST be necessary to at least one numbered rule and have a
behavior scenario tagged `@pytest.mark.terms("Term")`. Together, its scenarios'
requirement tags MUST cover the rules explaining that term. Domain diagram
concepts MUST use the exact vocabulary, not implementation names or undeclared synonyms.
Every term MUST be represented as a class, state or explicit relationship role;
role annotations use `' @role Term`. Do not invent a class for a state or role.

Each diagram relationship, status transition and execution/recovery branch
MUST belong to a named contract region. PlantUML comments delimit a region with
`' @contract name REQUIREMENT-ID ...` and `' @contract-end`. Scenarios link to it
with `@pytest.mark.diagram("relative/path/topic.type:name")`, relative to
`docs/specs` and without the `.puml` suffix. Discovery is recursive; the relative
path, not the basename, identifies a diagram.
References MUST resolve in both directions and cover the region's requirements.
These annotations do not generate diagrams, prose or behavioral assertions.
Comment annotations MUST NOT match an editor's diagram start/end patterns.
The VS Code PlantUML extension scans raw lines, including comments, for
`@start` or `@end` followed by a word. Only the real diagram delimiters may match;
the contract terminator uses the `@contract-end` spelling to preserve the full preview.
Execution structures declare `' @boundary execution` and use the execution
mechanism vocabulary. Extension diagrams declare `' @boundary extension` and use
the separate Harness extension interface vocabulary. Both use `mechanism` scenario
markers; neither may be added to the domain `terms` vocabulary merely to pass
cross-checking. Architecture diagrams declare `' @boundary architecture`, use
the architecture vocabulary and `architecture` scenario markers, and may model
packages, components and interfaces. Builtin capability diagrams declare
`' @boundary builtin`, use the separate builtin vocabulary and `builtin` scenario
markers. Concrete capability terms MUST NOT enter the core extension vocabulary.
All five vocabularies remain distinct.
The same reference, requirement-coverage and no-bypass checks apply to each.
Vocabulary boundaries are distinct from diagram ownership: execution and runtime
views may refer to domain concepts without becoming domain behavior diagrams.
Harness diagrams MUST use one of the four responsibility directories above.
Domain diagrams MUST NOT claim execution or composition requirements; Runtime
coordination diagrams MUST NOT define Call, derivation, Model-input or Policy rules.
Class members have one structural definition. Visible `Class.member` references
in behavioral views MUST resolve and preserve attribute/operation distinctions.
Each activity region must use at least one such reference; comment-only links do
not satisfy this check. Domain behavior must not invoke execution/extension members.
These structural checks prevent naming drift; scenario assertions still establish
the semantics of the referenced behavior.

Vocabulary and diagram cross-checks run independently of implementation:

```bash
uv run pytest tests/specs/test_specification.py
```

Check product boundaries and real network behavior separately:

```bash
uv run pytest tests/specs/test_architecture.py
uv run pytest tests/specs/test_distribution.py
uv run pytest tests/specs/integration/test_service.py
```

The domain gate precedes changes to orchestration or infrastructure:

```bash
uv run pytest tests/specs/test_architecture.py tests/specs/harness
```

`tests/specs/harness/test_state_sequences.py` enumerates before/execution derivation
positions, all success/failure combinations and every causally valid leaf-completion order
for a bounded nested-derivation graph. Each accepted prefix and its serialized
replay are checked against explicit expected Call states, blockers and recipients,
not just against one another. Invalid transitions are also tried after a valid
batch prefix to establish atomic rejection. These pure cases run unchanged in the
isolated Harness wheel gate; they require no provider, storage or extra test library.

For the Harness's installed-artifact gate alone:

```bash
uv run pytest tests/specs/test_distribution.py -k harness_wheel
```

Distribution acceptance builds every member with `uv build --all-packages` and
uses isolated Python processes without checkout imports. Test dependencies and
runtime dependencies are constrained by `uv.lock`; these installs may populate
uv's dependency cache but never call a model provider.

Missing implementation imports are unmet contracts, not reasons to skip scenarios
or add fake passing implementations. Run the complete acceptance suite, including
real-adapter recovery cases, with:

```bash
uv run pytest
uv run pyright
uv run ruff format --check packages tests examples
uv run ruff check packages tests examples
uv build --all-packages
```

`tests/integration/test_process_recovery.py` kills real subprocesses at input admission,
model staging, effect execution, ledger completion and final-commit boundaries,
then restores through a new process and the actual SQLite adapter. Existing
implementation-specific confirmation regressions are not evidence of the revised
RUN-004 contract; normative recovery scenarios require no domain confirmation.
These cases use a shared deterministic clock to expire dead owners' leases
without wall-clock sleeps; they verify process interruption, not power-loss
durability or exactly-once effects in an external service.

The `Core acceptance` GitHub Actions workflow runs locked dependency installation,
formatting, lint, types, the complete suite and distribution builds on Python
3.12 and 3.13 for pushes and pull requests.

The normal `uv run pytest` invocation includes it. `uv run pytest -m spec` selects
the same contract category across the repository. The traceability checks verify
vocabulary, references and scenario coverage, not the meaning of arbitrary prose.
Review MUST also compare each definition, guard and recovery branch with the
linked assertions, including rejection cases. Passing link checks alone is not
proof of semantic agreement.

A domain behavior change requires an explicit specification decision and aligned
document, diagram and scenario changes. Do not weaken assertions to accommodate an
implementation regression. Implementation refactoring alone does not justify
changing a requirement. New concepts require a definition, ownership, lifecycle
and acceptance scenarios before they become part of this baseline.

PlantUML sources are self-contained. Component, class and state diagrams use
Graphviz rather than forcing Smetana; activity and sequence diagrams use
PlantUML's own layout engines. The local `tools/plantuml.py` client supplies PlantUML and
Graphviz; no public rendering server or remote includes are required. The executable
script uses `uv` to manage its Click dependency independently of the workspace.
Rendering reuses the local server. Syntax checks use the full one-shot CLI:

```bash
tools/plantuml.py cli -- -checkonly 'docs/specs/**/*.puml'
tools/plantuml.py render --format svg -o rendered 'docs/specs/**/*.puml'
```

Use `tools/plantuml.py --help` or `tools/plantuml.py render --help` for options.

The render command writes SVG files under `docs/specs/rendered/`; these are local
previews, not specification sources. The architecture overview separates Python
namespaces from independently installed distributions: in particular, the
Service-owned public protocol is a separate wheel, not part of the host wheel.
Its ownership layers read from top to bottom: Clients, Service, then Harness.
Hidden layout links constrain placement only; they do not declare dependencies.
The Call state machine separates status transitions from derived waiting,
without duplicating waiting states or domain interruption branches. Reduce crossings without removing transitions or
associations, and keep relationship labels clear of other lines.
