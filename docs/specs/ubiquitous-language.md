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
| [Harness, Service and Clients](architecture-overview.puml) | Product ownership and dependency boundaries |
| [Service protocol](services-protocol.puml) | Authentication, resource routing, durable streaming and transport failures |
| [Domain model](harness-domain-model.puml) | Required classes, responsibilities, relationships and invariants |
| [Call state machine](harness-domain-call-state-machine.puml), [Question state machine](harness-domain-question-state-machine.puml) | Derived states, legal transitions and rejected input |
| [Session progress](harness-session-progress.puml), [Call progress](harness-call-progress.puml) | Conversation, tool and child work; policy, waiting, failure and confirmation |
| [Execution and recovery](harness-runtime-execution-recovery.puml) | Harness runtime execution and commitment mechanisms |
| [Extension contracts](harness-extensions-api-contracts.puml), [extension assembly](harness-extensions-api-composition.puml) | Harness extension interfaces, permitted contributions and composition boundaries |
| [`tests/specs/`](../../tests/specs/) | Pure Harness contracts, cross-package integration, independent distribution acceptance and traceability; these are distinct kinds of evidence |

Diagram files share this directory and use hyphenated package prefixes:
`harness-domain-*`, `harness-runtime-*`, `harness-extensions-api-*` and
`services-protocol`. Harness-wide business processes use `harness-*` rather than
assigning a cross-layer process to one implementation subpackage.
`architecture-overview.puml` describes the boundaries between packages.

Diagrams describe concepts, not a required Python class hierarchy. States in the
state machine diagrams are derived views, not additional persisted status fields.
Tests assert observable behavior through the public contracts listed below,
not private attributes, filenames, cache strategies or a particular database
schema. Constructing an Event proposes a record; only acceptance changes Session
history, and runtime commitment makes that change durable. Reports and definitive
result events have different contracts.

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
| Runtime | A Harness execution instance that invokes domain transitions and coordinates ports; not a network server or a client connection. | ARC-001 |
| Infrastructure port | A Harness-owned abstract contract for model invocation, storage, execution evidence or another external capability. | ARC-001 |
| Session repository | Domain-owned persistence contract for atomic Session creation and detached, ordered committed history. Execution-specific transactions extend it through runtime ports; it is not a repository for individual Calls. | ARC-001 |
| Infrastructure adapter | An implementation of a Harness port, composed outside the Harness by the Service or another embedding application. | ARC-001, ARC-002 |
| Service | `duraagent.services`: hosts Harness instances, composes adapters, and owns the client-facing RESTful and WebSocket boundary. It delegates agent semantics to the Harness. | ARC-002 |
| Client protocol | Service-owned resource operations, wire data and errors, and WebSocket interaction rules. It is not the Harness's Python API or an in-process Runtime Protocol. | ARC-002, ARC-003 |
| Client | CLI, web, desktop or another presentation/integration implementation using the Service's client protocol, not Harness objects or infrastructure ports. | ARC-003 |
| Client connection | A Client's transport relationship with a Service; it is not a domain Session, Call or execution lease. | ARC-003 |

### ARC-001 — Complete Harness, abstract infrastructure

The Harness MUST own agent execution semantics as well as the domain model: model and
tool execution, Policy sequencing, extension composition, durable continuation
and recovery remain Harness responsibilities. An embedding application MUST be able
to use these capabilities without starting a Service or importing a Client.
The Harness MUST define infrastructure ports, not contain concrete database/provider
adapters, service transport schemas, server bootstrapping or client implementations.
Domain, runtime and extension mechanisms remain internal Harness layers.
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

## Ubiquitous language

These terms describe the problem, not the software that implements it. Each term
exists to express a required distinction; the last column identifies the rules
that need it. Class names, fields, storage mechanisms and execution infrastructure
do not belong in this vocabulary.

| Term | Definition and boundary | Required by |
| --- | --- | --- |
| Profile | Reusable instructions and choices of model and available tools. It describes how a Session should work; it is not an ongoing interaction. | PRO-001, PRO-002 |
| Session | One continuing interaction, with its own agreed instructions, Events and Calls. Later input or changes to a Profile do not replace its initial choices. | SES-001, PRO-002 |
| Event | An immutable domain record of creation, input, requested work or progress. A proposed Event changes Session state only when accepted; reports and tool proposals are separate values. | EVT-001, SES-002 |
| Call | One requested unit of work, belonging to a Session, with fixed intent and at most one Final result. | CAL-001, CAL-002 |
| Call request | An Event establishing a Call and fixing what it must do. It does not establish that the work has been performed. | CAL-001, CAL-002 |
| Model Call | A Call asking a model to respond. Its response may include Tool proposals. | CAL-004, MOD-001 |
| Tool proposal | A model's suggestion to use a tool with particular input, identified within that Model Call's response. Accepting it establishes a distinct Tool Call and preserves its origin. | CAL-002 |
| Tool Call | A Call asking a tool to perform an action. A Tool proposal alone does not authorize or deliver that action. | CAL-002, CAL-003 |
| Tool assignment | An Event assigning an established Tool Call to its executor, with the expected response. It preserves the requested work; it does not prove that the action completed. | CAL-002, CAL-003 |
| Tool receipt | An executor's reported outcome for a Tool assignment. It may be uncertain or invalid and therefore need not establish a Final result. | CAL-003, CAL-004 |
| Child Call | A Call owned by another Call in the same Session. Its result returns to that parent, rather than becoming an independent conversation response. | DEP-002, DEP-003 |
| Dependency | A prerequisite for further work. An ordinary Event is satisfied by acceptance, a Call by its Final result, and a Question by a matching Answer. Completion is distinct from success or permission. | DEP-001, DEP-003 |
| Question | A request for information or permission associated with a Call, with a specified kind of expected Answer. It becomes answerable and blocks progress when required as a Dependency; it does not request execution of a new Call. | DEP-005, POL-001 |
| Answer | A response to one Question. A matching Answer completes that prerequisite, even when it denies permission. It is not the execution outcome reported by a Tool receipt. | DEP-005, POL-001 |
| Policy | A rule deciding whether a Call may proceed, must wait or must fail. After execution it may contribute Events, but cannot change the result or request more work. | POL-001, POL-002 |
| Waiting for prerequisites | A Call cannot proceed because one or more Dependencies remain incomplete. Completing all of them permits reconsidering the next step, not bypassing Policy or establishing success. | DEP-003 |
| Unresolved outcome | A Call may already have produced an effect or output, but its Final result cannot safely be accepted. It requires Outcome confirmation, not another execution attempt. | RUN-004 |
| Final result | The accepted outcome of a Call, including its response or failure reason. It is either success or failure and cannot be replaced. Uncertainty is not a final outcome; failure still completes a Dependency. | CAL-001, CAL-004, DEP-003 |
| Outcome confirmation | An explicit, authorized decision establishing the Final result of a Call with an Unresolved outcome. It must respect known evidence; it does not repeat work or replace a Final result. | RUN-004 |

Use these terms in the domain diagram and behavior scenarios. Do not introduce a
second concept merely because an implementation uses a different name. The
execution/recovery diagram describes Harness runtime mechanisms; its participants
are not additions to the domain vocabulary.

The distinctions are intentional: a Tool proposal suggests work, a Call request
establishes it, a Tool assignment delivers it, a Tool receipt reports it, and a
Final result settles it. A Question asks for information; an Answer supplies it;
Policy decides what that information permits. Waiting for prerequisites concerns
missing prerequisites; an Unresolved outcome concerns work that must not simply
be attempted again. None of these pairs are interchangeable synonyms.

In particular, a Session is not an HTTP/WebSocket connection; a Call is not an
HTTP request; and a Final result is not a successful transport response.
`SessionView` is a Service projection, not an additional Session aggregate or
persisted domain status. A Service request rejection is distinct from a failed
Model/Tool Call. Harness post-commit observation is best-effort (EXT-006), not an
implicit WebSocket delivery or replay guarantee.

## Ownership and model boundaries

- Session is the sole aggregate root. It owns event ordering, Call identities,
  cross-Call dependency validity and the atomic acceptance boundary.
- Call is an entity within that aggregate. It owns its request, lifecycle and the
  validity of events describing that Call, but has no independent repository.
- Profile declares defaults; creation commits effective configuration. Restoring a
  Session does not consult a changed Profile to rewrite those choices.
- Runtime owns execution, invokes domain transitions and commits accepted Events. Storage implements atomic
  persistence and fencing; it does not invent business identity or choose policy.
- Providers and consumers return reports. Runtime validates them and proposes
  result Events; atomic commitment makes the accepted Events durable.
- Extensions own their payload semantics. Core owns shared identity, dependencies
  and lifecycle rules even when an extension proposes the events.

The current domain source groups these roles without generic base classes.
The module map describes the implementation, not a required class inventory or
direct Python inheritance layout:

| Module under `duraagent.harness.domain` | Classification and responsibility |
| --- | --- |
| `aggregate_roots` | `Session`: validates and reconstructs the complete aggregate |
| `entities` | `Call`: an owned entity view, never an independently persisted aggregate |
| `value_objects` | Profile, choices, binding values, assignment terms, Tool proposals, Tool receipts and Outcome confirmations |
| `events` | Immutable creation, input, request, assignment, contribution and lifecycle Events; acceptance adds them to Session history |
| `repositories` | `SessionRepository` contract and `HistoryEntry` read envelope; no concrete persistence or execution coordination |
| `model_input` | Prepared `ModelInput` value and the pure domain service selecting its bounded input |

Value objects have no independent mutable lifecycle; they may carry references or
proposal identities. Event identities support ordering, causality and deduplication,
not independent entity mutation. Questions and Answers remain immutable records:
their disposition is derived by the owning aggregate. Repository envelopes are
read metadata, not domain Events. DDD classifications describe these roles, not
additional business concepts in the ubiquitous language.

The class diagram defines the required conceptual structure, not merely names:
Session owns accepted Events and Calls; Call fixes its request and finality;
Model Call and Tool Call specialize the kinds of work. Call request, Tool
assignment, Final result, Question and Answer are kinds of Event. Tool proposal is
a suggested value and Tool receipt is an unaccepted report, not another accepted
Event. Dependency is a relationship, Policy a rule, and Outcome confirmation an
authorized decision.

Child Call is an ownership role applicable to either kind of Call, not a third
kind of work. Waiting for prerequisites and Unresolved outcome are states, not
classes with independent lives. A Session has no separate completion lifecycle
in this baseline: completing its current Calls does not close the continuing
interaction. A Question is answered once or closes with its owning Call.
Its presence alone does not impose a Dependency.
Recording a wait and recording an Unresolved outcome are different Events.
An unresolved Call has no artificial Dependency on its own request.
Profile, rules, values, reports and confirmation decisions do not acquire a
separate work lifecycle. Accepted Events are immutable. The two state machines
therefore describe Call progress and Question disposition, rather than inventing
states for every class.

## Event and Session requirements

### EVT-001 — Ownership and identity

Every event MUST identify its Session before storage. Serialization MUST preserve
business identity and causal references without a storage envelope. A Session MUST
reject foreign events and duplicate event identities; Call events MUST identify
their operation. Causation, correlation and dependencies MUST remain distinct.

### EVT-002 — Persistable values

Durable event payloads and tool arguments MUST be finite JSON values. Invalid
numbers MUST be rejected, not silently converted to null. A model-proposed tool
call MUST have a nonempty identity before its output can be committed.

### SES-001 — Creation and fixed configuration

A Session MUST begin with exactly one creation event. Its identity, configuration,
binding and metadata MUST be recoverable from that event. Later input MUST NOT
replace its creation configuration.

### SES-002 — Atomic transitions

Applying a batch MUST either produce a fully valid next Session or reject the
batch. The original Session MUST remain unchanged in both cases. Replay MUST
reject the same invalid event sequence as incremental application.

### SES-003 — Isolated observations

Mutating an input object or a returned history, configuration, metadata, Call or
tool-input view MUST NOT change committed events or another prepared Session.

### SES-004 — Replay equivalence

For every valid history prefix, replay and incremental application MUST yield
equivalent configuration, Calls, pending work, dependencies and outcomes.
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

A Call MUST refer to a committed request. Its lifecycle events MUST match its
Session, operation and model/tool family. A Session MUST NOT start another root
while one is unfinished. A Call with a Final result MUST NOT accept another
lifecycle transition or be reopened.

### CAL-002 — Stable requested input

A root tool request MUST preserve the originating Model Call, proposal identity,
tool name and arguments. Proposal identity is unique within one Model Call
response, not across the Session. Distinct responses MAY reuse a proposal
identity. Each accepted proposal MUST establish its own Session-unique Call
identity and MUST NOT establish a second Call when accepted again. Call identity
does not have to equal or differ from the proposal's text; their scopes differ.
A Tool assignment or wait MUST refer to that same Call input.
Assigning a child owner MUST NOT rewrite the child's proposed input.

### CAL-003 — Tool assignment and receipts

A Tool Call MUST NOT finish successfully before Tool assignment. Failure before
assignment is valid. An ordinary Tool receipt MUST match the assignment, expected
response and receipt-time constraints. Duplicate assignment MUST be rejected.
Outcome confirmation is a separate path for a Call with an Unresolved outcome.

### CAL-004 — Outcome meaning

A successful model result MUST contain content, which may be empty when proposing
tools; a failed model result MUST contain an error and no model output.
Unknown tool outcomes MUST NOT enter history as Final results. Success and failure
are final outcomes; unknown is uncertainty, not a third terminal state.
Tool receipts and model responses are reports, not Final results. Validating or
staging a report MUST NOT itself finish the Call. Usage/telemetry fields are not
part of this outcome invariant.

## Child and dependency requirements

### DEP-001 — Valid prerequisites

Dependencies MUST be nonblank, unique, previously known event identities in the
same Session. A event MUST NOT depend on itself. Ordinary events MUST NOT commit
with unfinished prerequisites. Call requests and waits may express unfinished
dependencies subject to ownership rules.

### DEP-002 — Child ownership

A child MUST name its parent request and child key together. The call site is
unique within the parent and creator, including after the child finishes.
Children MUST belong to the same Session and a runnable parent. An interceptor
creator MUST be bound to the parent's hook and before phase.

### DEP-003 — Dependency completion and continuation

A dependent Call MUST wait for all required completions, regardless of reply
arrival order. A child's committed success or failure completes that dependency,
but MUST NOT automatically determine the parent's outcome. Child results MUST
return to their owning continuation, not become root conversation output.
Queued child work becomes eligible when required by its owning continuation,
including through an earlier-sibling prerequisite. Assignment or ordinary
completion cannot bypass that selection; abandonment follows DEP-006.
After assignment, a tool consumer MAY propose child work and its associated wait.
The proposals MUST be accepted together. Resumption retains the assignment and
provides completed children to that consumer; it MUST NOT repeat before Policy.
Re-entering the consumer is permitted only after an explicit durable child wait,
not after an unexplained interrupted effect.

### DEP-004 — Acyclic, owned waits

Unfinished child prerequisites MUST be earlier siblings or the creator's own
extension requests. A parent wait MUST refer to its direct children or its
bound interceptor's requests. Parent/future dependencies and recursive use of
the same interceptor call site at the same hook MUST be rejected.

### DEP-005 — Exact Answers

An Answer MUST match the pending Question's Session, Call, origin, expected
answer kind and causal context. The Question MUST be required by an unfinished
Call's Dependency before an Answer can be accepted. A wrong or duplicate Answer
MUST NOT complete the Dependency. Accepting a matching Answer completes that Dependency; Policy still
decides whether its content permits work. A Question not required as a Dependency
MUST NOT prevent its Call from finishing. Once the Call has a Final result,
outstanding Questions MUST close and late Answers MUST be rejected.

### DEP-006 — Parent failure

A failed parent may close its queued, undispatched children as failed. Each
such result MUST be caused by that parent's failed result. Parent failure MUST
NOT manufacture successful child results or execute abandoned children.

## Model input and policy requirements

### MOD-001 — Bounded conversation input

Root model input MUST contain only the selected root conversation events through
the model request's committed boundary. Child model input MUST use an explicit
prompt rather than inheriting the root conversation implicitly. Both MUST carry
Session settings and the effective tool catalog. Extension events, waits and
child output MUST NOT leak into root conversation input.
Tool-result pairing uses the originating Model Call and proposal identity,
not an assumption that a model-generated identifier is a Session-wide Call ID.

### MOD-002 — Complete, stable input

Model input MUST reject mixed Sessions, duplicate identities, unmatched or missing
tool results and uncertain results. A suspended model Call's input MUST remain
stable across replies and later input. Policy checks MUST NOT silently alter the
prepared input sent to execution.
A new root Model Call MUST NOT be accepted while the preceding root model's
Tool proposals remain unrequested or unfinished.

### POL-001 — Policy decisions

Before execution, Policy may permit progress, require prerequisites or reject
work. Rejection MUST establish failure without executing the Call. Permission
alone is not an Event. Proposed Events and the associated wait or rejection MUST be
accepted together. Policy may be reconsidered after a wait.
Before Policy governs work not yet executed or assigned. An existing Tool
assignment or a staged response MUST NOT re-enter before Policy. An assigned
tool's child wait resumes its consumer, not a new authorization or assignment.

### POL-002 — Post-execution events

After execution, Policy may only contribute Events. It MUST NOT reject, wait,
alter the result or request Child Calls retroactively. Its Events MUST be accepted
together with the Final result and acknowledgement of the received output.
Only definitive reports enter after Policy. Unknown or truncated reports require
confirmation first. After Policy may contribute descriptive Events, not Questions,
Answers or lifecycle Events that change another Call. Failure of after Policy
preserves the report and requires explicit confirmation; persistence failure
instead leaves finalization retryable under RUN-002.

## Durable execution requirements

These are Harness runtime contracts preserving the domain, not responsibilities of
the Session aggregate or additional domain states.

### RUN-001 — Durable input admission

Accepted user input MUST survive a new Runtime instance. Retrying the same input
identity MUST be idempotent and preserve the first accepted payload. Accepted
input and replies MUST NOT be confused with committed Call completion.

Admission validates a new Answer against both accepted history and earlier
unconsumed inputs in one transaction. Competing new Answers to one Question
cannot both enter the queue, even when their values match. A rejection leaves
accepted history and queued input unchanged. Retrying an existing input identity
still returns its original admission, rather than proposing a new Answer.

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
An unassigned request resumes ordinary pre-execution progress; an assigned local
tool with no claim may be claimed and executed for the first time. An assigned
external tool without a receipt remains pending. Incomplete prerequisites remain
waiting; completed prerequisites resume their owning continuation. A model
request without a staged response may execute again using the same fixed input.

### RUN-004 — Uncertainty and final confirmation

An interrupted tool claim without a durable result, an uncertain Tool receipt or
truncated model output MUST suspend for Outcome confirmation. Resume MUST NOT
blindly re-execute that work. Confirmation MUST NOT replace a definitive received
result with a different value or outcome, or rewrite an existing Final result.
Unresolved outcome MUST be recorded explicitly, independently of Dependencies.
Ordinary results or unrelated prerequisite completion MUST NOT bypass confirmation.
A confirmed Final result retains its confirmation basis so replay preserves
that distinction. Confirmation MUST NOT create success for an unassigned tool.

### RUN-005 — Exclusive execution authority

Only a current lease owner may commit protected transitions or claim tool
execution. Another owner MUST NOT advance the same Session concurrently. Loss of
authority MUST prevent further commits. Lease release MUST allow subsequent work.
This does not promise exactly-once effects in an external system.

### RUN-006 — Bounded, resumable progress

A run MUST respect the Session's operation bound and stop on unresolved waits.
The bound counts Call-advancement attempts, not only Final results. Eligible
child work may continue within that bound; external prerequisites and unresolved
outcomes suspend the run when no owned work can advance.
Reaching the bound MUST leave unfinished work resumable, not mark it failed.
A normal run return MUST NOT be interpreted as proof that every Call succeeded.
Definitive execution errors MUST propagate and remain visible as failed outcomes.

### RUN-007 — Atomic Tool receipt acceptance

A Tool receipt MUST be validated against the pending Tool assignment before acceptance.
The store MUST stamp receipt time; a supplied timestamp is not authority.
Identical retries MUST remain idempotent and conflicting replies MUST be rejected.
An accepted timely reply MUST remain valid if processing happens after expiry;
a late success MUST NOT defeat expiry.
Claiming a local effect and committing expiry or uncertainty MUST atomically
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
| ExtensionFactory | Constructs a contribution bundle from validated configuration; must return the selected identity and version. | EXT-001 |
| Extension | An assembly-time bundle of tools, interception and invocation contributions; has no Session state or execution lifecycle of its own. | EXT-002, EXT-003 |
| CallContributions | Ordered interceptors and wrappers for one model or tool execution point. | EXT-002, EXT-004, EXT-005 |
| BoundTool | Tool definition paired with validated input and an optional local handler; absence of a local handler means external result delivery, not success. | EXT-002 |
| Interceptor | Before/after adapter for Policy. Returns decisions or proposed Events; cannot commit them itself. | EXT-004 |
| PipelineWrapper | Invocation adapter receiving a detached context and continuation; it is not a durable wait or a recovery mechanism. | EXT-005 |
| CallContext | Detached execution input for the selected Call; does not expose Session mutation or execution authority. | EXT-005 |
| RunContext | Identity of one execution attempt, not a Session or a lease capability. | EXT-005 |
| EventEnvelope | Detached observation of an already committed Event, with recording position and time. | EXT-006 |
| EventObserver | A post-commit role of PipelineWrapper, not an interceptor that can reject an Event. | EXT-006 |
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
handler; they still require an assignment and a valid receipt.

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
the containing bundle identity. Proposed Events, children and Questions MUST still
pass Session ownership, dependency and commitment rules. Interceptors MUST NOT
commit results, silently rewrite fixed input or turn a received result into a
new request for work.

### EXT-005 — Invocation wrapping, not continuation storage

The first declared wrapper MUST be outermost: entry follows declaration order
and return unwinds it. Run, model and local tool wrappers surround their own
invocation boundaries. Tool consumption MUST follow committed assignment.
Wrappers MAY invoke their continuation or supply a result candidate; they MUST
NOT change fixed invocation input or return a candidate owned by another Call
or Session. Runtime validates results and owns commitment. A wrapper is not
replayed durable state and MUST NOT be relied on for exactly-once execution.
Local tool wrappers may return a child-work wait as specified by DEP-003. Runtime
records it before suspension and supplies the same assignment and child results
on re-entry. This is explicit domain continuation, not a suspended wrapper stack.

### EXT-006 — Post-commit observation

Observers MUST receive detached, already committed Events. Observer failure MUST
be reported without rolling back or replacing those Events. Observation is
best-effort, not a delivery guarantee. Restoring/replaying a Session MUST NOT
republish historical observations. Observation cannot authorize, reject or
finalize work retroactively.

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
| duraagent.harness.domain.Profile | Instructions, model and unique named tool choices | harness-domain-model:profile |
| duraagent.harness.domain.SessionChoices | Effective choices recorded at Session creation | harness-domain-model:profile |
| duraagent.harness.domain.ModelSettings | The model-choice value within Profile and Session choices | harness-domain-model:profile |
| duraagent.harness.domain.Event | Immutable proposed or accepted domain record, without independent entity mutation | harness-domain-model:events |
| duraagent.harness.domain.Session | Aggregate root owning accepted Events, Calls and atomic transitions | harness-domain-model:events |
| duraagent.harness.domain.Call | Aggregate-owned entity exposing the lifecycle and owned work of an accepted request | harness-domain-model:calls |
| duraagent.harness.domain.SessionRepository | Domain-owned atomic creation and committed-history persistence contract | architecture-overview:repository |
| duraagent.harness.domain.SessionCreatedEvent | Creation Event with choices, binding and metadata | harness-domain-model:events |
| duraagent.harness.domain.UserInputEvent | User-provided conversation Event | harness-domain-model:events |
| duraagent.harness.domain.ModelCallRequestEvent | Model variant of Call request | harness-domain-model:request |
| duraagent.harness.domain.ToolCallRequestEvent | Tool variant of Call request, preserving proposal origin | harness-domain-model:request |
| duraagent.harness.domain.ToolProposal | Suggested input and response-scoped proposal identity | harness-domain-model:proposal |
| duraagent.harness.domain.ToolAssignmentEvent | Accepted delivery and response terms for an established Call | harness-domain-model:assignment |
| duraagent.harness.domain.ToolReceipt | Unaccepted tool report, possibly uncertain or invalid | harness-domain-model:assignment |
| duraagent.harness.domain.ModelResultEvent | Definitive model variant of Final result | harness-domain-model:final |
| duraagent.harness.domain.ToolResultEvent | Definitive tool variant of Final result, preserving proposal origin | harness-domain-model:final |
| duraagent.harness.domain.QuestionEvent | Expected information or permission, not execution | harness-domain-model:questions |
| duraagent.harness.domain.AnswerEvent | Response to exactly one Question | harness-domain-model:questions |
| duraagent.harness.domain.ContributedEvent | Descriptive extension-owned Event, not a lifecycle command | harness-domain-model:policy |
| duraagent.harness.domain.PrerequisitesRequiredEvent | Event recording incomplete prerequisites, not uncertainty | harness-domain-call-state-machine:wait |
| duraagent.harness.domain.OutcomeUnresolvedEvent | Event recording unsafe finalization, not a self-dependency | harness-domain-call-state-machine:uncertain |
| duraagent.harness.domain.OutcomeConfirmation | Explicit decision used by the confirmation path | harness-domain-model:confirmation |
| duraagent.harness.runtime.ModelInput | Fixed prepared input of a Model Call | harness-call-progress:model |
| duraagent.harness.runtime.ModelResponse | Unaccepted model report, including truncated output | harness-runtime-execution-recovery:model |
| duraagent.harness.runtime.AssignmentTerms | Arguments, expected result and deadline within an assignment | harness-call-progress:assignment |
| duraagent.harness.runtime.Continue | Policy permission and proposed contributions | harness-call-progress:policy |
| duraagent.harness.runtime.Reject | Policy rejection and proposed descriptive Events | harness-call-progress:reject |
| duraagent.harness.runtime.Wait | Proposed prerequisites, Events and child work | harness-call-progress:wait |
| duraagent.harness.runtime.ChildCallRequest | Child proposal plus parent-scoped call-site key | harness-domain-model:children |
| duraagent.harness.runtime.RunLeaseLostError | Report lost execution authority | harness-runtime-execution-recovery:lease |
| duraagent.harness.runtime.prepare_model_input | Select and validate fixed conversation or child input | harness-call-progress:model |
| duraagent.harness.runtime.create_runtime | Assemble Harness execution around injected infrastructure ports | harness-runtime-execution-recovery:admission |
| duraagent.harness.runtime.Runtime | Harness execution instance with host-supplied infrastructure ports | harness-runtime-execution-recovery:admission |
| duraagent.harness.runtime.SessionAlreadyExistsError | Strict creation did not create the requested Session | harness-runtime-execution-recovery:creation |
| duraagent.harness.runtime.AnswerRejectedError | Atomic admission rejected a proposed Answer | harness-runtime-execution-recovery:admission |
| duraagent.harness.runtime.create_runtime_for_profile | Apply Profile defaults only to new Sessions | harness-domain-model:profile |
| duraagent.harness.extensions.api.ExtensionSpec | Selected extension identity, version and configuration | harness-extensions-api-contracts:resolution |
| duraagent.harness.extensions.api.ExtensionRegistry | Validate and resolve explicitly registered factories | harness-extensions-api-contracts:resolution |
| duraagent.harness.extensions.api.Extension | Bundle supported contributions | harness-extensions-api-contracts:contributions |
| duraagent.harness.extensions.api.CallContributions | Ordered interception and wrapping contributions | harness-extensions-api-contracts:interception |
| duraagent.harness.extensions.api.BoundTool | Tool declaration with optional local execution | harness-extensions-api-contracts:contributions |
| duraagent.harness.extensions.api.ToolDefinition | Name, description and input contract within BoundTool | harness-extensions-api-contracts:contributions |
| duraagent.harness.extensions.api.InterceptorBinding | Hook, identity, version, phases and configuration within binding | harness-extensions-api-contracts:binding |
| duraagent.harness.extensions.api.SessionBinding | Required execution capabilities, not current Profile defaults | harness-extensions-api-contracts:binding |
| duraagent.harness.codec.encode_event | Serialize a proposed or accepted record without a storage envelope | harness-domain-model:events |
| duraagent.harness.codec.decode_event | Validate and reconstruct the serialized record | harness-domain-model:events |
| duraagent.harness.testing.MockModelProvider | Scripted provider exercising the real execution path | harness-runtime-execution-recovery:model |
| duraagent.services.testing.create_store | Select the real persistence adapter outside the Harness for its contract suite | harness-runtime-execution-recovery:finalize |
| duraagent.services.interfaces.server.create_app | Mount initialized Harness instances behind authenticated transports | services-protocol:routing |
| duraagent.services.protocol.RequestError | Expected Service request rejection, distinct from an execution outcome or internal fault | services-protocol:rest |
| duraagent.clients.cli.transport.HttpConnection | Client implementation of REST operations and live Event subscriptions | services-protocol:rest |
| duraagent.clients.cli.transport.ServiceError | Explicit transport failure, never a successful agent result | services-protocol:failure |

### Record and transition surface

All domain event types derive from `Event` and end in `Event`, including
`SessionCreatedEvent`, `ModelCallRequestEvent`, `ToolResultEvent`, `QuestionEvent`
and `AnswerEvent`. A Tool proposal, Tool receipt or Outcome confirmation is a
value object, not an Event, and does not receive this suffix.
Records use `session_id` and `event_id`; Call records additionally use `call_id`.
ToolReceipt's `assignment_id` references the ToolAssignmentEvent's `event_id`;
response terms do not introduce another assignment identity.
Call request identities remain fixed after acceptance. A root `ToolCallRequestEvent`
and its `ToolResultEvent` preserve `model_call_id` and `proposal_id`; the pair identifies
the originating suggestion. Records may allocate omitted fresh identities;
tests do not prescribe UUIDs, hashing or an ID storage format.

`Session.replay(history)` and `Session.accept(*events)` validate complete atomic
transitions. `next_request()` proposes work without accepting it. `Call.request`,
`result`, `children`, `dependencies`, `dependency_wait`, `blocked` and
`assignment`, `pending_assignment` are derived observations, not writable state. `tool_proposals()`
returns suggestions; `open_questions` and `required_questions` distinguish
recorded questions from active prerequisites. A `QuestionEvent.answer(kind, value)`
constructs an Answer preserving its reference and expected origin/context.
Origin identifies the Policy's answer contract, not the person answering;
matching identity is not itself an authorization decision.

`SessionChoices.tools` records an ordered selection of tool names. `None` uses
the bound catalog; an empty tuple selects no tools. Profile tool choices become
these initial Session choices, so changing a Profile cannot change an existing
Session's prepared tool catalog.

`Session.accept_receipt(receipt)` validates a definitive Tool receipt and creates
the corresponding ToolResultEvent; a receipt cannot be passed as an Event to `accept`.
The Harness runtime stages receipts first, applies after Policy, and atomically
accepts all resulting Events. `Session.confirm(OutcomeConfirmation(...))` is the
separate domain transition; `Runtime.confirm_outcome(...)` additionally validates
durable evidence and execution authority. Ordinary final-result acceptance
cannot bypass a blocked Call. Replaying a recorded confirmation does not ask
for authorization or execute work again.

`OutcomeUnresolvedEvent` records a reason and, when available, definitive evidence.
It has no prerequisite list. `PrerequisitesRequiredEvent` names genuine incomplete
prerequisites. Neither type is a new entity or independent state machine.
ModelResponse and ToolReceipt have no authority to become Final results merely
by being constructed. After interception receives the staged report, not a
committed result record.

Before interceptors and tool consumers may return `Wait` with proposed
`ChildCallRequest` values. Consumers receive `context.request`, `assignment`,
`parent` and completed `children`; model invocation/interception also receives
`model_input`. `context.event(...)` proposes a ContributedEvent;
`context.question(...)` proposes a QuestionEvent. Results of those factories carry
the current origin, not permission to commit. After interception accepts only
descriptive ContributedEvents. Declared configurations and tool arguments may be
plain typed dataclasses; no validation framework is prescribed.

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
History entries expose `event`. Admission returns `created` and `item`, which
may still be an uncommitted report. Receipt time comes from the injected clock.
For local effects, the ledger records that clock's durable report time; recovering
the report later does not change it. External consumer timestamps have no authority.
History and effect ports share execution authority and the authoritative clock.
They also share the atomic receipt-consistency boundary: commitment and claims
must reject a stale read miss when a receipt has already been accepted. The
adapter signals this retryable condition with `ReceiptPendingError`; Runtime
reselects evidence without treating the condition as a definitive result.
An explicit consumer wait permits one subsequent claim; an interruption after
that resumed claim requires confirmation, not reuse of the earlier wait.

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
| Harness domain | Session aggregate root, owned Call entities, events, value objects, repository contract and pure model-input selection |
| Harness runtime | Complete agent execution, Policy sequencing, recovery, storage/effect/model ports and coherent inspection |
| Harness extensions | Capability declaration, validation and composition, not a transport plugin mechanism |
| Harness record codec | Lossless durable record encoding; not a Service wire envelope or an execution engine |
| Service application | Use cases delegating to Harness execution, request rejections and detached read projections |
| Service interfaces | RESTful + WebSocket adapters and routing |
| Service protocol | Independently installable transport contracts, schemas and detached result types |
| Service composition | Harness hosting, adapter selection and process lifecycle |
| External infrastructure adapters | SQLite and Copilot/LiteLLM or other implementations of Harness ports; their distribution is not prescribed |
| Clients | CLI, web, desktop and other protocol consumers, with presentation and connection management |
| Test composition | Real infrastructure selection plus deterministic providers/clocks, outside the Harness's production dependency boundary |

Domain-owned binding values and assignment terms contain no executable callbacks.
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
| `duraagent.harness.extensions.arithmetic` | Independently packaged concrete tools and approval policy | Approval scenarios and isolated plugin installation |
| Creation, Answer admission and coherent inspection | Harness guarantees, not transport-specific business rules | RUN-008, RUN-001 and RUN-009 plus real SQLite race tests |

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
single-completion provider; it does not own tools, confirmation or continuation.

## Service protocol

The v1 baseline uses REST for commands/queries and WebSocket for newly committed
Events. It does not expose a second agent engine, arbitrary remote method
invocation, token streaming, automatic execution scheduling or cancellation commands.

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
| `POST /{session_id}/continuations` | `{}` | 200, Harness advancement without new input |
| `POST /{session_id}/questions/{question_id}/answers` | `value` | 200, Answer admission and advancement |
| `POST /{session_id}/calls/{call_id}/confirmations` | `outcome`, `result` | 200, confirmation and advancement |

Expected rejections use `{"error":{"code":...,"message":...}}`: invalid request
400, missing Runtime/Session 404, and state/binding/execution conflicts 409.
Authentication uses 401. HTTP 200 MUST NOT imply a successful Final result:
`pending`, `waiting`, `unresolved` and `failed` are valid response states.
An `input_id` retries the same admission without replacing its first payload.
Clients MUST NOT automatically retry mutations, especially Answers/confirmations.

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

Each diagram relationship, lifecycle transition and execution/recovery branch
MUST belong to a named contract region. PlantUML comments delimit a region with
`' @contract name REQUIREMENT-ID ...` and `' @contract-end`. Scenarios link to it
with `@pytest.mark.diagram("filename:name")`, without the `.puml` suffix.
References MUST resolve in both directions and cover the region's requirements.
These annotations do not generate diagrams, prose or behavioral assertions.
Comment annotations MUST NOT match an editor's diagram start/end patterns.
The VS Code PlantUML extension scans raw lines, including comments, for
`@start` or `@end` followed by a word. Only the real diagram delimiters may match;
the contract terminator uses the `@contract-end` spelling to preserve the full preview.
Extension diagrams declare `' @boundary extension` and use the separate
Harness extension interface vocabulary. Their interfaces use `mechanism` scenario
markers; they MUST NOT be added to the domain `terms` vocabulary merely to pass
cross-checking. Architecture diagrams declare `' @boundary architecture`, use
the architecture vocabulary and `architecture` scenario markers, and may model
packages, components and interfaces. All three vocabularies remain distinct.
The same reference, requirement-coverage and no-bypass checks apply to each.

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
then restores through a new process and the actual SQLite adapter. It also checks
competing live owners and explicit confirmation of an unrecorded effect.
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
tools/plantuml.py cli -- -checkonly docs/specs/*.puml
tools/plantuml.py render --format svg -o rendered 'docs/specs/*.puml'
```

Use `tools/plantuml.py --help` or `tools/plantuml.py render --help` for options.

The render command writes SVG files under `docs/specs/rendered/`; these are local
previews, not specification sources. The architecture overview separates Python
namespaces from independently installed distributions: in particular, the
Service-owned public protocol is a separate wheel, not part of the host wheel.
Its ownership layers read from top to bottom: Clients, Service, then Harness.
Hidden layout links constrain placement only; they do not declare dependencies.
The Call state machine reads left to right, keeping prerequisite wait/resume loops
beside their owning states. Reduce crossings without removing transitions or
associations, and keep relationship labels clear of other lines.
