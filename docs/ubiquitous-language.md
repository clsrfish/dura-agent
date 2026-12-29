# dura-agent Architecture & Ubiquitous Language

This document defines the shared domain vocabulary and architectural boundaries
for `dura-agent`. Executable behavioral specifications live in the
[test suites](../tests/README.md) (Spec-as-Code) and are the single source of
truth for concrete behavior.

The product has three boundaries:

1. **Harness** (`duraagent.harness`): complete, infrastructure-independent agent
   execution engine (domain model, execution loop, interceptors, extension
   composition, durable continuation, and recovery) operating through abstract
   infrastructure ports.
2. **Service** (`duraagent.services`): hosts Harness instances, composes
   infrastructure adapters, and exposes the RESTful + WebSocket API. It
   delegates agent semantics to the Harness.
3. **Clients** (`duraagent.clients`): CLI, local Web UI, or other consumers
   using the Service contract—never Harness internals or infrastructure ports.

## Architecture diagrams

Structural and interaction diagrams under `docs/specs/` illustrate ownership and
high-level flows:

| View | Diagram |
| --- | --- |
| Logical architecture | [layers.component.puml](specs/architecture/layers.component.puml) |
| Package composition | [packages.component.puml](specs/architecture/packages.component.puml) |
| Domain entities & records | [model.class.puml](specs/harness/domain/model.class.puml), [records.class.puml](specs/harness/domain/records.class.puml) |
| Call state & Session progression | [call.state.puml](specs/harness/domain/call.state.puml), [session-progress.activity.puml](specs/harness/domain/session-progress.activity.puml), [derivation.sequence.puml](specs/harness/domain/derivation.sequence.puml) |
| Execution & recovery | [contracts.class.puml](specs/harness/execution/contracts.class.puml), [session-execution.activity.puml](specs/harness/execution/session-execution.activity.puml), [call-execution.activity.puml](specs/harness/execution/call-execution.activity.puml), [result-commit.sequence.puml](specs/harness/execution/result-commit.sequence.puml), [execution-recovery.activity.puml](specs/harness/execution/execution-recovery.activity.puml) |
| Runtime access & activation | [session-access.sequence.puml](specs/harness/runtime/session-access.sequence.puml), [session-activation.sequence.puml](specs/harness/runtime/session-activation.sequence.puml) |
| Extensions | [contracts.class.puml](specs/harness/extensions/contracts.class.puml), [composition.activity.puml](specs/harness/extensions/composition.activity.puml) |
| Builtin extensions | [tool-approval.sequence.puml](specs/extensions/builtin/tool-approval.sequence.puml), [telemetry.sequence.puml](specs/extensions/builtin/telemetry.sequence.puml), [skills.sequence.puml](specs/extensions/builtin/skills.sequence.puml), [compaction.sequence.puml](specs/extensions/builtin/compaction.sequence.puml) |
| Service & Web client | [session-interaction.sequence.puml](specs/services/protocol/session-interaction.sequence.puml), [browse.sequence.puml](specs/clients/web/browse.sequence.puml) |

## Architecture vocabulary

These terms define software boundaries and package ownership across the shared
PEP 420 `duraagent` namespace. Package-level dependency directions are enforced
by `tests/unittests/duraagent-workspace/test_dependencies.py`.

| Term | Definition and boundary |
| --- | --- |
| Harness | `duraagent.harness`: complete agent implementation (domain, execution, interceptors, extension composition, recovery) operating through abstract infrastructure ports. Usable embedded without a Service or Client. |
| Runtime | The Harness running environment and Session coordinator: supplies bound capabilities and ports, manages execution authority and residency, and delegates Session execution. |
| Infrastructure port | A Harness-owned abstract contract for model invocation, storage, execution evidence, or other external capabilities. |
| Session repository | Domain-owned persistence contract for atomic Session creation and ordered committed history. Execution-specific transactions extend it through Runtime ports. |
| Infrastructure adapter | A concrete implementation of a Harness port (for example SQLite storage), composed outside the Harness by the Service or an embedding host. |
| Service | `duraagent.services`: hosts Harness instances, composes adapters, and owns the RESTful + WebSocket transport boundary. |
| Service interfaces | `duraagent.services.interfaces`: HTTP/WebSocket endpoint definitions translating transport envelopes through Service application use cases, without composing dependencies or managing Runtime lifetimes. |
| Service application | `duraagent.services.application`: transport-independent use cases invoking Harness capabilities and producing Service protocol contracts. |
| Service bootstrap | `duraagent.services.bootstrap`: composition root assembling infrastructure, application use cases, endpoints, and Runtime lifetimes. |
| Service protocol | `duraagent-services-protocol`: transport-independent Service input, output, and error types, with no HTTP/WebSocket codecs, wire schemas, or client abstractions. |
| Client | CLI, web, or other presentation/integration consumers using Service contracts rather than Harness objects or infrastructure ports. |
| Client connection | A Client's transport relationship with a Service; distinct from a domain Session, Call, or execution lease. |
| Concrete extension | An independently distributed implementation of Harness extension contracts (such as a model provider), selected explicitly by the host. |
| Builtin extension | `duraagent-harness-extensions-builtin`: inquiry tools, tool approval, telemetry, skills, and context compaction built solely on public Harness contracts. |

### Architectural boundary rules

- **Complete Harness, abstract infrastructure**: Domain has no dependency on
  Runtime, extension composition, codecs, or async execution machinery. Port
  contracts live in Harness; concrete adapters live outside.
- **Service ownership and delegation**: Service depends inward on Harness and
  never imports concrete Clients or concrete model-provider SDKs.
- **Clients use Service contracts**: Clients depend on `duraagent-services-protocol`,
  not Harness internals or Service internals.
- **Independent distributions**: Each workspace member builds into an
  independently installable wheel under native PEP 420 namespace packages.
  Installing Harness does not install Service, Clients, or concrete extensions.
- **Builtin capabilities are ordinary extensions**: Removing builtin leaves
  ordinary model/tool execution and derivation intact.

## Ubiquitous language

These terms describe the problem domain. Implementation classes, storage schemas,
and transport envelopes map to these concepts without redefining them.

| Term | Definition and boundary |
| --- | --- |
| Profile | Reusable instructions and choices of model and available tools. Describes how a Session should work; not an ongoing interaction. |
| Session | The sole event-sourced aggregate root owning a continuing interaction, its Agent Inbox, fixed agreements, complete facts, and current work. |
| Agent Inbox | The Session-owned receiving boundary for all inputs addressed to that Session. Every Session owns exactly one; receipt is distinct from processing and Call completion. |
| Event | An immutable, identified Session fact. Only committed Events have durable authority. |
| Input event | An Event recording admitted user input, an execution report, or an external notification. |
| Current work | The Calls and relationships of the unfinished processing segment, derived from Session facts. |
| Quiescence | All work in the current segment is settled, with no pending input, unmaterialized tool suggestions, or required continuation. |
| Call attempt failure | A known invocation failure under an existing Call identity, retained visibly even when the Call can be retried. |
| Retry arrangement | A durable decision to retry the same Call no earlier than a recorded time. |
| Call | Collective term for Model Call or Tool Call: requested work owned by a Session with fixed intent and at most one Final result. |
| Call request | An Event establishing a Call and fixing its intent. |
| Model Call | A Call asking a model to respond; its response may include Model tool calls. |
| Model tool call | A model's suggestion to invoke a tool with specific arguments; accepting it establishes a distinct Tool Call preserving its origin. |
| Model response metadata | Provider-reported response identity, model name, and token usage retained with a model report and Final result. |
| Tool Call | A Call asking a tool to perform an action. |
| Call start | The Event beginning execution of an established Call under its stable Call identity (and fixing result schema and deadline for Tools). |
| Tool response | An executor's reported outcome for a Tool Call, validated before establishing a Final result. |
| Call status | Accepted progress position: before execution, executing, or completed (requiring a Final result). |
| Derivation | A new Call's immutable provenance (source Call, source status, bound processing point, local key) expressing result routing rather than nested ownership. |
| Waiting for derived calls | A Call cannot cross its current processing position while work derived there is unfinished. |
| Final result | The accepted success value or failure reason completing exactly one Call; immutable once committed. |

## Ownership and model boundaries

- **Sole aggregate root**: `Session` is the sole aggregate root. Its complete
  ordered Event stream is the authority for one interaction. Calls have no
  independent repository.
- **Shared Call lifecycle**: Both Model and Tool Calls follow
  **Call request -> Call start -> Final result** (a rejected request may
  complete without starting).
- **Session-owned Agent Inbox**: Unifies user input, explicit resume, execution
  reports, and external notifications as facts in Session history. Queue
  storage, processing dispositions, and activation—including debounce batching
  and tiered wake policies (`immediate`, `batch`, `passive`)—are
  Runtime/infrastructure implementations that never delay durable admission.
- **Multiple projections, single history**: Aggregate state, client timelines,
  and `ModelContext` are projections over the same committed Event stream.
  Neither current-work retirement nor compaction deletes history.
- **Transport vs. domain**: A Session is not an HTTP/WebSocket connection, a Call
  is not an HTTP request, and a Service request rejection is distinct from a
  failed Model or Tool Call.
