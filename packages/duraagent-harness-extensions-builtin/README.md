# Builtin Harness extension

`duraagent-harness-extensions-builtin` supplies the external `inquire` tool and
opt-in approval for selected tools:

```python
from duraagent.harness.extensions.builtin import builtin

extension = builtin(require_approval=("delete",))
```

Add the returned extension alongside your other extensions when creating a
Runtime. `builtin()` exposes inquiry without requiring approval for any tool.
For global and Session-scoped settings, use the registered typed factory instead:

```python
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin import register
from duraagent.harness.runtime import create_runtime

registry = ExtensionRegistry()
register(registry)
runtime = create_runtime(
    store=store,
    tool_executions=tool_executions,
    extensions=other_extensions,
    extension_registry=registry,
    extension_specs=(
        ExtensionSpec(id="builtin", version="1", config={"require_approval": ["delete"]}),
    ),
)
await runtime.initialize()
await runtime.create_session(session_id="guarded")
await runtime.create_session(
    session_id="unguarded",
    extension_config={"builtin": {"require_approval": []}},
)
```

`other_extensions` includes any model-provider and tool contributions required by
the host; providers are not a separate Runtime parameter. Choose a canonical
model through the Runtime's default Session configuration or explicit creation choices.

`BuiltinConfig` declares `require_approval: list[str]`, defaulting to `[]`.
Names must be nonblank and unique, and must not include `inquire`. A Session
override replaces the entire list; omission inherits the global list. Unknown
fields or non-string names are rejected before creation. Saved settings, not new
global defaults, determine approval when the Session is restored.

The Service selects this registration with
`--extension duraagent.harness.extensions.builtin:register`.
Its global JSON file uses `{"extensions":{"builtin":{"require_approval":["delete"]}}}`.
CLI creation uses `--extension-config '{"builtin":{"require_approval":[]}}'`.
See the [configuration guide](../../docs/cli.md#global-and-session-configuration)
for all scopes and entrypoints. These are behavior settings, not credentials.

The host executes `inquire`: display its `prompt`, collect an answer, and submit
an ordinary tool result with its `session_id` and `call_id`.
Successful inquiry results have the JSON shape `{"answer": ...}`.
The answer may be any JSON value for general inquiries.

Approval derives an ordinary inquiry from the original tool's before processing
point. It waits without starting the original tool, then re-enters interception
processing after the inquiry completes. Only the boolean `true` permits
execution; `false`, a non-boolean answer, or a failed inquiry rejects the
original tool. Approved work continues through remaining before interceptors.

The stable derivation key preserves the inquiry across retries and restart.
Approval results remain local to the approval processing point; model-proposed
inquiries return their results to the conversation normally. Configuring
`require_approval=("inquire",)` raises `ValueError` to prevent recursive approval.
The selected names are recorded in the extension and interceptor bindings.

The [specification](../../docs/specs/ubiquitous-language.md#ext-007--inquiry-based-tool-approval)
defines approval behavior; this package implements it through public Harness contracts.

## Agent Skills

The separately registered, required `builtin.skills` bundle supplies
`load_skill(name)` and `read_skill_resource(name, path)`. It uses the
[Agent Skills format](https://agentskills.io/specification) and the dedicated
activation-tool integration described in the
[client guide](https://agentskills.io/client-implementation/adding-skills-support).
The YAML parser dependency belongs to this wheel, not Harness or Services.

Create an explicit collection containing only skill directories:

```text
/absolute/path/skill-collection/
  local-analysis/
    SKILL.md
    references/
      procedure.md
    scripts/
      inspect.py
```

An original minimal `SKILL.md` could be:

```markdown
---
name: local-analysis
description: Inspect local analysis notes and explain their conclusions.
metadata:
  revision: "1"
---
Read references/procedure.md when the task needs detailed analysis steps.
Explain the evidence and any missing information.
```

Files are never created or modified by the extension. Do not configure a whole
repository or home directory: every immediate child must be a skill directory
with `SKILL.md`. Hidden files and directories are not silently ignored.
No implicit HOME, `.claude`, repository or third-party client scan occurs.

Select the registration explicitly alongside your provider and, if needed,
inquiry/approval:

```bash
dura-agent-service --runtime "main=/absolute/path/store" \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  --extension duraagent.harness.extensions.builtin.skills:register \
  --config /absolute/path/config.json serve
```

```json
{
  "extensions": {
    "builtin.skills": {
      "roots": ["/absolute/path/skill-collection"],
      "selected": null
    },
    "builtin": {
      "require_approval": ["load_skill", "read_skill_resource"]
    }
  }
}
```

`SkillsConfig` has only `roots: list[str] = []` and
`selected: list[str] | None = None`. Null selects all discovered names, `[]`
selects none, and a nonempty list selects those names. Unknown fields, wrong
types, unavailable selected names, duplicate roots and duplicate canonical names
fail explicitly. Lists replace across scopes; omission inherits global values.
Relative roots become absolute when accepted, using the Service/embedding process
working directory, not the client's. `~` is not expanded. Prefer absolute paths
in global files and client overrides.

```bash
dura-agent create local --model "$MODEL" \
  --tools '["load_skill","read_skill_resource","inquire"]' \
  --extension-config '{"builtin.skills":{"selected":["local-analysis"]}}'
```

For a different Session collection, replace both `roots` and `selected` as needed.
The Web creation JSON accepts the same `extension_config` mapping. Explicit
Session tool choices remain authoritative: excluded tools cannot execute. Include
`inquire` when requiring approval. Approval derives a normal inquiry and waits;
neither skill instructions nor allowed-tools metadata can approve that inquiry.

Embedding uses the same registry:

```python
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.skills import register

registry = ExtensionRegistry()
register(registry)
declaration = ExtensionSpec(
    id="builtin.skills",
    version="1",
    config={"roots": ["/absolute/path/skill-collection"], "selected": ["local-analysis"]},
)
# Pass registry and (declaration,) as extension_registry and extension_specs.
```

Direct fixed-capability embedding can use `skills(SkillsConfig(roots=[...]))`.
Registered composition is the path for scoped settings and pre-admission source
validation; direct fixed bundles still recheck sources before model/local-tool
invocation and inside each skill handler.

### Disclosure and permissions

The model initially sees only names/descriptions in `load_skill`'s description,
plus brief use and safety guidance. Neither Profile nor system prompt is changed.
`load_skill` returns `name`, `description`, full Markdown `instructions`, supplied
standard optional metadata, and `resources`: relative `path`, `bytes`, and
`format` (`utf-8` or `binary`) for each resource file. The next model input contains
that normal durable tool result. It does not contain the resource text yet.

`read_skill_resource` returns `{"name": "...", "path": "...", "text": "..."}`.
The path is relative to that skill directory, with no absolute paths, `..`, `.`,
empty components or backslashes. Only complete bounded UTF-8 text is supported;
invalid UTF-8 and binary control content are explicit unsupported errors, not
lossy decoding or multimodal processing. Binary files can appear in metadata.
Scripts are readable data only: no execution, imports or subprocesses, and no
general shell runner is installed. `allowed-tools` is preserved information, not
an authority grant or an instruction to change Session choices.

Ordinary tool results enter durable history and subsequent model context.
Telemetry exports no body/resource bytes by default. With explicit content
capture, real skill read results and later model input may be exported; this does
not represent script execution.

### Validation, source binding and limits

Frontmatter is strictly parsed YAML between `---` lines. Name and description
must be strings; name is stripped and NFKC-normalized, uses 1-64 lowercase Unicode
alphanumeric/hyphen characters, has no leading/trailing or consecutive hyphens,
and matches the NFKC directory name. Description must be nonblank and at most
1024 characters in its complete parsed value, including whitespace and block
scalar trailing newlines; valid display text is trimmed only afterward.
Standard `license`, `compatibility`, `metadata` and `allowed-tools`
are preserved as typed data. Compatibility must be nonblank and at most 500
characters; metadata maps strings to strings. Unknown fields, duplicate keys,
wrong types, aliases/anchors, tags, merges, sequences and malformed YAML are
rejected, never repaired. Decoded strings must encode as strict UTF-8, including
metadata keys/values: YAML-escaped surrogates are rejected even in an ASCII file.
Valid Unicode and non-BMP characters are preserved. Recommended
500-line/5000-token lengths are not hard format restrictions.

Only POSIX hosts with descriptor-relative access are supported. Every path
component is opened without following symlinks, including collection ancestors;
use actual paths rather than aliases such as `/tmp` on hosts where it is a
symlink. All symlinks and nonregular files are rejected. Opened file identity is
compared before reading, and file/directory identity and version are rechecked
afterward. Replacements cannot redirect a validated read.

Every pass, including discovery before model execution, has these inclusive limits:

| Limit | Value |
| --- | --- |
| Explicit roots | 16 |
| Skill directories | 128 |
| Total entries | 4096, including skill directories and every nested file/directory |
| Relative entry depth | 8 components from the skill directory |
| Single file | 1 MiB |
| Total file bytes | 16 MiB across all roots |
| YAML structure | 4096 parse events; at most two mapping levels |

All configured skills, including unselected ones, are validated and counted.
Excess size, missing sources and unsafe/invalid entries are errors: nothing is
silently skipped or truncated. Fingerprinting reads files during discovery;
progressive disclosure restricts model context, not disk access.

The existing ToolDefinition binding records one deterministic content/provenance
fingerprint. Selected document/resource bytes, entries, collection paths and
filesystem identity/ownership/mode are pinned; effective settings remain only
in the existing extension requirement. No complete file snapshot or second
durable registry is stored. Unchanged files survive restart, including a changed
process working directory. Replacing a file with identical bytes is conservatively
incompatible because its provenance changed. New Sessions may adopt changed valid
sources. Existing Sessions reject changed/unavailable sources before admission or
effects, including changes after composition; inspection/history remain readable.
Completed/staged results are reused through ordinary recovery, not loaded again.
Keep accepted source trees in place for existing Sessions; create a new Session
to use a revised tree.

Bad new configuration is `invalid_request`/400. Incompatible saved sources are
`binding_mismatch`/409. Actual extension factory implementation failures are not
misreported as client configuration failures.

## Optional OpenTelemetry

This wheel also owns the OpenTelemetry SDK and OTLP protobuf/HTTP dependencies.
The separate `builtin.telemetry` extension observes execution; selecting inquiry
does not select telemetry. Its factory creates no SDK providers, clients or
threads. Telemetry is disabled by default, including when OTLP environment
variables are present. Neither Harness, Services nor client wheels depend on
OpenTelemetry.

After [building/installing the builtin wheel](../../README.md#set-up-locally),
select the ordinary registration alongside the host's provider/tools:

```bash
dura-agent-service --runtime "main=/absolute/path/store" \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  --extension duraagent.harness.extensions.builtin.telemetry:register \
  --config /absolute/path/config.json serve
```

The existing Service API token and provider credentials are still host-side.
For console output, a configuration file can contain:

```json
{
  "extensions": {
    "builtin.telemetry": {
      "enabled": true,
      "traces": true,
      "logs": true,
      "exporter": "console",
      "service_name": "duraagent",
      "capture_content": "NO_CONTENT",
      "export_timeout": 2.0
    }
  }
}
```

`TelemetryConfig` uses these defaults except `enabled=false`. `exporter` accepts
`console` or `otlp_http`; the service name must be nonblank and the export timeout
must be finite, greater than zero and at most 30 seconds. Unknown keys and invalid
types are rejected. Console output goes to **stderr**, never machine-readable
CLI stdout. Setting both signals false allocates no SDK resources.

Per-Session settings use the same typed resolution as other extensions:

```bash
dura-agent create private --model "$MODEL" \
  --extension-config '{"builtin.telemetry":{"enabled":false}}'
dura-agent create diagnose --model "$MODEL" \
  --extension-config '{"builtin.telemetry":{"capture_content":"SPAN_AND_EVENT"}}'
```

Accepted settings are retained across restart, not hot-reloaded from new globals.
This observer is nonbinding: removing it or adding it to an existing Session does
not invalidate execution. Required provider/tool/inquiry/approval bindings retain
their normal checks. Direct embedding uses `telemetry(TelemetryConfig(...))`;
scoped embedding registers `telemetry.register` in the shared `ExtensionRegistry`
and supplies its declaration through `extension_specs`.

### Local OTLP/HTTP collector

Set `exporter` to `otlp_http` in the file above. Collector configuration belongs
only in the **trusted host environment**, never in `--config`, client overrides
or Session history:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT='http://127.0.0.1:4318'
```

The base endpoint receives `/v1/traces` and `/v1/logs`. Per-signal
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`
override it with complete URLs. With no endpoint, explicitly enabled OTLP uses
`http://localhost:4318`. Provision `OTEL_EXPORTER_OTLP_HEADERS` through the host's
secret manager when authorization is needed; per-signal `..._TRACES_HEADERS` and
`..._LOGS_HEADERS` override the base headers. Values use percent encoding and
entries use comma-separated `name=value`. Userinfo/query/fragment in URLs,
newline-bearing header values, overriding transport headers and redirects are
rejected. These values and collector error bodies are not included in diagnostics.

This implementation uses SDK providers, span/log processors, bounded in-memory
exporters and the official OTLP protobuf encoders. Its asynchronous HTTP transport
keeps collector waits cancellable rather than starting a synchronous exporter
thread. A run owns its providers; an admission outside a run owns a short log
scope. Completion closes spans, flushes/shuts down providers and exports buffered
records. There are no process-global providers, added root handlers or active spans
retained across restarts.
Ownership uses the Harness's read-only `current_observation_context()`: each
Runtime has a separate process-local token, even when Session IDs, settings and
Extension objects are shared. Only an open scope with the same Runtime owner and
Session can be reused. A nested admission into another Runtime uses its own
settings and has no fabricated parent span. The owner token is not persisted or
exported. Authoritative Session creation is observed once; duplicate creation and
inspection/restoration do not resend it.

Each signal holds at most 2,048 records per scope. Overflow is diagnosed and drops
new batches. Each encoded signal is limited to 8 MiB, including actual UTF-8 bytes
and record separators for console output. Oversized console signals are diagnosed
and dropped in full before writing; records are never truncated to fit. Traces
and logs have separate budgets. Each collector reply is limited to 64 KiB.
The export timeout covers queueing for the shared event-loop export gate
and both HTTP requests. Failed/partial exports are diagnosed without retrying or
changing business results. Shutdown attempts bounded delivery; cancellation may
interrupt delivery. Console writes are synchronous. Telemetry is best-effort:
durable Session history, not successful export, is the source of execution facts.

### GenAI subset and content capture

The mapping follows the **Development**, not stable, conventions at
[`e6658f14c9d9ea0760825f029cb82e7673f48fab`](https://github.com/open-telemetry/semantic-conventions-genai/tree/e6658f14c9d9ea0760825f029cb82e7673f48fab):
[client inference](https://github.com/open-telemetry/semantic-conventions-genai/blob/e6658f14c9d9ea0760825f029cb82e7673f48fab/docs/gen-ai/client-inference.md),
[execute tool](https://github.com/open-telemetry/semantic-conventions-genai/blob/e6658f14c9d9ea0760825f029cb82e7673f48fab/docs/gen-ai/execute-tool.md),
[agent spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/e6658f14c9d9ea0760825f029cb82e7673f48fab/docs/gen-ai/gen-ai-agent-spans.md)
and [content capture](https://github.com/open-telemetry/semantic-conventions-genai/blob/e6658f14c9d9ea0760825f029cb82e7673f48fab/docs/gen-ai/gen-ai-spans.md).
No schema URL is declared because upstream has not defined one.
Rejected nondefinitive model responses still retain actual response metadata,
token totals and stop reason in failed durable results and invocation telemetry.
They remain failures: partial content and tool proposals are not accepted,
executed or exported, including with content capture enabled. An actual `length`
finish reason is not replaced by `error`.

| Signal | Meaning |
| --- | --- |
| INTERNAL `invoke_agent` | One actual leased run; a new root on every retry/resume. |
| CLIENT `chat {model}` | One actual Provider invocation, parented to that run; no span for wrapper short-circuits or Await. |
| INTERNAL `execute_tool {name}` | Actual local handler consumption; external inquiry waits are facts, not local effects. |
| DEBUG `gen_ai.client.inference.operation.details` | Model invocation LogRecord correlated with its model span. |
| DEBUG `duraagent.tool.invocation.details` | Custom tool detail LogRecord correlated with its tool span. |
| `duraagent.event.committed` | New committed event identity/type and safe outcome/retry/wait/turn-limit fields; current run context when available. |
| `duraagent.run.failed` | Run failure/cancellation category, without exception text. |

`gen_ai.provider.name` is the adapter type, not vendor or configured instance ID.
`gen_ai.request.model` is the selected decoded model. Response ID/model/token
totals are exported only when actually reported; absence is not zero, and the
requested model never substitutes for the response model. `gen_ai.tool.call.id`
is a provider/model-generated ID only. Runtime Session/Call/event/run IDs, source
Call/point, provider instance and vendor remain distinct `duraagent.*` attributes.
Concurrent Sessions have separate contexts. Derived work identifies its source
without inventing an active parent invocation; inspect/replay emits nothing.
Logs-only runs, failed run-span initialization and out-of-run admission do not
borrow an embedding caller's unrelated span; the caller's context is restored.
Successful spans keep UNSET status; failures use ERROR and bounded categories
or exception class names. Cancellation is marked without recording exception
messages, stack traces or an invented success.

| `capture_content` | Model/tool content on spans | Model/tool content on detail logs |
| --- | --- | --- |
| `NO_CONTENT` (default) | No | No |
| `SPAN_ONLY` | Yes | No |
| `EVENT_ONLY` | No | Yes |
| `SPAN_AND_EVENT` | Yes | Yes |

Opt-in exports structured AnyValue system instructions and messages from the
prepared Harness input, successful model output and tool arguments/results.
This is not a raw provider transcript. Failed model/tool error text is excluded
even with opt-in. Tool definitions/descriptions, arbitrary event payloads and
configuration are never copied. Object tool results use
`gen_ai.tool.call.result`; scalar/array/null results use `duraagent.tool.result`
because the referenced standard schema requires an object. The custom tool
detail event uses those same attributes.

**Opt-in content may contain secrets or personal data supplied in prompts or
tools. There is no arbitrary-secret redaction guarantee.** Keep capture off
unless your collector, access controls and data policy permit it. Provider,
Service and collector credentials are not content sources and are never read
into Session configuration/history. Metrics, streaming, evaluations, upload
hooks and skills are outside this subset.
