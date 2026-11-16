# Service and clients

`dura-agent-service` hosts Harness instances behind REST and WebSocket.
`dura-agent` is the separate network client; installing it does not install the
Harness or host. Both use `duraagent-services-protocol`, which defines Service
input/output data and expected errors, independently of transports and clients.

The [root quickstart](../README.md) provides source and clean local-wheel
installation paths plus a first browser/CLI session, without assuming a PyPI
release. The [specification](specs/ubiquitous-language.md) defines behavioral and
wire contracts;
[package composition](specs/architecture/packages.component.puml) shows dependencies.

Service endpoint definitions live in `duraagent.services.interfaces` and delegate
to `duraagent.services.application` use cases. `duraagent.services.bootstrap` owns
dependency composition, the HTTP Application and Runtime startup/shutdown.
Embedded hosts use `duraagent.services.bootstrap.create_app` to mount initialized
Runtime instances.

## Workspace and independent packages

The root project is development-only and is not published. Each directory under
`packages/` has a hyphenated project/distribution name, its own `pyproject.toml`
and version, and a `src/duraagent/...` import tree:

| Workspace member | Python package |
| --- | --- |
| `duraagent-harness` | `duraagent.harness` |
| `duraagent-services-protocol` | `duraagent.services.protocol` |
| `duraagent-services` | `duraagent.services` application, interfaces and infrastructure |
| `duraagent-clients-cli` | `duraagent.clients.cli` |
| `duraagent-clients-web` | `duraagent.clients.web` (local browser) |
| `duraagent-harness-extensions-builtin` | `duraagent.harness.extensions.builtin` |
| `duraagent-harness-extensions-github-copilot` | `duraagent.harness.extensions.github_copilot` |

`uv sync --locked` installs the development group and workspace members as editable
packages. Workspace source mappings resolve local development dependencies; the
published wheels declare ordinary version constraints, not local paths.

```bash
uv build --all-packages
uv build --package duraagent-harness
uv build --package duraagent-harness-extensions-builtin
```

Wheels and source distributions are written to `dist/`; building does not publish.
Install selected wheels into a separate environment using `pip install --find-links
dist PACKAGE_NAME`, or the equivalent `uv pip install` command. The CLI needs only
the protocol distribution and its transport dependencies. The Service has no
mandatory provider dependency. Install `duraagent-harness-extensions-github-copilot`
separately for the Copilot adapter, its HTTP/LiteLLM dependencies and login command.
Install `duraagent-harness-extensions-builtin` for inquiry/approval, separately
selected Agent Skills and the OpenTelemetry observer; only that wheel owns the
YAML parser, OTel SDK and OTLP encoding/HTTP dependencies.

The Web distribution includes a local host and browser assets; it depends only
on aiohttp and consumes the public Service JSON resources without installing the
Harness, Service implementation or CLI.
For embedding, compose your tool extensions with `builtin(require_approval=("tool_name",))`
to require approval; `builtin()` alone provides inquiry.
If Session tool choices are explicit, include `inquire` as well as approved
tools. See the [builtin guide](../packages/duraagent-harness-extensions-builtin/README.md)
for its configuration and host interaction.
The addition tool used by repository examples and integration tests lives in
`examples/arithmetic.py`; it is not an independently distributed package.

Check independent installation, the isolated Harness contracts and extension removal:

```bash
uv run --no-sync pytest tests/system/duraagent-workspace/test_distribution.py
```

## Start the Service

```bash
uv sync --locked
uv run dura-agent-github-copilot login
```

Login runs on the host synchronously, saves GitHub Copilot credentials through LiteLLM
and does not invoke a model. Query the available models after starting the Service.
Execution may consume your subscription allowance.
LiteLLM stores credentials in `~/.config/litellm/github_copilot` by default;
`GITHUB_COPILOT_TOKEN_DIR` can select another directory outside the repository.
Login in another Copilot application does not replace this login.

Set the same `DURA_AGENT_TOKEN` in the Service and Client environments. Generate a
random secret of at least 32 characters and keep it out of source control, URLs
and logs. For example, in a shell whose environment will be shared with clients:

```bash
export DURA_AGENT_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run dura-agent-service \
  --runtime "main=$HOME/.local/share/dura-agent/main" \
  --runtime "research=$HOME/.local/share/dura-agent/research" \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  serve
```

The Service listens on `127.0.0.1:8765`; `--port` changes its port.
The registered Copilot extension contributes a `github-copilot` provider instance
by default. Configure its typed `instances` list to select stable IDs and timeouts.
Use distinct IDs for independent configurations and keep IDs unchanged across
restarts. IDs are namespaces, not credential or account selectors: all Copilot
instances in this single-user process use the SDK credentials selected by
`GITHUB_COPILOT_TOKEN_DIR`. See the
[provider guide](../packages/duraagent-harness-extensions-github-copilot/README.md)
for configuration and embedding through ordinary contributions.
Without `--runtime`, it mounts `main` at `~/.local/share/dura-agent`.
Runtime names must be unique. Each path selects a real SQLite store; deliberately
using the same path also shares that store's Sessions and execution authority.
Prefer absolute paths: relative paths resolve from the process working directory,
so changing directories before a restart can silently select a different store.
Host extensions are trusted `MODULE:REGISTER` functions. A registration function
receives an `ExtensionRegistry`, registers a typed configuration dataclass and
factory, and returns the selected `ExtensionSpec`. Clients cannot select imports.
The host initializes and starts Runtime instances once, before accepting requests.
It automatically activates eligible persisted work on startup and after Event
admission, retaining idle instances temporarily before reclaiming them.
Shutdown closes observation connections normally, including clients still
authenticating. Clients can reconnect after restart with the same store and
provider identity.

`python -m duraagent.services` provides the same host commands.
The Service is a local, single-authority baseline. The token grants access to all
mounted Runtimes. Multi-user authorization, remote TLS deployment and cross-origin
UI hosting are not provided. Browser requests must be same-origin; native clients
use Bearer authentication. Do not expose this listener as an unauthenticated proxy.

## Global and Session configuration

`dura-agent-service --config /absolute/path/config.json ... serve` reads one
explicit UTF-8 JSON file before initializing storage. Relative paths are resolved
from the process working directory; `~` is expanded. With no `--config`, no file
or configuration environment variable is read: use the built-in Session defaults
and the registered extensions' schema/declaration defaults. The same global
defaults apply to every Runtime mounted by that process.

```json
{
  "session": {
    "system_prompt": "Answer briefly.",
    "model": {
      "name": "github-copilot/openai/REPLACE_WITH_A_REAL_MODEL",
      "reasoning_effort": "high",
      "context_window_tokens": null
    },
    "max_operations_per_run": 16,
    "tools": null
  },
  "extensions": {
    "github-copilot": {
      "instances": [
        {"provider_id": "github-copilot", "timeout": 30.0}
      ]
    },
    "builtin": {
      "require_approval": ["delete"]
    }
  }
}
```

Only `session` and `extensions` are allowed at the root, both optional objects.
The `session` fields are exactly those shown; individual fields may be omitted.
The global `model` object uses `ModelSettings` defaults for omitted fields.
`extensions` maps trusted, host-selected extension IDs to configuration objects.
Select Copilot and builtin with their explicit `--extension ...:register` flags.
Another registered
extension must actually supply the guarded `delete` tool.

Missing/unreadable files, malformed JSON, duplicate keys, unknown fields or
extensions, invalid types and non-finite numbers fail explicitly. There is no
fallback to a partially accepted file. Booleans do not satisfy integer fields.
Factories validate their own ranges and invariants through their typed dataclass.
API tokens, provider credentials and exporter authorization are host secrets, not
Session configuration fields; they must not appear in this file or in overrides.
Effective settings are retained in readable Session history, not a secret store.

At Session creation, extension schema/declaration defaults are overridden by
global fields and then `extension_config` fields. Each supplied field replaces
the whole previous value: lists do not append; dictionaries and nested objects
do not recursively merge with the lower layer. Omitted fields inherit. An empty
extension object `{}` overrides no fields; an empty list/dictionary *field*
replaces that field. A replaced nested typed object fills its omitted members
from its schema defaults, not from the previous global object. Explicit `null`
is a value only where the owning schema allows it.

CLI/Service creation still requires an explicit model name. Optional creation
settings inherit globals unless actually supplied:

```bash
dura-agent create inherited --model "$MODEL"
dura-agent create scoped --model "$MODEL" \
  --system-prompt '' --reasoning-effort null --context-window-tokens null \
  --max-operations-per-run 8 --tools '["inquire","delete"]' \
  --extension-config '{"builtin":{"require_approval":[]}}'
```

`--tools '[]'` selects no model-visible tools; `--tools null` selects all available
tools. Reasoning effort `null` and context-window `null` clear those values.
An omitted `--system-prompt` inherits, while `--system-prompt ''` explicitly clears
it. REST creation uses the same optional field names; `extension_config` must be
an object, never `null`. Web JSON overrides use that same input shape.

Settings are fixed at creation, not hot-reloaded. Changing the file or rebuilding a
Runtime with new defaults affects new Sessions only. Existing execution is
recomposed from its accepted extension configurations and identity/version
requirements. The host must still select and register compatible implementations;
missing required extensions, changed tools/interceptors or execution ordering
fail before admission or effects. Optional observation settings are recorded but
do not block execution recovery: compatible registered observers reuse saved
settings; absent observers can be removed, and incompatible optional settings are
skipped with a diagnostic. Newly added observers use current host settings.
Restoration validates all required declarations before invoking any factory.
Factory implementation faults are not invalid client settings; optional factory
failures retain their cause in diagnostics. Conflicting reconstructed capabilities
are reported as binding mismatches before admission.

For local Agent Skills, additionally select
`--extension duraagent.harness.extensions.builtin.skills:register`. Its global
file section is, for example:

```json
{
  "extensions": {
    "builtin.skills": {
      "roots": ["/absolute/path/skill-collection"],
      "selected": null
    }
  }
}
```

Each collection contains child directories with standard `SKILL.md` documents.
There is no implicit scan. Roots are normalized to absolute paths when accepted;
prefer absolute configuration paths because new relative overrides still use the
Service's working directory, not the CLI's or browser's. Skill paths do not expand
`~`. POSIX descriptor-relative access is required, with no symlinks in any path
component. Selection replaces the global list: null means all, `[]` means none.

```bash
dura-agent create analysis --model "$MODEL" \
  --tools '["load_skill","read_skill_resource","inquire"]' \
  --extension-config '{"builtin.skills":{"selected":["local-analysis"]},"builtin":{"require_approval":["load_skill","read_skill_resource"]}}'
```

Select the ordinary builtin registration too when using inquiry/approval. Web
creation accepts the identical `extension_config` and `tools` fields in its JSON
overrides. Skill metadata cannot grant permissions or override those choices.
Actual tool results, not system-prompt changes, disclose instructions and UTF-8
resources. Scripts are only readable files. Changed/unavailable saved sources
reject admission with binding_mismatch/409; malformed new selection is
invalid_request/400. History remains readable. See the
[Skills guide](../packages/duraagent-harness-extensions-builtin/README.md#agent-skills)
for format, resource limits and recovery.

For embedding, pass `extension_specs` and `extension_registry` to `create_runtime`
or `create_runtime_for_profile`, and `extension_config` to `Runtime.create_session`.
`default_session_config=SessionChoices(...)` supplies global core defaults; an
explicit `config=SessionChoices(...)` at creation is a complete core selection,
not a partial dictionary. Each Session has its own resolved composition; a Runtime
does not swap a shared global config while executing. Direct `extensions=(...)`
remains useful for fixed, already-composed capabilities, but cannot accept
schema-based overrides or reconstruct different settings from a factory.

## Optional GenAI traces and logs

Add `--extension duraagent.harness.extensions.builtin.telemetry:register`
to the Service command. Telemetry is separate from required inquiry/approval and
defaults to disabled. For example, merge this into the explicit `--config` file:

```json
{
  "extensions": {
    "builtin.telemetry": {
      "enabled": true,
      "exporter": "otlp_http",
      "capture_content": "NO_CONTENT"
    }
  }
}
```

Set `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` in the host environment
for a local collector. Endpoint/header settings are intentionally not accepted
in readable Session configuration. Alternatively, `exporter: "console"` emits
SDK records to stderr with no collector. CLI creation can override supported
fields using `--extension-config '{"builtin.telemetry":{"enabled":false}}'`.
Existing Sessions reuse accepted settings; adding/removing this nonbinding
observer does not relax provider or tool binding checks.

The observer emits live run/model/local-tool spans and post-commit logs. It does
not replay historical telemetry, keep live spans across restart or treat external
inquiry waiting as a local effect. Content capture is off unless explicitly
selected. See the [builtin telemetry guide](../packages/duraagent-harness-extensions-builtin/README.md#optional-opentelemetry)
for all four content modes, Development semantic-convention revision, host-only
authorization, bounded best-effort delivery and ownership/cleanup limits.

### Compose providers, approved Skills and telemetry

Install the Copilot and builtin wheels in the Service environment and the CLI/Web
wheels in the client environment as described above. Run
`dura-agent-github-copilot login` separately on the host. For an existing, valid
POSIX skill collection, a combined host configuration can be:

```json
{
  "extensions": {
    "github-copilot": {
      "instances": [{"provider_id": "work", "timeout": 30.0}]
    },
    "builtin": {
      "require_approval": ["load_skill", "read_skill_resource"]
    },
    "builtin.skills": {
      "roots": ["/absolute/path/skill-collection"],
      "selected": null
    },
    "builtin.telemetry": {
      "enabled": true,
      "exporter": "otlp_http",
      "service_name": "dura-agent",
      "capture_content": "NO_CONTENT"
    }
  }
}
```

With the Service token set and a local OTLP/HTTP collector listening:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
dura-agent-service \
  --runtime "main=$HOME/.local/share/dura-agent/main" \
  --config /absolute/path/config.json \
  --extension duraagent.harness.extensions.github_copilot:register \
  --extension duraagent.harness.extensions.builtin:register \
  --extension duraagent.harness.extensions.builtin.skills:register \
  --extension duraagent.harness.extensions.builtin.telemetry:register \
  serve
```

In the client environment, run `dura-agent models` and set `MODEL` to an exact
advertised selector. Create with `dura-agent create analysis --model "$MODEL"`;
the Session inherits all four extension configurations. To explicitly capture
model/tool content for a different Session, add
`--extension-config '{"builtin.telemetry":{"capture_content":"SPAN_AND_EVENT"}}'`
to its creation command. Use the same JSON under `extension_config` in Web
creation overrides. Content capture can include sensitive prompts and resources.
Start `dura-agent-web --service-url http://127.0.0.1:8765 --port 8766` separately;
CLI and Web can send messages, answer approval inquiries and read the same history.
`allowed-tools` never grants permission, and reading a script never executes it.

Restart with the same store and unchanged bound skill sources to resume pending
approvals. New global defaults affect only new Sessions, even if an older Session
is waiting for approval. Changed or removed old skill sources still reject new
admission; history remains readable. After a Web process restart/page reload,
re-enter the token and explicitly select the saved Session. Collector failures
are diagnosed without retrying model/tool effects; history reads do not re-export
past telemetry.

The repository's installed acceptance exercises this composition with fresh
wheels, separate host/client environments, real Chrome, deterministic test-only
providers and a loopback collector, without a Copilot login or paid requests:

```bash
DURA_WEB_TEST_BROWSER_CHANNEL=chrome LITELLM_LOCAL_MODEL_COST_MAP=True \
  uv run --no-sync pytest tests/acceptance/system/test_recovery.py
```

## Web browser

Run the independently installed Web client beside an already running Service:

```bash
uv run dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
# Or: python -m duraagent.clients.web
```

Open **http://127.0.0.1:8766**, enter the Service's `DURA_AGENT_TOKEN`, and connect.
Select a Runtime, then a saved Session. The page shows the public Session resource
(configuration, version, metadata, pending inputs and current-work Calls) and all
history events in accepted order. Expand any event to inspect its JSON, including
unrecognized event types. There is no inferred Session state or selected final
answer. Resource and history are separate reads, not an atomic pair.
**Refresh** reloads discovery, models and the selected resources; **Disconnect**
clears authority, selection and displayed data.

### Create, send and answer

Choose an advertised model in **Create Session**, then supply a nonblank Session
ID. Untouched system-prompt and reasoning inputs inherit global settings. Editing
then clearing the prompt explicitly selects an empty prompt; enter `null` in
reasoning effort to clear its global value. Other reasoning text is passed without
client-defined defaults or capability enums. **Configuration overrides (JSON)**
accepts `extension_config`, `tools`, `max_operations_per_run`,
`context_window_tokens`, `system_prompt` and `reasoning_effort`; do not specify
the same field in both JSON and its dedicated input. Configuration JSON numeric
tokens such as `1.0` and `1e0` reach the Service unchanged; they are not coerced to
integer `1`. The captured creation body is also retained exactly for retries.
The exact advertised model name is
sent to the Service. Success refreshes the directory and selects the new Session
unless you have switched targets. Empty/failed model discovery is explicit and
disables creation without preventing saved-Session browsing.

**Send message** and **Resume** submit inputs for the selected Session. Each
logical input gets one random `input_id` before submission. A receipt confirms
durable admission, not execution completion. Discovery and selected resources
refresh once after admission, including when a manual Refresh is already running.
A turn-limit event requires an explicit Resume or another fresh input.

Started builtin `inquire` Calls show their question, Call identity and derivation
origin. **Text (string)** sends the exact text; **JSON value** parses a JSON value.
The boolean shortcuts select JSON `true` / `false`, distinct from strings. The page submits
`{answer: value}` only to the inquiry Call, including approval inquiries, never
the guarded parent. Only the builtin hook decides permission. Unsupported or
inconsistent facts remain in the original viewer without an inferred form.
Each Call's draft, answer mode, focus and cursor survive live updates and
same-target write-follow-up refreshes. You can keep typing during those reads;
new-answer submission waits for resource revalidation. Switching selection or
disconnecting removes the controls from view. Completed/retired Calls lose
new-answer controls, without treating an unsent draft as admitted.

Answers have no `input_id`: **Retry original answer** preserves the captured
Runtime/Session/Call/outcome/result and relies on Service receipt deduplication.
A valid Service-generated event ID confirms admission. Lost or malformed replies
remain unknown even after a later rejection, Call retirement or another client's
answer; original status and explicit retry stay available. Uncertain answers cannot be
edited into a conflicting retry. Definitively rejected answers can be edited
only while still answerable. JSON parsing rejects non-finite numbers and integers
outside the browser's exact range rather than silently changing the value.

### Retry uncertain writes

Pending writes lock the target's form and capture its original target and payload.
Switching targets cannot redirect a write or display its receipt under another
target. A structured 4xx rejection retains the draft and displays its error code.
A lost reply, network failure, timeout, 5xx or malformed/mismatched response means
**Result unknown**: the Service may already have accepted the request.
**Retry original input** reuses the same payload and `input_id`; **Edit as new input** generates
a new identity and requires confirmation after an unknown result. No automatic
retry occurs. Failed post-admission reads do not change a successful receipt.
A rejected retry describes only that attempt; it cannot clear an earlier
unknown admission or its duplication confirmation, even after reconnecting.
Only an authoritative receipt resolves that uncertainty.
Creation has no `input_id`: retry retains the payload, and `session_exists` is
always a rejection, never an overwrite or assumed success. Inspect the saved
Session separately.

Switching targets keeps drafts and original requests isolated in page memory.
Disconnect marks pending writes unknown, not cancelled on the Service. Reconnect
and reselect the original target to inspect/retry; reload loses those drafts and
retry identities. There is no persistent outbox.

### Observe and reconnect

Selecting a Session starts a read-only subscription, catches up ordered history
and updates it as new facts arrive. Connection states
**connecting/live/reconnecting/stopped/error** describe observation, independently
of Call execution and input admission. Transient disconnections retry at most
five times and catch up offline history; invalid streams and authentication
failures stop explicitly. Displayed facts after a stream error may be stale.

**Reconnect observation** starts a new read cycle. **Stop observation** stops
updates while preserving displayed facts, token, drafts and receipts; Service
execution continues, so an answer may still be rejected as stale.
Stopping also applies to late write receipts: admission and full catalog refresh
complete, but only a static snapshot is read. Explicit Reconnect/Refresh or a new
selection enables observation again.

**Refresh** reloads the directory, models and selected resources. If streaming
transport is unavailable, it can show a one-shot REST snapshot labelled
**without live coverage**, with observation still in error. Authentication and
malformed-stream failures remain errors. There is no history polling, automatic
input replay or automatic Resume.

All same-target rereads preserve the history prefix already observed, including
explicit reconnect, Refresh, write follow-up and static snapshots. Selection
changes and Disconnect clear that baseline. Obsolete sockets, timers and reads
are retired so late results cannot replace the current target or connection.

Loading, empty, unauthorized, unavailable and invalid-response states are
explicit. Unauthorized reads require connecting again. Requests have a 15-second
upstream deadline and 16 MiB response limit; exceeding either fails explicitly.
The browser's write wait is also bounded at 20 seconds. Model discovery is
Runtime-scoped and is not cancelled by choosing a saved Session.

### Local host and tests

The Web client needs no Node build, CDN or model credentials. Its token stays in
page memory and is discarded on reload/disconnect. Trust the local Web process
and configured upstream: both receive the token, which grants full Service
authority. Do not expose or reverse-proxy the loopback listener. Use HTTPS for a
non-local Service to protect its token in transit.

`--service-url` accepts an HTTP(S) origin without credentials, path, query or
fragment. The [Web package guide](../packages/duraagent-clients-web/README.md#trust-and-limits)
lists exact operation mappings, request validation, authority isolation and
transport bounds. The Service needs no authentication changes or CORS exceptions.

The browser system tests use real loopback Service/storage plus deterministic
providers and Chromium; it does not call real models:

```bash
uv sync --locked
uv run --no-sync playwright install chromium
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest -q \
  tests/unittests/duraagent-clients-web
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest -q \
  tests/integration/duraagent-clients-web
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest -q \
  tests/system/duraagent-clients-web
```

The Linux CI matrix installs Chromium and its system dependencies with
`uv run --no-sync playwright install --with-deps chromium` after `uv sync --locked`
and before test projects in each Python job. The Python package alone does
not include browser binaries.

On hosts unsupported by Playwright's bundled Chromium (such as macOS 13 with
current Playwright), install/use a supported local Chrome and set
`DURA_WEB_TEST_BROWSER_CHANNEL=chrome` for pytest. Tests fail rather than skip if
no browser is available. `DURA_WEB_TEST_ARTIFACTS=/absolute/output/path` saves
desktop/mobile/error and input/retry screenshots from the actual browser scenarios.

Installed-product acceptance reuses the built wheels in separate fresh Service
and client environments, outside the checkout. It starts independent Service/Web
processes, drives the installed assets in a real browser, and invokes the installed
CLI in another process. A test-only composition uses public `bootstrap.create_app`,
Runtime, SQLite, builtin approval and a deterministic Provider; it is not a stock
host mode or evidence of live GitHub Copilot model access. The scenarios cover
automatic/budget-exhausted reconnect, pending approval across Service restart,
completed effects not repeated, CLI/browser history agreement, and Web restart
plus page reload without persisted token or drafts.

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --no-sync pytest -q \
  tests/acceptance/system/test_recovery.py
```

Each command above targets one independent pytest project. For all levels,
classification and aggregate commands, see the [test guide](../tests/README.md).

## Use the CLI from another process

With the same token configured in the Client environment:

```bash
uv run dura-agent models
uv run dura-agent create demo --model 'github-copilot/openai/<your-chat-model>' \
  --system-prompt 'Answer briefly.'
uv run dura-agent sessions
uv run dura-agent send demo 'What is 2 + 3?' --input-id first-message
uv run dura-agent status demo
uv run dura-agent history demo
uv run dura-agent resume demo
```

`python -m duraagent.clients.cli` provides the same client commands.
The CLI has no store, provider, extension-loading or login responsibilities.
It accepts canonical model names; the Session's provider contribution determines
which vendor/model it supports. Global routing options precede the command:

```bash
uv run dura-agent --url http://127.0.0.1:8765 --runtime research \
  create demo --model 'github-copilot/openai/<your-chat-model>'
uv run dura-agent --runtime research status demo
uv run dura-agent --runtime research sessions
```

`sessions` performs `GET /v1/runtimes/{runtime}/sessions` and prints the persisted
Session identity directory, for example:

```json
[
  {"session_id": "demo"},
  {"session_id": "research"}
]
```

Each item contains only `session_id`. IDs are unique and sorted in ascending,
case-sensitive Unicode code point order; an empty store returns `[]`. The directory
includes idle Sessions, completed work segments, external tool waits and pending
work, even after reopening the store/Runtime. It is not limited to resident or
pending Sessions. Runtime names select stores: separate stores are isolated;
Runtimes deliberately sharing storage see the same directory.
Listing does not replay Sessions, validate execution bindings, query providers,
execute tools, activate work or modify history. Authentication, missing Runtime
and storage failures remain errors rather than an empty list. The Python client's
`await connection.sessions()` returns the same list. Listing requires the running
Service, not direct client access to the store.

`models` performs `GET /v1/runtimes/{runtime}/models`, aggregating the host's
globally configured provider contributions without creating a Session.
Copy a returned `name` into `create --model`. For example:

```json
[
  {
    "name": "github-copilot/openai/gpt-4.1",
    "provider_id": "github-copilot",
    "provider_type": "github-copilot",
    "vendor": "openai",
    "model_id": "gpt-4.1"
  }
]
```

The example is illustrative, not a guaranteed model. Names encode
`provider_id/vendor/model_id`; separators and percent signs inside each component
are percent-encoded. Thus `work/openai/gpt-4.1` and `personal/openai/gpt-4.1`
refer to different configured instances of the same `github-copilot` provider type.
The GitHub Copilot adapter reads the authenticated `/models` endpoint on every
query, lowercases the returned vendor, and includes enabled chat models supporting
Chat Completions. It does not filter by picker visibility. Before invocation it
checks the exact name against the current catalog; removed or mismatched models
fail explicitly instead of falling back. Discovery and completion share the same
request limiter across instances, including `Retry-After` cooldowns.
Authentication, transport and malformed-catalog failures are errors, not empty lists.
Discovery never rewrites persisted Session choices, and replay does not contact the provider.
Creation retains the opaque model choice without a discovery request. At invocation,
malformed/noncanonical selectors and unknown provider IDs fail before a Provider
is called; the selected Provider validates vendor/model availability. No first-entry,
adapter-type or alternate-provider fallback is used. The saved extension configuration
and required provider identities/types/extension ownership govern restored Sessions,
even after global defaults change. Moving a provider to another extension rejects
restoration and admission, even if its selector is unchanged. A Session override
replaces an extension's entire `instances` list.

Service URL, Runtime name and Session identity together address work. The same
Client may select different targets on successive operations; multiple Clients
can share one live Runtime. Closing a Client does not terminate shared execution.

Create Sessions explicitly. Model choices, system prompt and capability binding
are fixed at creation; concurrent strict creation has one winner and does not
overwrite existing choices. `--input-id` deduplicates message admission and keeps
the first payload. Use a new identity for genuinely new input. The Client never
automatically retries mutations after an ambiguous response.

## Inspection, waiting and recovery

Stop a foreground Service or Web host with Ctrl-C and wait for exit. Start the
Service again with the same absolute storage directories, Runtime names, provider
ID and extension factories/versions; do not launch a replacement while the old
authority is still running. Keep the same API token for an existing browser to
reconnect, or reconnect manually with the replacement token if rotating it.
Automatic startup activation does not remove external waits or bypass turn limits.
The Web process and Service are independent: stopping Web does not stop execution.
A Web process restart does not erase a still-open page's memory, but page reload
does clear its token, drafts and retry identities. Re-enter the token and select
the persisted Session; do not assume an uncertain request failed just because its
local draft was lost.

`send`, `resume` and `receipt` return `session_id`, `event_id` and `created` as
soon as the input is durably admitted. They do not wait for execution to finish.
Read `status` or `history`, or subscribe to Events, to observe later progress.
The CLI prints these records directly rather than choosing a final answer.

`status` reports fixed configuration, metadata, committed version, pending-input
references and all Calls in the current work segment. Each Call includes its
domain status, derived-work waiting relation, request, start, result, attempt
failure and retry arrangement. Completed local Calls remain until the whole
segment settles; after retirement, their results remain in `history`.
There is no synthetic Session display state. Accepted history and pending inputs
come from one coherent storage snapshot. The snapshot can become stale while
travelling over the network, but cannot mix different commit points.
Inspection does not execute work or acquire its lease, and does not require the
reader's execution capabilities to match the Session. The Service itself must
be running; the Client does not open the database offline.

Event records use encoding version `1`, type names ending in `Event`, and
`event_id`. The SQLite layout is also a development format: use a fresh store
directory after layout changes; existing stores are not automatically migrated.

`history` returns accepted Events with zero-based positions, recorded times and
versioned record envelopes. A latest result may precede pending work.
`resume` submits a `ResumeRequestedEvent` without adding a prompt; `--input-id`
deduplicates that resume input. A bounded turn ends with `TurnLimitReachedEvent`
and becomes idle. Only a fresh input (resume, prompt, receipt or external Event)
can start another turn; restarts, duplicate input and wake-up hints cannot bypass
the bound. Recovery reuses durable reports or retries the same Call identity,
without reopening completed Calls or asking for manual outcome confirmation.
External systems are expected to honor `(session_id, call_id)` as the idempotency identity.
The Copilot adapter deterministically encodes that pair as `Idempotency-Key`,
preserving the authentication and Copilot request headers supplied by LiteLLM.
This does not prove provider-side deduplication. After a definitive failure,
a new prompt can start new work.

```bash
uv run dura-agent receipt demo CALL_ID '{"answer":true}'
```

Use the inquiry Call's `call_id` exposed by `status`, not the
start Event's `event_id`. The `request` supplies the prompt; `start.result_spec`
supplies the result schema and deadline.
Receipts must be finite JSON matching that result schema. Inquiry is an
ordinary external Tool Call; its successful result is `{"answer": ...}`.
The builtin approval interceptor accepts only a boolean answer. Equivalent
receipt retries reuse the first admission; conflicting results are rejected.
Generic external input uses the protocol's `submit_event` operation.

Commands print JSON on stdout and report errors through standard Python logging
(stderr by default). Exit codes:
`0` confirms successful admission or resource retrieval, not successful agent
execution; `1` reports a request/transport error. Background execution errors are
observable in history and current Call data, not the admission exit code;
argument errors return `2`, and Ctrl-C returns `130`.

## Python client and live Event synchronization

```python
import os
from duraagent.clients.cli.transport import HttpConnection

connection = HttpConnection(
    "http://127.0.0.1:8765", runtime="main", token=os.environ["DURA_AGENT_TOKEN"]
)
async with connection.events(session_id="demo") as events:
    local_history = await connection.history(session_id="demo")
    async for item in events:
        if item["index"] < len(local_history):
            continue
        if item["index"] != len(local_history):
            raise RuntimeError("Local history needs synchronization")
        local_history.append(item)
        print(item["index"], item["event"])
```

Entering `connection.events(...)` authenticates and waits for subscription readiness.
Query history inside that context, then merge live Events by position/Event identity
as above. On a gap or disconnect, explicitly reconnect and repeat the sequence;
there is no automatic reconnect or server-side catch-up. Query `status` separately
for pending inputs. Leaving a subscription closes its socket, not the shared Session.

The [Service transport specification](specs/ubiquitous-language.md#service-transport) defines frames,
errors and shutdown behavior. An ambiguous response may follow durable admission
or an effect: inspect before retrying. Restart recovers eligible work but does not
bypass an exhausted turn without fresh input.

## Shared-process console example

```bash
uv run python -m examples.shared_runtime \
  --runtime left=.local/shared-left --runtime right=.local/shared-right
```

This example owns a loopback Service on an ephemeral port and a console in the
same process. They still communicate over real HTTP with a private generated
host token. Each instance has the approval-gated arithmetic example mounted:

```text
runtimes
left models
left create demo --model github-copilot/openai/<your-chat-model>
right create demo --model github-copilot/openai/<your-chat-model>
left sessions
left send demo "Use add to calculate 2 + 3" --input-id first
left status demo
right status demo
left receipt demo <inquiry-call-id> '{"answer":true}'
left history demo
quit
```

The reusable `console.run(connections, commands)` selects a Service connection
per command. Request, service and connection errors use standard Python logging
(stderr by default) without closing the console or retrying the command. Inspect
Session state before retrying a mutation whose outcome is uncertain. The Service
logs the underlying exception.
`terminal_commands()` supplies cancellable POSIX pipe input or a
redirected file; other hosts can supply their own asynchronous command stream.
After sending, inspect for a started `inquire` Call before submitting its receipt.
Do not immediately quit if this example's host should keep executing.
The example chooses to close its owned Service when its console exits. This
composition choice does not make ordinary Client connections own the Service.
