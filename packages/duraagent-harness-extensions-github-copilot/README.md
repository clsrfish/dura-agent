# GitHub Copilot provider extension

`duraagent-harness-extensions-github-copilot` contributes the existing GitHub
Copilot adapter through the ordinary Harness extension registry. It owns the
LiteLLM/HTTP dependencies and provider login. Neither Harness nor Services
installs it implicitly.

Build and install this wheel alongside Harness using the
[workspace installation instructions](../../README.md#set-up-locally). Then:

```bash
dura-agent-github-copilot login
export DURA_AGENT_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
dura-agent-service \
  --extension duraagent.harness.extensions.github_copilot:register \
  --runtime "main=$HOME/.local/share/dura-agent/main" serve
dura-agent models
```

The login command is also available as
`python -m duraagent.harness.extensions.github_copilot login`. It synchronously
saves SDK-managed credentials, sends device instructions to stderr, and prints
only authentication status. It does not verify model access or run a completion.
LiteLLM's default credential directory is `~/.config/litellm/github_copilot`;
`GITHUB_COPILOT_TOKEN_DIR` selects another host-side directory. Credentials never
belong in extension configuration or Session history.

## Typed configuration

The registration returns extension ID `github-copilot`, version `1`.
`GitHubCopilotConfig.instances` is a nonempty list of `InstanceConfig` values:
`provider_id` defaults to `github-copilot`; `timeout` defaults to `30.0` seconds
and must be a positive finite number. Duplicate instance IDs and unknown fields
are rejected. No authentication field or arbitrary endpoint is accepted.

Pass an explicit global file with `dura-agent-service --config /absolute/config.json ... serve`:

```json
{
  "extensions": {
    "github-copilot": {
      "instances": [
        {"provider_id": "work", "timeout": 30.0},
        {"provider_id": "personal", "timeout": 45.0}
      ]
    }
  }
}
```

Both instances contribute models. IDs distinguish stable logical configurations,
not accounts, Runtime names or Python objects. This remains a single-user adapter:
all instances use the same host-selected SDK credentials, and changing an ID does
not switch accounts.

A Session can override the settings through ordinary `extension_config`:

```bash
dura-agent create research --model 'work/openai/REPLACE_WITH_AN_ADVERTISED_MODEL' \
  --extension-config '{"github-copilot":{"instances":[{"provider_id":"work","timeout":60.0}]}}'
```

The entire `instances` list is replaced, not merged by ID. Omission inherits the
global list; a replaced instance fills omitted members from schema defaults.
Accepted effective settings are saved with the Session's required extension
binding. Restoring it uses those settings, not today's global defaults. The
host must still register the required extension version and compatible provider
capabilities. Each provider is bound to its owning required extension; moving the
same provider ID to another extension is incompatible with an existing Session.
Version and configuration remain stored once, in the extension requirement.
This configuration mechanism does not persist or freeze credentials.

## Embedding

Register exactly as the Service does to support scoped configuration:

```python
from duraagent.harness.extensions.api import ExtensionRegistry
from duraagent.harness.extensions.github_copilot import register
from duraagent.harness.runtime import create_runtime

registry = ExtensionRegistry()
declaration = register(registry)
runtime = create_runtime(
    store=store,
    tool_executions=tool_executions,
    extension_registry=registry,
    extension_specs=(declaration,),
)
await runtime.initialize()
models = await runtime.models()
```

For fixed embedding, `github_copilot(GitHubCopilotConfig(...))` returns a normal
`Extension`. Custom adapters contribute `BoundProvider(provider_id=..., provider_type=...,
provider=...)` in `Extension.providers`; no special Runtime provider parameter is
needed. The adapter port receives only prepared `ModelInput` and stable Session/Call
IDs. Direct bundles must declare execution-affecting settings in `Extension.config`.

Construction/registration is offline and does not load LiteLLM or allocate a
long-lived client. Discovery uses a request-scoped HTTP client. Discovery and
completion share a serial gate and `Retry-After` cooldown across instances on the
same event loop. The catalog validates authenticated endpoints, descriptors and
capabilities; each completion resolves the exact advertised selector. SDK retries,
fallbacks and caching are disabled. Transient errors remain explicit for Harness
recovery, with the original Session/Call idempotency identity.

Responses retain transport-independent `ModelResponseMetadata` only from the
original provider response: actual response ID/model and input/output token
counts. SDK-generated defaults, the requested model and estimated counts do not
fill missing values; a reported zero remains zero. Anthropic cache-read/creation
input categories are added only when its base input count is reported. Malformed
metadata is rejected rather than coerced. Metadata and the stop reason survive
finalization and client-visible history. The optional builtin telemetry extension
consumes these public values without importing LiteLLM or this adapter.
