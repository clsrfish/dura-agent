# GitHub Copilot through LiteLLM

`duraagent.services.infrastructure.llm.providers.copilot.CopilotProvider` implements the SDK runtime
Provider port using one non-streaming `litellm.acompletion` invocation. It does
not execute tools, own a conversation, or replace Runtime's persistence and
recovery. LiteLLM remains an optional infrastructure dependency, outside the domain.

For the installed application commands, see the [CLI guide](cli.md).
The standalone example below uses the independently packaged arithmetic extension,
`duraagent-harness-extensions-arithmetic`, through its SDK-only public API.
For tool approval across separate CLI processes, use the
[Service approval composition](cli.md#start-the-service), which reuses
the same arithmetic tool and adds an application-level Policy.

## Installation and authentication

From this checkout:

```bash
uv sync --locked
uv run python examples/copilot.py --login
```

Follow the GitHub device authorization instructions using the account with your
Copilot subscription. Authentication is a separate, synchronous operation:
LiteLLM cannot perform its initial interactive login inside an async run.
This login command obtains credentials only; it does not call a model.

LiteLLM manages its credentials under `~/.config/litellm/github_copilot` by
default. `GITHUB_COPILOT_TOKEN_DIR` can select another directory; keep it outside
the repository. Never put tokens in a Profile, Session metadata, or committed
configuration. Login in the Copilot desktop app or CLI is not assumed to be a
LiteLLM login.

Without uv, install the local packages with
`pip install ./packages/duraagent-harness ./packages/duraagent-services-protocol './packages/duraagent-services[copilot]' ./packages/duraagent-harness-extensions-arithmetic`.
The development dependency group also includes LiteLLM so normal offline
acceptance covers the optional adapter. LiteLLM's `mcp` extra is required by its
tool-definition handling imports; no MCP server, proxy, or agent loop is started.
HTTPX SOCKS support is included for environments configured with a SOCKS proxy.
The lockfile retains a cryptography version with Intel macOS wheels.

## Run and resume the example

Choose a **Chat Completions-capable** model available to your account. There is
no implicit default model or automatic provider fallback.

```bash
MODEL='github_copilot/<your-chat-model>'
uv run python examples/copilot.py \
  --model "$MODEL" --session demo \
  --input-id addition-1 --message 'Use the add tool to calculate 2 + 3.'
```

The example exposes one local arithmetic tool, stores the Session in
`.local/copilot-example`, and prints the final model answer. It performs real
requests and consumes your subscription allowance. Entitlements, organization
policy and supported models remain GitHub's decision.

Resume the same Session without submitting the input again:

```bash
uv run python examples/copilot.py --model "$MODEL" --session demo
```

Use `--store PATH` to select another store. Retrying input submission with the
same `--input-id` is idempotent. Supply a new input identity for a new message.
Stored Session choices, including the model, remain authoritative on restoration;
changing `--model` changes defaults for new Sessions, not existing history.

Unfinished work is reported as an error rather than printed as a completed
answer. Uncertain outcomes require inspection and the application's explicit
`confirm_outcome` operation; the example never automatically confirms them.

## Contract and limits

- Prepared instructions, root conversation or isolated child prompt, selected
  tools, and reasoning effort become the request. A custom
  `context_window_tokens` budget is currently rejected explicitly; it is not
  silently ignored or misused as an output-token limit.
- Tool results carry both their outcome and JSON value. Wire tool IDs are derived
  from the originating Model Call and proposal ID, so repeated proposal IDs in
  different model responses remain unambiguous.
- Returned tools are validated proposals only. Malformed JSON, duplicate keys,
  unavailable tools and schema violations raise errors before any tool executes.
- The adapter preserves original finish reasons through LiteLLM's per-request
  response callback: LiteLLM otherwise normalizes some unknown reasons to
  `stop`. Truncated or unknown well-formed reports remain non-definitive and
  Runtime records an unresolved outcome. Malformed reports are protocol errors.
- LiteLLM is configured to preserve Copilot system messages rather than downgrade
  them to assistant messages. This is a process-wide Copilot-specific LiteLLM flag.
- Provider instances in one event loop share a Copilot request gate: one active
  completion and at least one second between completion and the next request.
  A rate-limit response's `Retry-After` extends this shared cooldown without
  retrying the failed completion.
  The default 30-second timeout includes queueing. Separate processes or event
  loops need external coordination if they share an account. LiteLLM authentication
  exchanges have their own behavior and are not an application retry loop.
- Automatic completion retries, fallbacks and caching are disabled. HTTP,
  authentication and timeout errors propagate. Streaming, Responses-only models,
  and custom API endpoints are not part of this adapter's supported surface.

The current Runtime records a raised model-execution error as a failed Call.
After correcting authentication or a transport problem, submit a new message
with a new input identity; resuming does not reopen a Final result.

The LiteLLM version range is deliberately narrow; upgrades must pass the real-LiteLLM
HTTP-boundary tests, especially original-response capture and system-role
preservation. Offline tests replace HTTP and authentication, not LiteLLM's
request/response conversion. They do not prove a particular account or model is
authorized.

LiteLLM's Copilot integration is community-maintained and currently depends on
Copilot-specific internal endpoints and client headers. It is not a GitHub
guarantee of public inference API compatibility. Review applicable terms and
organization policy before deployment.

References: [LiteLLM Copilot provider](https://docs.litellm.ai/docs/providers/github_copilot),
[GitHub Copilot SDK](https://github.com/github/copilot-sdk).
