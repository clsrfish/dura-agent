# LLM provider extensions

`duraagent-harness-extensions-providers` provides OpenAI, OpenAI-compatible, and
Anthropic model providers for the DuraAgent Harness using `httpx`.

## Registrations

Add the desired registrations to the [Service](../duraagent-services/README.md)
using `--extension MODULE:REGISTER`:

| Provider | Registration | Extension ID |
| --- | --- | --- |
| OpenAI | `duraagent.harness.extensions.providers:register_openai` | `providers.openai` |
| OpenAI-compatible | `duraagent.harness.extensions.providers:register_openai_compatible` | `providers.openai-compatible` |
| Anthropic | `duraagent.harness.extensions.providers:register_anthropic` | `providers.anthropic` |

Example Service configuration:

```json
{
  "extensions": {
    "providers.openai": {
      "provider_id": "openai",
      "api_key_env": "OPENAI_API_KEY",
      "models": ["gpt-4o"]
    },
    "providers.openai-compatible": {
      "provider_id": "ollama",
      "vendor": "ollama",
      "base_url": "http://127.0.0.1:11434/v1",
      "models": ["llama3.2"]
    },
    "providers.anthropic": {
      "provider_id": "anthropic",
      "api_key_env": "ANTHROPIC_API_KEY",
      "models": ["claude-sonnet-4-20250514"]
    }
  }
}
```

Models are addressed by their canonical `provider_id/vendor/model_id` selector
(`MOD-003`). Omit `models` to discover available models dynamically via `GET /models`.
Keep API keys in environment variables rather than Session configuration.

Combine with [`builtin.retry`](../duraagent-harness-extensions-builtin/README.md) to
automatically schedule durable backoff retries on transient HTTP 429/5xx and transport
errors.

## Direct embedding

```python
from duraagent.harness.extensions.builtin.retry import retry
from duraagent.harness.extensions.providers import OpenAIConfig, openai

extensions = (
    openai(OpenAIConfig(models=["gpt-4o"])),
    retry(),
)
```

## Contracts

- [Model contracts (`MOD-001`–`MOD-004`)](../../docs/ubiquitous-language.md#mod-001--bounded-conversation-input)
- [Harness API](../duraagent-harness/README.md)
