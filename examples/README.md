# Embedding examples

These checkout-only examples assemble existing components; they are not another
Agent implementation. Complete [workspace setup](../README.md#set-up-locally)
and [provider login](../packages/duraagent-harness-extensions-github-copilot/README.md)
first. Real model requests may consume your subscription allowance.

## Embedded Agent

[embedded_agent.py](embedded_agent.py) connects Harness, SQLite and a model provider
directly, without HTTP. Start here to learn the execution setup.

```bash
uv run python -m examples.embedded_agent \
  --model 'github-copilot/openai/<your-chat-model>' --message 'Hello' --input-id first
```

Replace the model placeholder with an available model. The default store is
`.local/embedded-agent-example`; the Session ID is `embedded-agent-example`.
Use `--store` and `--session` to select existing data; omit `--message` to resume.

## Shared-process console

[shared_runtime.py](shared_runtime.py) hosts a Service and console in one process.
They still communicate over HTTP.

```bash
uv run python -m examples.shared_runtime \
  --runtime left=.local/shared-left --runtime right=.local/shared-right
```

Start with `runtimes` and `left models` in the console.
Exiting this example closes its owned Service.
See the [CLI README](../packages/duraagent-clients-cli/README.md) for command navigation
and the [Harness README](../packages/duraagent-harness/README.md) for API entry points.
