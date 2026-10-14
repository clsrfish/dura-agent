---
description: Example durable agent with approval before echo
builtin_tools: [echo]
max_operations_per_run: 32
model:
  name: my-reasoning-deployment
  provider: azure.ai.openai
  reasoning_effort: high
  context_window_tokens: 128000
extensions:
  - id: logging
    version: "1"
    config:
      level: INFO
  - id: hitl
    version: "1"
    config:
      approval:
        approval_tools: [echo]
        allowed_actors: [operator]
---

# Example Agent

You are an example agent loaded from `.agents/agents/*.agent.md`.
The application must supply a Provider that supports the configured deployment.
Use echo when requested. Its execution requires approval from the host-authenticated
operator; do not claim it ran before receiving the tool result.
