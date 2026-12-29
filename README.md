# DuraAgent

A local Agent with durable Session history and recoverable execution. The Harness
owns the execution loop; extensions provide capabilities; the Service exposes it
to CLI and Web clients.

## Set up locally

Use Python 3.14+ and [uv](https://docs.astral.sh/uv/). From this checkout:

```bash
uv sync --locked
source .venv/bin/activate
git config core.hooksPath .githooks
```

Start the [Service](packages/duraagent-services/README.md), then connect with the
[CLI](packages/duraagent-clients-cli/README.md) or
[Web client](packages/duraagent-clients-web/README.md).
To learn direct embedding without HTTP, start with the [examples](examples/README.md).

## Documentation

| Component | Entry point |
| --- | --- |
| Harness | [Domain, execution and extension APIs](packages/duraagent-harness/README.md "read when changing core domain, runtime, or extension contracts") |
| Service | [Host startup and configuration](packages/duraagent-services/README.md "read when changing HTTP/WebSocket host, storage, or service config") |
| Service contracts | [Shared input/output types](packages/duraagent-services-protocol/README.md "read when changing public service request/response schemas") |
| CLI | [Commands, live watch and Python client](packages/duraagent-clients-cli/README.md "read when changing CLI commands or Python HTTP client") |
| Web | [Browser UI (Conversation View, Agent View) and local tests](packages/duraagent-clients-web/README.md "read when changing Web UI, frontend API types, or browser tests") |
| Builtin extension | [Inquiry, approval, Skills, compaction, retry, sub-agent orchestration and telemetry](packages/duraagent-harness-extensions-builtin/README.md "read when changing builtin tools, approval, compaction, skills, subagents, or telemetry") |
| Workspace extension | [Local file, search and shell tools](packages/duraagent-harness-extensions-workspace/README.md "read when changing filesystem, search, or shell tools") |
| Providers extension | [OpenAI, OpenAI-compatible and Anthropic providers](packages/duraagent-harness-extensions-providers/README.md "read when changing OpenAI or Anthropic model providers") |
| MCP extension | [MCP client tools over stdio and Streamable HTTP](packages/duraagent-harness-extensions-mcp/README.md "read when changing MCP client transport or tool bridging") |
| Copilot extension | [Provider login and configuration](packages/duraagent-harness-extensions-github-copilot/README.md "read when changing GitHub Copilot auth or provider adapter") |
| Examples | [Direct embedding and a shared-process host](examples/README.md "read when changing embedding examples") |

The [specification](docs/ubiquitous-language.md "read when changing domain vocabulary, architecture boundaries, or normative requirements") owns vocabulary, architecture,
behavioral requirements and UML navigation. The [test guide](tests/README.md "read when adding or running tests across projects")
explains how to run and organize tests.

## Build

Each Python package under `packages/` is an independently installable
distribution; `packages/duraagent-clients-web` is a standalone frontend SPA
built with `pnpm run build`. The root project is development-only.

```bash
uv build --all-packages
uv build --package duraagent-harness
```

Artifacts go to `dist/`. Install a selected package and its dependencies with
`uv pip install --find-links dist PACKAGE_NAME`; building does not publish.

The current host is local and single-user. SQLite storage uses a versioned
schema with automatic forward migrations on startup; external effect
deduplication depends on provider/tool support.
