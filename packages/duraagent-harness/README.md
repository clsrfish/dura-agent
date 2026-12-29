# DuraAgent Harness

`duraagent-harness` owns Session/Call modeling, execution, recovery and extension
composition. It does not include an HTTP server, concrete storage or model SDK.

## Start here

The [embedded Agent example](../../examples/README.md#embedded-agent) assembles
Runtime, SQLite and a model provider without HTTP.
The [Service](../duraagent-services/README.md) hosts the same Harness over a network.

## Code and contracts

| Area | Source | Specification |
| --- | --- | --- |
| Domain | [Session and Call model](src/duraagent/harness/domain/) | [Vocabulary and ownership](../../docs/ubiquitous-language.md#ubiquitous-language) |
| Runtime | [Construction and execution](src/duraagent/harness/runtime/) | [Ownership and model boundaries](../../docs/ubiquitous-language.md#ownership-and-model-boundaries) |
| Extensions | [Public extension API](src/duraagent/harness/extensions/api/) | [Architecture vocabulary](../../docs/ubiquitous-language.md#architecture-vocabulary) |

See the [builtin](../duraagent-harness-extensions-builtin/README.md) and
[Copilot provider](../duraagent-harness-extensions-github-copilot/README.md) for
concrete extensions, and the [root README](../../README.md#set-up-locally) for setup.
