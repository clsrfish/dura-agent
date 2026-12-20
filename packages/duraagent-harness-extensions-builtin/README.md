# Builtin Harness extensions

`duraagent-harness-extensions-builtin` supplies inquiry/approval, local Agent Skills,
context compaction, automatic backoff retry, sub-agent orchestration and optional
OpenTelemetry. Each capability is selected explicitly.

## Registration

Register the package with the [Service](../duraagent-services/README.md) using the single
entry point `duraagent.harness.extensions.builtin:register` (automatically discovered
when installed). It registers all bundled extensions:

| Capability | Extension ID |
| --- | --- |
| Inquiry and tool approval | `builtin` |
| Local Skills | `builtin.skills` |
| Context compaction | `builtin.compaction` |
| Automatic backoff retry | `builtin.retry` |
| Sub-agent orchestration | `builtin.subagents` |
| Traces and logs | `builtin.telemetry` |
| Scheduler & webhook triggers | `builtin.triggers` |
| Cross-session memory | `builtin.memory` |
| Session self-introspection & metadata | `builtin.session` |

Example `duraagent.toml` configuration:

```toml
[approval]
require_approval = ["load_skill", "read_skill_resource"]

[extensions."builtin.skills"]
roots = ["/absolute/path/skill-collection"]

[extensions."builtin.compaction"]
trigger_ratio = 0.8
keep_recent_events = 4

[extensions."builtin.retry"]
max_attempts = 3
initial_delay_seconds = 1.0
max_delay_seconds = 60.0

[extensions."builtin.subagents"]
max_depth = 2
max_concurrent_children = 8

[extensions."builtin.telemetry"]
enabled = true
exporter = "console"
```

Skill roots contain directories with `SKILL.md` files. Skill tools read
instructions/resources; they do not execute scripts. Telemetry and content capture
are disabled by default. Keep credentials out of Session configuration.

For direct embedding, add the returned extension alongside your tool extensions:

```python
from duraagent.harness.extensions.builtin import builtin

extension = builtin(require_approval=("delete",))
```

Your own extension must supply `delete`. `builtin()` alone provides `inquire`.

## Code and contracts

| Capability | Source/configuration | Specification |
| --- | --- | --- |
| Inquiry and approval | [Builtin factory](src/duraagent/harness/extensions/builtin/__init__.py) | [Approval](../../docs/ubiquitous-language.md#ext-007--inquiry-based-tool-approval) |
| Skills | [Skills package](src/duraagent/harness/extensions/builtin/skills/) | [Builtin capabilities](../../docs/ubiquitous-language.md#builtin-extension-vocabulary) |
| Context compaction | [Compaction package](src/duraagent/harness/extensions/builtin/compaction/) | [Builtin capabilities](../../docs/ubiquitous-language.md#builtin-extension-vocabulary) |
| Automatic backoff retry | [Retry package](src/duraagent/harness/extensions/builtin/retry/) | [Builtin capabilities](../../docs/ubiquitous-language.md#builtin-extension-vocabulary) |
| Sub-agent orchestration | [Subagents package](src/duraagent/harness/extensions/builtin/subagents/) | [Builtin capabilities](../../docs/ubiquitous-language.md#builtin-extension-vocabulary) |
| Telemetry | [Telemetry package](src/duraagent/harness/extensions/builtin/telemetry/) | [Builtin capabilities](../../docs/ubiquitous-language.md#builtin-extension-vocabulary) |

See the [Harness API](../duraagent-harness/README.md) for extension composition and
the [installed acceptance](../../tests/system/system/test_installed_recovery.py) for a
combined Skills/approval/telemetry example.
