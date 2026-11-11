# Builtin Harness extension

`duraagent-harness-extensions-builtin` supplies the external `inquire` tool and
opt-in approval for selected tools:

```python
from duraagent.harness.extensions.builtin import builtin

extension = builtin(require_approval=("delete",))
```

Add the returned extension alongside your other extensions when creating a
Runtime. `builtin()` exposes inquiry without requiring approval for any tool.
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
