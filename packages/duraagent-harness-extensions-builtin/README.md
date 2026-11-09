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
an ordinary tool result with the assignment's session, call, and assignment
identities. Successful inquiry results have the JSON shape `{"answer": ...}`.
The answer may be any JSON value for general inquiries.

Approval derives an ordinary inquiry from the original tool's before processing
point. It waits without assigning the original tool, then re-enters policy
processing after the inquiry completes. Only the boolean `true` permits
execution; `false`, a non-boolean answer, or a failed inquiry rejects the
original tool. Approved work continues through remaining policies.

The stable derivation key preserves the inquiry across retries and restart.
Approval results remain local to the approval processing point; model-proposed
inquiries return their results to the conversation normally. Configuring
`require_approval=("inquire",)` raises `ValueError` to prevent recursive approval.
The selected names are recorded in the extension and interceptor bindings.

## Package layout

- `__init__.py` exports the public `builtin` factory.
- `_extension.py` validates configuration and assembles the extension.
- `tools/inquire.py` defines inquiry arguments, its schema and assignment preparation.
- `hooks/tool_approval.py` implements the before approval interceptor.

Add further tools under `tools/` and interceptors under `hooks/`, then compose
them in `_extension.py`.
