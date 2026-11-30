# Local workspace tools extension

`duraagent-harness-extensions-workspace` provides local file, search, and shell tools
confined to a configured workspace root. Harness does not install this extension
implicitly.

## Capabilities

| Tool | Purpose |
| --- | --- |
| `read_file` | Read UTF-8 file contents with line numbers and optional `offset`/`limit` |
| `write_file` | Create or overwrite a UTF-8 file inside the workspace root |
| `edit_file` | Replace a unique (or `replace_all`) substring in an existing UTF-8 file |
| `glob_files` | Find files under the workspace root by glob pattern |
| `grep_text` | Search text or regular expressions across workspace files |
| `run_shell` | Run a shell command confined to the workspace with timeout and cancellation |

An `after` tool-call interceptor (`workspace-output-truncation`) enforces the
configured `max_output_chars` ceiling on tool reports.

## Registration and configuration

Register with the [Service](../duraagent-services/README.md) using
`--extension duraagent.harness.extensions.workspace:register` and a configuration
entry:

```json
{
  "extensions": {
    "workspace": {
      "root": "/absolute/path/to/workspace",
      "default_timeout_seconds": 30.0,
      "max_timeout_seconds": 300.0,
      "max_output_chars": 32000,
      "max_file_bytes": 1048576,
      "max_results": 200
    }
  }
}
```

For direct embedding with `builtin` tool approval:

```python
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.workspace import WRITE_TOOL_NAMES, WorkspaceConfig, workspace

extensions = (
    workspace(WorkspaceConfig(root="/absolute/path/to/workspace")),
    builtin(require_approval=WRITE_TOOL_NAMES),
)
```

## Further reading

- [Extension API and configuration](src/duraagent/harness/extensions/workspace/__init__.py)
- [Builtin approval extension](../duraagent-harness-extensions-builtin/README.md)
- [Harness extension contracts](../duraagent-harness/README.md)
