# MCP client extension

`duraagent-harness-extensions-mcp` connects to configured Model Context Protocol (MCP)
servers over `stdio` or Streamable HTTP, discovers tools dynamically during extension
startup, and exposes them to DuraAgent Harness Sessions.

## Capabilities

- **Transports**: JSON-RPC 2.0 over `stdio` child processes and Streamable HTTP (`application/json` and `text/event-stream`).
- **Lifecycle**: Connects and discovers paginated `tools/list` entries in `Extension.start`; closes sessions and terminates child processes in `Extension.stop`.
- **Tool scoping**: Default `server_name__tool_name` prefixing (configurable via `tool_prefix`), plus `allowed_tools` and `denied_tools` filters.
- **Execution safety**: Honors `ToolContext.cancelled` and per-server request timeouts, integrates with `builtin` `ToolApproval`, and supports non-breaking tool metadata evolution across Session restarts.

## Registration and configuration

Register with the [Service](../duraagent-services/README.md) using
`--extension duraagent.harness.extensions.mcp:register` and a configuration entry:

```json
{
  "extensions": {
    "mcp": {
      "servers": [
        {
          "name": "docs",
          "transport": "stdio",
          "command": "python",
          "args": ["-m", "my_mcp_server"],
          "request_timeout_seconds": 30.0
        },
        {
          "name": "remote",
          "transport": "http",
          "url": "http://127.0.0.1:8080/mcp",
          "header_env": {
            "Authorization": "MCP_REMOTE_AUTH"
          }
        }
      ]
    }
  }
}
```

For direct embedding with `builtin` tool approval:

```python
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.mcp import MCPConfig, MCPServerConfig, mcp

extension = mcp(
    MCPConfig(
        servers=[
            MCPServerConfig(
                name="docs",
                transport="stdio",
                command="python",
                args=["-m", "my_mcp_server"],
            )
        ]
    )
)
extensions = (extension, builtin(require_approval=("docs__write_doc",)))
```

## Further reading

- [Extension API and configuration](src/duraagent/harness/extensions/mcp/__init__.py)
- [Builtin approval extension](../duraagent-harness-extensions-builtin/README.md)
- [Harness extension contracts](../duraagent-harness/README.md)
