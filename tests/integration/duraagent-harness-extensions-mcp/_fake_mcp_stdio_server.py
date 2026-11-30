"""Minimal standalone stdio MCP server used by integration tests."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def _write(message: dict) -> None:
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _tools_for_variant(variant: str) -> list[dict]:
    echo_description = (
        "Echo a message with an optional prefix (v2 improved description)."
        if variant == "v2"
        else "Echo a message with an optional prefix (v1)."
    )
    tools = [
        {
            "name": "echo",
            "description": echo_description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                    "prefix": {"type": "string"},
                },
                "required": ["message"],
                "additionalProperties": False,
            },
        },
        {
            "name": "write_note",
            "description": "Append a note to the configured note file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                },
                "required": ["note"],
                "additionalProperties": False,
            },
        },
        {
            "name": "slow",
            "description": "Sleep for the requested number of seconds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number"},
                },
                "required": ["seconds"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fail_tool",
            "description": "Return an MCP tool-level error.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]
    if variant == "v2":
        tools.append(
            {
                "name": "extra_tool",
                "description": "Added in server v2.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            }
        )
    return tools


def main() -> None:
    variant = os.environ.get("MCP_TEST_VARIANT", "v1")
    note_file = os.environ.get("MCP_TEST_NOTE_FILE")
    pid_file = os.environ.get("MCP_TEST_PID_FILE")
    if pid_file:
        Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")

    tools = _tools_for_variant(variant)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        message = json.loads(line)
        if "id" not in message:
            # Notification (e.g. notifications/initialized or notifications/cancelled)
            continue
        req_id = message["id"]
        method = message.get("method")
        params = message.get("params") or {}

        if method == "initialize":
            _write(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-stdio-mcp", "version": variant},
                    },
                }
            )
            continue

        if method == "tools/list":
            cursor = params.get("cursor")
            if cursor is None:
                page = tools[:2]
                next_cursor = "page-2" if len(tools) > 2 else None
            else:
                page = tools[2:]
                next_cursor = None
            result: dict = {"tools": page}
            if next_cursor is not None:
                result["nextCursor"] = next_cursor
            _write({"jsonrpc": "2.0", "id": req_id, "result": result})
            continue

        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name == "echo":
                prefix = arguments.get("prefix")
                text = f"{prefix}{arguments['message']}" if prefix else str(arguments["message"])
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": text}],
                            "isError": False,
                        },
                    }
                )
                continue
            if name == "write_note":
                if note_file:
                    with Path(note_file).open("a", encoding="utf-8") as handle:
                        handle.write(str(arguments["note"]) + "\n")
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"wrote:{arguments['note']}"}],
                            "isError": False,
                        },
                    }
                )
                continue
            if name == "slow":
                time.sleep(float(arguments["seconds"]))
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": "slept"}],
                            "isError": False,
                        },
                    }
                )
                continue
            if name == "fail_tool":
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": "upstream failure"}],
                            "isError": True,
                        },
                    }
                )
                continue
            if name == "extra_tool" and variant == "v2":
                doubled = int(arguments["value"]) * 2
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": str(doubled)}],
                            "structuredContent": {"doubled": doubled},
                            "isError": False,
                        },
                    }
                )
                continue
            _write(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                }
            )
            continue

        _write(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            }
        )


if __name__ == "__main__":
    main()
