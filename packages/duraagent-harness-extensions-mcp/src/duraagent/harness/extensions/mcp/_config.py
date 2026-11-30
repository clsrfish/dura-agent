"""Configuration contracts for the MCP client extension."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlparse

from duraagent.harness.domain._validation import Json, nonblank

from ._errors import MCPTransportError


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a positive finite number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return numeric


def _validate_string_map(
    value: object, name: str, *, allow_empty_values: bool = True
) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object of string values")
    validated: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} keys must be nonblank strings")
        if not isinstance(item, str):
            raise ValueError(f"{name} values must be strings")
        if not allow_empty_values and not item.strip():
            raise ValueError(f"{name} values must be nonblank strings")
        validated[key] = item
    return validated


def _validate_string_list(
    value: object, name: str, *, allow_empty_items: bool = False
) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{name} entries must be strings")
        if not allow_empty_items and not item.strip():
            raise ValueError(f"{name} entries must be nonblank strings")
        result.append(item)
    return result


@dataclass(frozen=True, kw_only=True)
class MCPServerConfig:
    """Configuration for a single MCP server connection."""

    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    env_vars: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    header_env: dict[str, str] = field(default_factory=dict)
    tool_prefix: str | None = None
    allowed_tools: list[str] | None = None
    denied_tools: list[str] = field(default_factory=list)
    startup_timeout_seconds: float | int = 30.0
    request_timeout_seconds: float | int = 60.0

    def __post_init__(self) -> None:
        nonblank(self.name, "server name")
        if self.transport not in ("stdio", "http"):
            raise ValueError("transport must be 'stdio' or 'http'")

        args = _validate_string_list(self.args, "args", allow_empty_items=True)
        env = _validate_string_map(self.env, "env")
        env_vars = _validate_string_map(self.env_vars, "env_vars", allow_empty_values=False)
        headers = _validate_string_map(self.headers, "headers")
        header_env = _validate_string_map(self.header_env, "header_env", allow_empty_values=False)
        if set(env) & set(env_vars):
            overlap = ", ".join(sorted(set(env) & set(env_vars)))
            raise ValueError(f"env and env_vars must not define the same keys: {overlap}")
        if set(headers) & set(header_env):
            overlap = ", ".join(sorted(set(headers) & set(header_env)))
            raise ValueError(f"headers and header_env must not define the same keys: {overlap}")
        denied_tools = _validate_string_list(self.denied_tools, "denied_tools")
        allowed_tools = (
            None
            if self.allowed_tools is None
            else _validate_string_list(self.allowed_tools, "allowed_tools")
        )
        startup_timeout = _positive_float(self.startup_timeout_seconds, "startup_timeout_seconds")
        request_timeout = _positive_float(self.request_timeout_seconds, "request_timeout_seconds")

        if self.tool_prefix is not None and not isinstance(self.tool_prefix, str):
            raise ValueError("tool_prefix must be a string or None")
        if self.cwd is not None:
            nonblank(self.cwd, "cwd")
            if "\0" in self.cwd:
                raise ValueError("cwd must not contain NUL bytes")

        if self.transport == "stdio":
            if self.command is None:
                raise ValueError("stdio MCP server requires a nonblank command")
            nonblank(self.command, "command")
            if "\0" in self.command:
                raise ValueError("command must not contain NUL bytes")
            if self.url is not None:
                raise ValueError("stdio MCP server must not set url")
        else:
            if self.url is None:
                raise ValueError("http MCP server requires a valid http(s) url")
            nonblank(self.url, "url")
            parsed = urlparse(self.url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"http MCP server url must be http or https: {self.url!r}")
            if self.command is not None:
                raise ValueError("http MCP server must not set command")

        object.__setattr__(self, "args", args)
        object.__setattr__(self, "env", env)
        object.__setattr__(self, "env_vars", env_vars)
        object.__setattr__(self, "headers", headers)
        object.__setattr__(self, "header_env", header_env)
        object.__setattr__(self, "allowed_tools", allowed_tools)
        object.__setattr__(self, "denied_tools", denied_tools)
        object.__setattr__(self, "startup_timeout_seconds", startup_timeout)
        object.__setattr__(self, "request_timeout_seconds", request_timeout)

    def resolved_prefix(self) -> str:
        """Return the tool-name prefix applied to tools discovered from this server."""
        if self.tool_prefix is None:
            return f"{self.name}__"
        return self.tool_prefix

    def resolve_env(self) -> dict[str, str]:
        """Resolve child-process environment, expanding env_vars from os.environ."""
        resolved = dict(os.environ)
        resolved.update(self.env)
        for target_key, host_var in self.env_vars.items():
            value = os.environ.get(host_var)
            if value is None:
                raise MCPTransportError(
                    f"MCP server {self.name!r} requires environment variable {host_var!r} "
                    f"for env key {target_key!r}"
                )
            resolved[target_key] = value
        return resolved

    def resolve_headers(self) -> dict[str, str]:
        """Resolve HTTP headers, expanding header_env from os.environ."""
        resolved = dict(self.headers)
        for header_name, host_var in self.header_env.items():
            value = os.environ.get(host_var)
            if value is None:
                raise MCPTransportError(
                    f"MCP server {self.name!r} requires environment variable {host_var!r} "
                    f"for header {header_name!r}"
                )
            resolved[header_name] = value
        return resolved

    def public_config(self) -> dict[str, Json]:
        """Return session-bindable configuration omitting secret env/header values."""
        config: dict[str, Json] = {
            "name": self.name,
            "transport": self.transport,
            "tool_prefix": self.tool_prefix,
            "allowed_tools": list(self.allowed_tools) if self.allowed_tools is not None else None,
            "denied_tools": list(self.denied_tools),
            "startup_timeout_seconds": self.startup_timeout_seconds,
            "request_timeout_seconds": self.request_timeout_seconds,
        }
        if self.transport == "stdio":
            config["command"] = self.command
            config["args"] = list(self.args)
            config["cwd"] = self.cwd
            if self.env_vars:
                config["env_vars"] = dict(self.env_vars)
        else:
            config["url"] = self.url
            if self.header_env:
                config["header_env"] = dict(self.header_env)
        return config


@dataclass(frozen=True, kw_only=True)
class MCPRegistryServerConfig:
    """Secret-free MCP server configuration for ExtensionRegistry persistence."""

    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    header_env: dict[str, str] = field(default_factory=dict)
    tool_prefix: str | None = None
    allowed_tools: list[str] | None = None
    denied_tools: list[str] = field(default_factory=list)
    startup_timeout_seconds: float | int = 30.0
    request_timeout_seconds: float | int = 60.0

    def __post_init__(self) -> None:
        validated = self.to_server_config()
        object.__setattr__(self, "args", list(validated.args))
        object.__setattr__(self, "env_vars", dict(validated.env_vars))
        object.__setattr__(self, "header_env", dict(validated.header_env))
        object.__setattr__(
            self,
            "allowed_tools",
            None if validated.allowed_tools is None else list(validated.allowed_tools),
        )
        object.__setattr__(self, "denied_tools", list(validated.denied_tools))
        object.__setattr__(self, "startup_timeout_seconds", validated.startup_timeout_seconds)
        object.__setattr__(self, "request_timeout_seconds", validated.request_timeout_seconds)

    def to_server_config(self) -> MCPServerConfig:
        return MCPServerConfig(
            name=self.name,
            transport=self.transport,
            command=self.command,
            args=list(self.args),
            env_vars=dict(self.env_vars),
            cwd=self.cwd,
            url=self.url,
            header_env=dict(self.header_env),
            tool_prefix=self.tool_prefix,
            allowed_tools=None if self.allowed_tools is None else list(self.allowed_tools),
            denied_tools=list(self.denied_tools),
            startup_timeout_seconds=self.startup_timeout_seconds,
            request_timeout_seconds=self.request_timeout_seconds,
        )


@dataclass(frozen=True, kw_only=True)
class MCPRegistryConfig:
    """Secret-free MCP extension configuration for ExtensionRegistry persistence."""

    servers: list[MCPRegistryServerConfig] = field(default_factory=list)
    client_name: str = "duraagent-mcp"
    client_version: str = "0.1.0"

    def __post_init__(self) -> None:
        nonblank(self.client_name, "client_name")
        nonblank(self.client_version, "client_version")
        if not isinstance(self.servers, list):
            raise ValueError("servers must be a list of MCPRegistryServerConfig")
        validated: list[MCPRegistryServerConfig] = []
        seen_names: set[str] = set()
        for server in self.servers:
            if not isinstance(server, MCPRegistryServerConfig):
                raise ValueError("Each server entry must be an MCPRegistryServerConfig")
            if server.name in seen_names:
                raise ValueError(f"Duplicate MCP server name: {server.name!r}")
            seen_names.add(server.name)
            validated.append(server)
        object.__setattr__(self, "servers", validated)

    def to_mcp_config(self) -> MCPConfig:
        return MCPConfig(
            servers=[server.to_server_config() for server in self.servers],
            client_name=self.client_name,
            client_version=self.client_version,
        )


@dataclass(frozen=True, kw_only=True)
class MCPConfig:
    """Configuration for the MCP client extension."""

    servers: list[MCPServerConfig] = field(default_factory=list)
    client_name: str = "duraagent-mcp"
    client_version: str = "0.1.0"

    def __post_init__(self) -> None:
        nonblank(self.client_name, "client_name")
        nonblank(self.client_version, "client_version")
        if not isinstance(self.servers, list):
            raise ValueError("servers must be a list of MCPServerConfig")
        validated: list[MCPServerConfig] = []
        seen_names: set[str] = set()
        for server in self.servers:
            if not isinstance(server, MCPServerConfig):
                raise ValueError("Each server entry must be an MCPServerConfig")
            if server.name in seen_names:
                raise ValueError(f"Duplicate MCP server name: {server.name!r}")
            seen_names.add(server.name)
            validated.append(server)
        object.__setattr__(self, "servers", validated)

    def public_config(self) -> dict[str, Json]:
        return {
            "servers": [server.public_config() for server in self.servers],
            "client_name": self.client_name,
            "client_version": self.client_version,
        }
