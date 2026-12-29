"""Declarative TOML configuration schema, env-var expansion, and validation for Service."""

from __future__ import annotations

import json
import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, get_args

from yarl import URL

from duraagent.harness.domain import (
    Event,
    ExternalInputEvent,
    ModelSettings,
    SessionChoices,
    UserInputEvent,
)
from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.extensions.api import ExtensionConfigOverride, typed_value
from duraagent.harness.runtime import InboxBatchPolicy, WakePolicy

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 30.0
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_PROFILE_NAME = "default"
DEFAULT_TOKEN_ENV = "DURA_AGENT_TOKEN"

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_TOKEN_RE = re.compile(r"\$\$|\$\{([^}]*)\}")
_UNCLOSED_ENV_RE = re.compile(r"(?<!\$)\$\{[^}]*$")

_FORBIDDEN_SECRET_KEYS = frozenset({"token", "auth_token", "service_token", "api_key", "secret"})

_TOP_LEVEL_KEYS = frozenset(
    {
        "service",
        "profiles",
        "storage",
        "session",
        "inbox",
        "approval",
        "workspace",
        "providers",
        "mcp",
        "extensions",
        "bridge",
    }
)
_PROFILE_KEYS = frozenset(
    {
        "storage",
        "session",
        "inbox",
        "approval",
        "workspace",
        "providers",
        "mcp",
        "extensions",
    }
)
_SERVICE_KEYS = frozenset(
    {
        "host",
        "port",
        "allowed_origins",
        "shutdown_timeout_seconds",
        "waiting_call_timeout_seconds",
        "log_level",
        "default_profile",
        "auth",
        "web_dir",
    }
)
_AUTH_KEYS = frozenset({"token_env", "required"})
_STORAGE_KEYS = frozenset({"data_dir", "backend", "options"})
_INBOX_KEYS = frozenset({"debounce_seconds", "max_wait_seconds", "wake_rules"})
_INBOX_WAKE_RULE_KEYS = frozenset({"event_type", "source", "name", "wake"})
_INBOX_WAKE_VALUES = frozenset(get_args(WakePolicy.__value__))
_INBOX_EVENT_TYPES = frozenset({"user", "external"})
_APPROVAL_KEYS = frozenset({"require_approval", "default_action", "rules"})
_APPROVAL_ACTIONS = frozenset({"allow", "ask", "deny"})
_APPROVAL_RULE_KEYS = frozenset({"action", "tool", "match", "reason"})
_WORKSPACE_KEYS = frozenset(
    {
        "root",
        "default_timeout_seconds",
        "max_timeout_seconds",
        "max_output_chars",
        "max_file_bytes",
        "max_results",
        "shell_executable",
        "sandbox",
        "sandbox_allow_network",
        "sandbox_options",
    }
)
_MCP_KEYS = frozenset({"servers"})

_PROVIDER_SPECS: dict[str, tuple[str, frozenset[str]]] = {
    "openai": (
        "providers.openai",
        frozenset(
            {
                "type",
                "provider_id",
                "vendor",
                "base_url",
                "api_key_env",
                "organization",
                "models",
                "headers",
                "timeout",
            }
        ),
    ),
    "openai-compatible": (
        "providers.openai-compatible",
        frozenset(
            {
                "type",
                "provider_id",
                "vendor",
                "base_url",
                "api_key_env",
                "organization",
                "models",
                "headers",
                "timeout",
            }
        ),
    ),
    "anthropic": (
        "providers.anthropic",
        frozenset(
            {
                "type",
                "provider_id",
                "vendor",
                "base_url",
                "api_key_env",
                "anthropic_version",
                "max_tokens",
                "models",
                "headers",
                "timeout",
            }
        ),
    ),
    "github-copilot": (
        "github-copilot",
        frozenset({"type", "provider_id", "timeout", "instances"}),
    ),
}

_EXTENSION_ID_ALIASES: dict[str, str] = {
    "skills": "builtin.skills",
    "compaction": "builtin.compaction",
    "retry": "builtin.retry",
    "subagents": "builtin.subagents",
    "telemetry": "builtin.telemetry",
    "triggers": "builtin.triggers",
    "memory": "builtin.memory",
    "session": "builtin.session",
}


class ConfigError(ValueError):
    """Actionable configuration error pointing to the failing key path."""

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.message = message
        self.path = path
        self.hint = hint
        parts = [f"config error at {path}: {message}" if path else f"config error: {message}"]
        if hint:
            parts.append(f"(hint: {hint})")
        super().__init__(" ".join(parts))


def normalize_origin(origin: str) -> str:
    """Validate and canonicalize an explicit http/https browser origin."""
    if (
        not isinstance(origin, str)
        or not origin
        or "://" not in origin
        or any(ch.isspace() for ch in origin)
        or any(ch in origin for ch in ("*", "?", "#", "\\"))
    ):
        raise ValueError(f"Invalid allowed origin: {origin!r}")
    parsed = URL(origin)
    authority = origin.split("://", 1)[1]
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.host
        or parsed.raw_user is not None
        or parsed.raw_password is not None
        or "@" in authority
        or "/" in authority
        or parsed.raw_path != "/"
        or parsed.raw_query_string
        or parsed.raw_fragment
        or (parsed.port is not None and parsed.port <= 0)
    ):
        raise ValueError(f"Invalid allowed origin: {origin!r}")
    return str(parsed.origin())


def normalize_allowed_origins(origins: Sequence[str]) -> frozenset[str]:
    if isinstance(origins, str):
        raise ValueError("allowed_origins must be a sequence of origin strings")
    return frozenset(normalize_origin(origin) for origin in origins)


def is_loopback_host(host: str) -> bool:
    return host.strip().lower() in _LOOPBACK_HOSTS


def expand_env_string(value: str, env: Mapping[str, str], *, path: str) -> str:
    """Expand ${VAR} and ${VAR:-default} references (and $$ escapes) in a string."""
    if _UNCLOSED_ENV_RE.search(value):
        raise ConfigError(
            "Unclosed environment variable placeholder",
            path=path,
            hint="Use ${VAR_NAME}, ${VAR_NAME:-default}, or $$ for a literal '$'",
        )

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token == "$$":
            return "$"
        expr = match.group(1)
        if ":-" in expr:
            var_name, default = expr.split(":-", 1)
            has_default = True
        else:
            var_name, default = expr, ""
            has_default = False
        if not _ENV_VAR_NAME_RE.match(var_name):
            raise ConfigError(
                f"Invalid environment variable name {var_name!r}",
                path=path,
                hint="Environment variable names must match [A-Za-z_][A-Za-z0-9_]*",
            )
        resolved = env.get(var_name)
        if resolved is not None and resolved != "":
            return resolved
        if has_default:
            return default
        raise ConfigError(
            f"Environment variable '{var_name}' is not set",
            path=path,
            hint=f"Export {var_name} or supply a fallback with ${{{var_name}:-default}}",
        )

    return _ENV_TOKEN_RE.sub(_replace, value)


def _expand_env_tree(value: Any, env: Mapping[str, str], *, path: str) -> Any:
    if isinstance(value, str):
        return expand_env_string(value, env, path=path)
    if isinstance(value, list):
        return [
            _expand_env_tree(item, env, path=f"{path}[{idx}]") for idx, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return {
            key: _expand_env_tree(item, env, path=f"{path}.{key}" if path else str(key))
            for key, item in value.items()
        }
    return value


def _check_unknown_keys(
    table: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    path: str,
) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown field(s): {', '.join(unknown)}",
            path=path,
            hint=f"Allowed fields: {', '.join(sorted(allowed))}",
        )


def _require_table(value: Any, *, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError("Expected a TOML table", path=path)
    return value


def _require_nonblank_str(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("Expected a non-empty string", path=path)
    return value


def _require_bool(value: Any, *, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError("Expected a boolean", path=path)
    return value


def _require_positive_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError("Expected a positive number", path=path)
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ConfigError("Expected a positive finite number", path=path)
    return numeric


def _require_nonnegative_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError("Expected a non-negative number", path=path)
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ConfigError("Expected a non-negative finite number", path=path)
    return numeric


@dataclass(frozen=True)
class _InboxWakeRule:
    wake: WakePolicy
    event_type: Literal["user", "external"] | None = None
    source: str | None = None
    name: str | None = None

    def matches(self, event: Event) -> bool:
        if not isinstance(event, UserInputEvent | ExternalInputEvent):
            return False
        if self.event_type == "user":
            return isinstance(event, UserInputEvent)
        if self.event_type == "external" or self.source is not None or self.name is not None:
            if not isinstance(event, ExternalInputEvent):
                return False
            if self.source is not None and event.source != self.source:
                return False
            return self.name is None or event.name == self.name
        return True


def _parse_inbox_wake_rules(raw_rules: Any, *, path: str) -> tuple[_InboxWakeRule, ...]:
    if not isinstance(raw_rules, list):
        raise ConfigError(
            "wake_rules must be an array of rule tables ([[inbox.wake_rules]])",
            path=path,
        )
    rules: list[_InboxWakeRule] = []
    for idx, item in enumerate(raw_rules):
        rule_path = f"{path}[{idx}]"
        rule_table = _require_table(item, path=rule_path)
        _check_unknown_keys(rule_table, _INBOX_WAKE_RULE_KEYS, path=rule_path)
        raw_wake = rule_table.get("wake")
        if not isinstance(raw_wake, str) or raw_wake not in _INBOX_WAKE_VALUES:
            raise ConfigError(
                "wake must be one of 'immediate', 'batch', or 'passive'",
                path=f"{rule_path}.wake",
            )
        wake: WakePolicy = raw_wake  # type: ignore[assignment]
        event_type: Literal["user", "external"] | None = None
        if "event_type" in rule_table:
            raw_type = rule_table["event_type"]
            if not isinstance(raw_type, str) or raw_type not in _INBOX_EVENT_TYPES:
                raise ConfigError(
                    "event_type must be 'user' or 'external'",
                    path=f"{rule_path}.event_type",
                )
            event_type = raw_type  # type: ignore[assignment]
        source = (
            _require_nonblank_str(rule_table["source"], path=f"{rule_path}.source")
            if "source" in rule_table
            else None
        )
        name = (
            _require_nonblank_str(rule_table["name"], path=f"{rule_path}.name")
            if "name" in rule_table
            else None
        )
        if event_type == "user" and (source is not None or name is not None):
            raise ConfigError(
                "source and name filters only apply to external events",
                path=rule_path,
            )
        rules.append(_InboxWakeRule(wake=wake, event_type=event_type, source=source, name=name))
    return tuple(rules)


def _parse_inbox_policy(raw: dict[str, Any], *, path: str) -> InboxBatchPolicy:
    _check_unknown_keys(raw, _INBOX_KEYS, path=path)
    debounce_seconds = (
        _require_nonnegative_float(raw["debounce_seconds"], path=f"{path}.debounce_seconds")
        if "debounce_seconds" in raw
        else 0.0
    )
    max_wait_seconds = (
        _require_nonnegative_float(raw["max_wait_seconds"], path=f"{path}.max_wait_seconds")
        if "max_wait_seconds" in raw
        else None
    )
    wake_classifier = None
    if "wake_rules" in raw:
        rules = _parse_inbox_wake_rules(raw["wake_rules"], path=f"{path}.wake_rules")
        if rules:

            def _classify(event: Event) -> WakePolicy | None:
                for rule in rules:
                    if rule.matches(event):
                        return rule.wake
                return None

            wake_classifier = _classify
    try:
        return InboxBatchPolicy(
            debounce_seconds=debounce_seconds,
            max_wait_seconds=max_wait_seconds,
            wake_classifier=wake_classifier,
        )
    except ValueError as error:
        raise ConfigError(str(error), path=path) from error


def _resolve_path(raw: str, *, base_dir: Path) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve(strict=False)
    return candidate


@dataclass(frozen=True)
class AuthConfig:
    """Bearer token authentication settings backed by an environment variable."""

    token_env: str | None = DEFAULT_TOKEN_ENV
    required: bool = False

    def resolve_token(
        self,
        env: Mapping[str, str],
        *,
        host: str = DEFAULT_HOST,
    ) -> str | None:
        raw_token = env.get(self.token_env, "") if self.token_env is not None else ""
        if not raw_token:
            if self.required:
                env_name = self.token_env or DEFAULT_TOKEN_ENV
                raise ConfigError(
                    f"Authentication is required but environment variable '{env_name}' is not set",
                    path="service.auth.token_env",
                    hint=f"Export {env_name} with a random secret of at least 32 characters",
                )
            if not is_loopback_host(host):
                env_name = self.token_env or DEFAULT_TOKEN_ENV
                raise ConfigError(
                    f"Non-loopback bind host {host!r} requires Bearer authentication",
                    path="service.host",
                    hint=f"Export {env_name} (at least 32 characters) or bind to 127.0.0.1",
                )
            return None
        if len(raw_token) < 32:
            env_name = self.token_env or DEFAULT_TOKEN_ENV
            raise ConfigError(
                f"Environment variable '{env_name}' must contain at least 32 characters",
                path="service.auth.token_env",
                hint=(
                    "Generate one with: "
                    "python3 -c 'import secrets; print(secrets.token_urlsafe(32))'"
                ),
            )
        return raw_token


@dataclass(frozen=True)
class ServiceSettings:
    """Daemon HTTP host settings independent of individual Runtime profiles."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    allowed_origins: tuple[str, ...] = ()
    shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
    waiting_call_timeout_seconds: float | None = None
    log_level: str = DEFAULT_LOG_LEVEL
    default_profile: str = DEFAULT_PROFILE_NAME
    auth: AuthConfig = field(default_factory=AuthConfig)
    web_dir: Path | None = None


@dataclass(frozen=True)
class RuntimeProfileConfig:
    """Resolved Runtime composition for a single named profile."""

    name: str
    data_dir: Path
    storage_backend: str = "sqlite"
    storage_options: dict[str, Json] = field(default_factory=dict)
    session: SessionChoices = field(default_factory=SessionChoices)
    inbox: InboxBatchPolicy = field(default_factory=InboxBatchPolicy)
    extensions: tuple[str, ...] = ()
    extension_config: dict[str, dict[str, Json]] = field(default_factory=dict)
    disabled_extensions: frozenset[str] = frozenset()
    referenced_env_vars: tuple[str, ...] = ()

    def extension_overrides(self) -> dict[str, ExtensionConfigOverride]:
        """Convert profile extension config and disable flags into reconciliation overrides."""
        overrides: dict[str, ExtensionConfigOverride] = {
            ext_id: ExtensionConfigOverride(enabled=True, config=dict(cfg))
            for ext_id, cfg in self.extension_config.items()
        }
        for ext_id in self.disabled_extensions:
            overrides[ext_id] = ExtensionConfigOverride(enabled=False, config={})
        return overrides


@dataclass(frozen=True)
class ServiceConfig:
    """Complete parsed Service configuration supporting single-user or multi-profile setups."""

    service: ServiceSettings
    profiles: dict[str, RuntimeProfileConfig]
    config_path: Path | None = None

    def select_profile(self, name: str | None = None) -> RuntimeProfileConfig:
        target = self.service.default_profile if name is None else name
        if target not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            raise ConfigError(
                f"Unknown profile {target!r}",
                path="profiles",
                hint=f"Available profiles: {available}",
            )
        return self.profiles[target]


def _parse_service_settings(raw: dict[str, Any], *, base_dir: Path) -> ServiceSettings:
    if not raw:
        return ServiceSettings()
    _check_unknown_keys(raw, _SERVICE_KEYS, path="service")

    host = DEFAULT_HOST
    if "host" in raw:
        host = _require_nonblank_str(raw["host"], path="service.host").strip()

    port = DEFAULT_PORT
    if "port" in raw:
        raw_port = raw["port"]
        if type(raw_port) is not int or not (1 <= raw_port <= 65535):
            raise ConfigError(
                "port must be an integer between 1 and 65535",
                path="service.port",
            )
        port = raw_port

    allowed_origins: tuple[str, ...] = ()
    if "allowed_origins" in raw:
        raw_origins = raw["allowed_origins"]
        if not isinstance(raw_origins, list) or any(
            not isinstance(item, str) for item in raw_origins
        ):
            raise ConfigError(
                "allowed_origins must be a list of explicit http/https origin strings",
                path="service.allowed_origins",
            )
        normalized: list[str] = []
        for idx, origin in enumerate(raw_origins):
            try:
                normalized.append(normalize_origin(origin))
            except ValueError as error:
                raise ConfigError(
                    str(error),
                    path=f"service.allowed_origins[{idx}]",
                    hint=(
                        "Use explicit origins like 'http://127.0.0.1:5173' with no wildcard or path"
                    ),
                ) from error
        allowed_origins = tuple(normalized)

    shutdown_timeout = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
    if "shutdown_timeout_seconds" in raw:
        shutdown_timeout = _require_positive_float(
            raw["shutdown_timeout_seconds"],
            path="service.shutdown_timeout_seconds",
        )

    waiting_call_timeout: float | None = None
    if "waiting_call_timeout_seconds" in raw:
        waiting_call_timeout = _require_positive_float(
            raw["waiting_call_timeout_seconds"],
            path="service.waiting_call_timeout_seconds",
        )

    log_level = DEFAULT_LOG_LEVEL
    if "log_level" in raw:
        candidate = (
            _require_nonblank_str(raw["log_level"], path="service.log_level").strip().upper()
        )
        if candidate not in _VALID_LOG_LEVELS:
            raise ConfigError(
                f"Unsupported log_level {candidate!r}",
                path="service.log_level",
                hint=f"Choose one of: {', '.join(sorted(_VALID_LOG_LEVELS))}",
            )
        log_level = candidate

    default_profile = DEFAULT_PROFILE_NAME
    if "default_profile" in raw:
        default_profile = _require_nonblank_str(
            raw["default_profile"], path="service.default_profile"
        ).strip()

    auth = AuthConfig()
    if "auth" in raw:
        auth_table = _require_table(raw["auth"], path="service.auth")
        for forbidden in sorted(_FORBIDDEN_SECRET_KEYS & set(auth_table)):
            raise ConfigError(
                f"Plaintext secret field '{forbidden}' is not allowed in configuration",
                path=f"service.auth.{forbidden}",
                hint=(
                    'Set token_env = "DURA_AGENT_TOKEN" and export the secret in the environment'
                ),
            )
        _check_unknown_keys(auth_table, _AUTH_KEYS, path="service.auth")
        token_env: str | None = DEFAULT_TOKEN_ENV
        if "token_env" in auth_table:
            raw_env = auth_table["token_env"]
            if raw_env == "":
                token_env = None
            else:
                token_env = _require_nonblank_str(raw_env, path="service.auth.token_env").strip()
                if not _ENV_VAR_NAME_RE.match(token_env):
                    raise ConfigError(
                        f"Invalid environment variable name {token_env!r}",
                        path="service.auth.token_env",
                        hint="Use an environment variable name like 'DURA_AGENT_TOKEN'",
                    )
        required = False
        if "required" in auth_table:
            required = _require_bool(auth_table["required"], path="service.auth.required")
        if required and token_env is None:
            raise ConfigError(
                "auth.required = true requires a non-empty token_env",
                path="service.auth.token_env",
                hint='Set token_env = "DURA_AGENT_TOKEN"',
            )
        auth = AuthConfig(token_env=token_env, required=required)

    web_dir: Path | None = None
    if "web_dir" in raw:
        raw_web_dir = _require_nonblank_str(raw["web_dir"], path="service.web_dir")
        web_dir = _resolve_path(raw_web_dir, base_dir=base_dir)

    return ServiceSettings(
        host=host,
        port=port,
        allowed_origins=allowed_origins,
        shutdown_timeout_seconds=shutdown_timeout,
        waiting_call_timeout_seconds=waiting_call_timeout,
        log_level=log_level,
        default_profile=default_profile,
        auth=auth,
        web_dir=web_dir,
    )


def _parse_session_choices(raw: dict[str, Any], *, path: str) -> SessionChoices:
    session_data = dict(raw)
    try:
        finite_json(session_data)
    except ValueError as error:
        raise ConfigError(str(error), path=path) from error
    if "model" in session_data:
        try:
            session_data["model"] = typed_value(ModelSettings, session_data["model"])
        except (TypeError, ValueError) as error:
            raise ConfigError(str(error), path=f"{path}.model") from error
    try:
        return replace(SessionChoices(), **session_data)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"Invalid session configuration: {error}", path=path) from error


def _parse_profile(
    name: str,
    raw: dict[str, Any],
    *,
    base_dir: Path,
    path_prefix: str,
) -> RuntimeProfileConfig:
    def _p(key: str) -> str:
        return f"{path_prefix}.{key}" if path_prefix else key

    _check_unknown_keys(raw, _PROFILE_KEYS, path=path_prefix or "root")

    data_dir = Path.home() / ".local" / "share" / "dura-agent"
    storage_backend = "sqlite"
    storage_options: dict[str, Json] = {}
    if "storage" in raw:
        storage_table = _require_table(raw["storage"], path=_p("storage"))
        _check_unknown_keys(storage_table, _STORAGE_KEYS, path=_p("storage"))
        if "data_dir" in storage_table:
            raw_dir = _require_nonblank_str(storage_table["data_dir"], path=_p("storage.data_dir"))
            data_dir = _resolve_path(raw_dir, base_dir=base_dir)
        if "backend" in storage_table:
            storage_backend = _require_nonblank_str(
                storage_table["backend"], path=_p("storage.backend")
            )
        if "options" in storage_table:
            raw_options = _require_table(storage_table["options"], path=_p("storage.options"))
            try:
                finite_json(raw_options)
            except ValueError as error:
                raise ConfigError(str(error), path=_p("storage.options")) from error
            storage_options = dict(raw_options)

    session = SessionChoices()
    if "session" in raw:
        session_table = _require_table(raw["session"], path=_p("session"))
        session = _parse_session_choices(session_table, path=_p("session"))

    inbox = InboxBatchPolicy()
    if "inbox" in raw:
        inbox_table = _require_table(raw["inbox"], path=_p("inbox"))
        inbox = _parse_inbox_policy(inbox_table, path=_p("inbox"))

    extension_specs: list[str] = []
    extension_config: dict[str, dict[str, Json]] = {}
    disabled_extensions: set[str] = set()
    referenced_env_vars: list[str] = []

    def _configure_extension(
        ext_id: str,
        cfg: dict[str, Json],
        *,
        register_spec: str | None = None,
    ) -> None:
        if register_spec is not None and register_spec not in extension_specs:
            extension_specs.append(register_spec)
        disabled_extensions.discard(ext_id)
        if ext_id in extension_config:
            extension_config[ext_id] = {**extension_config[ext_id], **cfg}
        else:
            extension_config[ext_id] = dict(cfg)

    # [approval]
    approval_cfg: dict[str, Json] | None = None
    if "approval" in raw:
        approval_table = _require_table(raw["approval"], path=_p("approval"))
        _check_unknown_keys(approval_table, _APPROVAL_KEYS, path=_p("approval"))
        parsed_approval: dict[str, Json] = {}
        if "require_approval" in approval_table:
            raw_tools = approval_table["require_approval"]
            if not isinstance(raw_tools, list) or any(
                not isinstance(item, str) or not item.strip() for item in raw_tools
            ):
                raise ConfigError(
                    "require_approval must be a list of non-empty tool names",
                    path=_p("approval.require_approval"),
                )
            parsed_approval["require_approval"] = list(raw_tools)
        if "default_action" in approval_table:
            raw_default = approval_table["default_action"]
            if not isinstance(raw_default, str) or raw_default not in _APPROVAL_ACTIONS:
                raise ConfigError(
                    f"default_action must be one of allow, ask, deny; got {raw_default!r}",
                    path=_p("approval.default_action"),
                )
            parsed_approval["default_action"] = raw_default
        if "rules" in approval_table:
            raw_rules = approval_table["rules"]
            if not isinstance(raw_rules, list):
                raise ConfigError(
                    "approval.rules must be an array of rule tables ([[approval.rules]])",
                    path=_p("approval.rules"),
                )
            validated_rules: list[Json] = []
            for idx, item in enumerate(raw_rules):
                rule_path = _p(f"approval.rules[{idx}]")
                rule_table = _require_table(item, path=rule_path)
                _check_unknown_keys(rule_table, _APPROVAL_RULE_KEYS, path=rule_path)
                action = rule_table.get("action")
                if not isinstance(action, str) or action not in _APPROVAL_ACTIONS:
                    raise ConfigError(
                        f"rule action must be one of allow, ask, deny; got {action!r}",
                        path=f"{rule_path}.action",
                    )
                tool = _require_nonblank_str(rule_table.get("tool"), path=f"{rule_path}.tool")
                rule_out: dict[str, Json] = {"action": action, "tool": tool}
                if "match" in rule_table:
                    match_table = _require_table(rule_table["match"], path=f"{rule_path}.match")
                    match_out: dict[str, Json] = {}
                    for arg_name, arg_pattern in match_table.items():
                        if not isinstance(arg_name, str) or not arg_name.strip():
                            raise ConfigError(
                                "match keys must be non-empty argument names",
                                path=f"{rule_path}.match",
                            )
                        if not isinstance(arg_pattern, str):
                            raise ConfigError(
                                "match patterns must be glob strings",
                                path=f"{rule_path}.match.{arg_name}",
                            )
                        match_out[arg_name] = arg_pattern
                    rule_out["match"] = match_out
                if "reason" in rule_table:
                    rule_out["reason"] = _require_nonblank_str(
                        rule_table["reason"], path=f"{rule_path}.reason"
                    )
                validated_rules.append(rule_out)
            parsed_approval["rules"] = validated_rules
        if parsed_approval:
            approval_cfg = parsed_approval
            _configure_extension("builtin", parsed_approval)

    # [workspace]
    if "workspace" in raw:
        ws_table = _require_table(raw["workspace"], path=_p("workspace"))
        _check_unknown_keys(ws_table, _WORKSPACE_KEYS, path=_p("workspace"))
        if "root" not in ws_table:
            raise ConfigError(
                "workspace.root is required when [workspace] is configured",
                path=_p("workspace.root"),
                hint='Set root = "/absolute/path/to/workspace"',
            )
        ws_cfg: dict[str, Any] = dict(ws_table)
        ws_root = _require_nonblank_str(ws_cfg["root"], path=_p("workspace.root"))
        ws_cfg["root"] = str(_resolve_path(ws_root, base_dir=base_dir))
        _configure_extension("workspace", ws_cfg)

    # [providers.<name>]
    if "providers" in raw:
        providers_table = _require_table(raw["providers"], path=_p("providers"))
        copilot_instances: list[Json] = []
        seen_provider_exts: set[str] = set()
        for prov_key, prov_raw in providers_table.items():
            prov_path = _p(f"providers.{prov_key}")
            prov_table = _require_table(prov_raw, path=prov_path)
            for forbidden in sorted(_FORBIDDEN_SECRET_KEYS & set(prov_table)):
                raise ConfigError(
                    f"Plaintext secret field '{forbidden}' is not allowed in provider config",
                    path=f"{prov_path}.{forbidden}",
                    hint='Use api_key_env = "ENV_VAR_NAME" instead of embedding secrets in TOML',
                )
            if "type" not in prov_table:
                raise ConfigError(
                    "Provider requires a 'type' field",
                    path=f"{prov_path}.type",
                    hint=f"Supported provider types: {', '.join(sorted(_PROVIDER_SPECS))}",
                )
            prov_type = _require_nonblank_str(prov_table["type"], path=f"{prov_path}.type")
            if prov_type not in _PROVIDER_SPECS:
                raise ConfigError(
                    f"Unknown provider type {prov_type!r}",
                    path=f"{prov_path}.type",
                    hint=f"Supported provider types: {', '.join(sorted(_PROVIDER_SPECS))}",
                )
            ext_id, allowed_fields = _PROVIDER_SPECS[prov_type]
            _check_unknown_keys(prov_table, allowed_fields, path=prov_path)

            if prov_type == "github-copilot":
                if "instances" in prov_table:
                    raw_instances = prov_table["instances"]
                    if not isinstance(raw_instances, list) or any(
                        not isinstance(item, dict) for item in raw_instances
                    ):
                        raise ConfigError(
                            "instances must be a list of tables",
                            path=f"{prov_path}.instances",
                        )
                    copilot_instances.extend(raw_instances)
                else:
                    instance: dict[str, Json] = {
                        "provider_id": str(prov_table.get("provider_id", prov_key)),
                    }
                    if "timeout" in prov_table:
                        instance["timeout"] = prov_table["timeout"]
                    copilot_instances.append(instance)
            else:
                if ext_id in seen_provider_exts:
                    raise ConfigError(
                        f"Duplicate provider type {prov_type!r} in profile {name!r}",
                        path=prov_path,
                        hint=f"Configure at most one '{prov_type}' provider block per profile",
                    )
                seen_provider_exts.add(ext_id)
                cfg = {k: v for k, v in prov_table.items() if k != "type"}
                cfg.setdefault("provider_id", prov_key)
                if "api_key_env" in cfg and isinstance(cfg["api_key_env"], str):
                    env_name = cfg["api_key_env"].strip()
                    if not _ENV_VAR_NAME_RE.match(env_name):
                        raise ConfigError(
                            f"Invalid environment variable name {env_name!r}",
                            path=f"{prov_path}.api_key_env",
                        )
                    referenced_env_vars.append(env_name)
                elif prov_type == "openai":
                    referenced_env_vars.append("OPENAI_API_KEY")
                elif prov_type == "anthropic":
                    referenced_env_vars.append("ANTHROPIC_API_KEY")
                _configure_extension(ext_id, cfg)

        if copilot_instances:
            _configure_extension("github-copilot", {"instances": copilot_instances})

    # [mcp] / [[mcp.servers]]
    if "mcp" in raw:
        mcp_table = _require_table(raw["mcp"], path=_p("mcp"))
        _check_unknown_keys(mcp_table, _MCP_KEYS, path=_p("mcp"))
        raw_servers = mcp_table.get("servers", [])
        if not isinstance(raw_servers, list) or any(
            not isinstance(item, dict) for item in raw_servers
        ):
            raise ConfigError(
                "mcp.servers must be a list of server tables",
                path=_p("mcp.servers"),
            )
        if raw_servers:
            for idx, server in enumerate(raw_servers):
                server_path = _p(f"mcp.servers[{idx}]")
                header_env = server.get("header_env")
                if isinstance(header_env, dict):
                    for env_name in header_env.values():
                        if isinstance(env_name, str) and _ENV_VAR_NAME_RE.match(env_name):
                            referenced_env_vars.append(env_name)
                env_vars = server.get("env_vars")
                if isinstance(env_vars, dict):
                    for env_name in env_vars.values():
                        if isinstance(env_name, str) and _ENV_VAR_NAME_RE.match(env_name):
                            referenced_env_vars.append(env_name)
                if "cwd" in server and isinstance(server["cwd"], str):
                    server = {**server, "cwd": str(_resolve_path(server["cwd"], base_dir=base_dir))}
                    raw_servers[idx] = server
                if not isinstance(server.get("name"), str) or not server["name"].strip():
                    raise ConfigError("MCP server requires a non-empty 'name'", path=server_path)
            _configure_extension("mcp", {"servers": raw_servers})

    # [extensions.<name>]
    if "extensions" in raw:
        exts_table = _require_table(raw["extensions"], path=_p("extensions"))
        for ext_key, ext_raw in exts_table.items():
            ext_path = _p(f"extensions.{ext_key}")
            ext_table = _require_table(ext_raw, path=ext_path)
            for forbidden in sorted(_FORBIDDEN_SECRET_KEYS & set(ext_table)):
                raise ConfigError(
                    f"Plaintext secret field '{forbidden}' is not allowed in extension config",
                    path=f"{ext_path}.{forbidden}",
                    hint="Keep credentials in environment variables rather than extension config",
                )
            enabled = True
            if "enabled" in ext_table:
                enabled = _require_bool(ext_table["enabled"], path=f"{ext_path}.enabled")

            has_register = "register" in ext_table
            if has_register:
                reg_spec = _require_nonblank_str(ext_table["register"], path=f"{ext_path}.register")
                ext_id = str(ext_table.get("id", ext_key))
            else:
                if ":" in ext_key:
                    raise ConfigError(
                        f"Invalid extension id {ext_key!r}",
                        path=ext_path,
                        hint=(
                            "Use the extension id as the table name, or set "
                            'register = "module:register" for an unpackaged local extension'
                        ),
                    )
                reg_spec = None
                ext_id = _EXTENSION_ID_ALIASES.get(ext_key, str(ext_table.get("id", ext_key)))

            if not enabled:
                extension_config.pop(ext_id, None)
                disabled_extensions.add(ext_id)
                continue

            if "config" in ext_table:
                extra_keys = set(ext_table) - {"register", "enabled", "id", "config"}
                if extra_keys:
                    joined = ", ".join(sorted(extra_keys))
                    raise ConfigError(
                        f"Cannot mix 'config' table with inline keys: {joined}",
                        path=ext_path,
                    )
                cfg = dict(_require_table(ext_table["config"], path=f"{ext_path}.config"))
            else:
                cfg = {k: v for k, v in ext_table.items() if k not in {"register", "enabled", "id"}}

            if ext_id == "builtin" and approval_cfg is not None:
                overlap = sorted(set(approval_cfg) & set(cfg))
                if overlap:
                    key = overlap[0]
                    raise ConfigError(
                        f"{key} is defined in both [approval] and [extensions.builtin]",
                        path=f"{ext_path}.{key}",
                        hint=f"Define {key} in [approval] only",
                    )
            if ext_id == "builtin.skills" and isinstance(cfg.get("roots"), list):
                cfg["roots"] = [
                    str(_resolve_path(item, base_dir=base_dir)) if isinstance(item, str) else item
                    for item in cfg["roots"]
                ]
            if ext_id in {"builtin.memory", "builtin.triggers"} and isinstance(
                cfg.get("db_path"), str
            ):
                cfg["db_path"] = str(_resolve_path(cfg["db_path"], base_dir=base_dir))
            if ext_id == "workspace" and isinstance(cfg.get("root"), str):
                cfg["root"] = str(_resolve_path(cfg["root"], base_dir=base_dir))
            if ext_id == "builtin.subagents" and isinstance(cfg.get("worktree_base_dir"), str):
                cfg["worktree_base_dir"] = str(
                    _resolve_path(cfg["worktree_base_dir"], base_dir=base_dir)
                )
            _configure_extension(ext_id, cfg, register_spec=reg_spec)

    try:
        finite_json(extension_config)
    except ValueError as error:
        raise ConfigError(str(error), path=_p("extensions")) from error

    return RuntimeProfileConfig(
        name=name,
        data_dir=data_dir,
        storage_backend=storage_backend,
        storage_options=storage_options,
        session=session,
        inbox=inbox,
        extensions=tuple(extension_specs),
        extension_config=extension_config,
        disabled_extensions=frozenset(disabled_extensions),
        referenced_env_vars=tuple(dict.fromkeys(referenced_env_vars)),
    )


def parse_toml_config(
    text: str,
    *,
    base_dir: Path,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ServiceConfig:
    """Parse, expand environment variables, and validate a duraagent.toml document."""
    effective_env = os.environ if env is None else env
    try:
        raw_data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Invalid TOML syntax: {error}") from error

    if not isinstance(raw_data, dict):
        raise ConfigError("Top-level TOML document must be a table")

    _check_unknown_keys(raw_data, _TOP_LEVEL_KEYS, path="")
    if "bridge" in raw_data:
        _require_table(raw_data["bridge"], path="bridge")
    expanded = _expand_env_tree(
        {k: v for k, v in raw_data.items() if k != "bridge"},
        effective_env,
        path="",
    )

    service_raw = expanded.get("service", {})
    service = _parse_service_settings(
        _require_table(service_raw, path="service"),
        base_dir=base_dir,
    )

    top_level_profile_data = {k: v for k, v in expanded.items() if k in _PROFILE_KEYS}
    profiles: dict[str, RuntimeProfileConfig] = {}

    if "profiles" in expanded:
        profiles_raw = _require_table(expanded["profiles"], path="profiles")
        if not profiles_raw:
            raise ConfigError(
                "[profiles] must define at least one named profile",
                path="profiles",
                hint="Define [profiles.default] or remove the empty [profiles] table",
            )
        if top_level_profile_data:
            overlap = ", ".join(sorted(top_level_profile_data))
            raise ConfigError(
                f"Cannot mix top-level runtime section(s) ({overlap}) with [profiles.*]",
                path="profiles",
                hint="Move runtime sections inside [profiles.<name>] tables",
            )
        for profile_name, profile_raw in profiles_raw.items():
            profile_table = _require_table(profile_raw, path=f"profiles.{profile_name}")
            profiles[profile_name] = _parse_profile(
                profile_name,
                profile_table,
                base_dir=base_dir,
                path_prefix=f"profiles.{profile_name}",
            )
        if service.default_profile not in profiles:
            if len(profiles) == 1 and "default_profile" not in service_raw:
                sole_profile = next(iter(profiles))
                service = replace(service, default_profile=sole_profile)
            else:
                available = ", ".join(sorted(profiles))
                raise ConfigError(
                    f"service.default_profile {service.default_profile!r} not found in [profiles]",
                    path="service.default_profile",
                    hint=f"Set default_profile to one of: {available}",
                )
    else:
        profiles[service.default_profile] = _parse_profile(
            service.default_profile,
            top_level_profile_data,
            base_dir=base_dir,
            path_prefix="",
        )

    return ServiceConfig(service=service, profiles=profiles, config_path=config_path)


def load_toml_config(
    path: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> ServiceConfig:
    """Load and validate a duraagent.toml file from disk."""
    resolved = path.expanduser()
    try:
        text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigError(
            f"Configuration file not found: {resolved}",
            hint="Pass an existing duraagent.toml file via --config PATH",
        ) from error
    except OSError as error:
        raise ConfigError(f"Unable to read configuration file {resolved}: {error}") from error
    return parse_toml_config(
        text,
        base_dir=resolved.resolve(strict=False).parent,
        config_path=resolved,
        env=env,
    )


def render_initial_toml(
    *,
    provider: str = "openai",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    data_dir: str = "~/.local/share/dura-agent",
    workspace_root: str | None = None,
    web_dir: str | None = None,
) -> str:
    """Render a starter duraagent.toml document that passes validation out of the box."""
    if provider not in _PROVIDER_SPECS:
        supported = ", ".join(sorted(_PROVIDER_SPECS))
        raise ConfigError(
            f"Unknown provider type {provider!r}",
            path="providers",
            hint=f"Supported provider types: {supported}",
        )
    if not (1 <= port <= 65535):
        raise ConfigError("port must be an integer between 1 and 65535", path="service.port")

    lines = [
        "[service]",
        f"host = {json.dumps(host)}",
        f"port = {port}",
        'log_level = "INFO"',
    ]
    if web_dir is not None:
        lines.append(f"web_dir = {json.dumps(web_dir)}")
    lines.extend(
        [
            "",
            "[service.auth]",
            f"token_env = {json.dumps(DEFAULT_TOKEN_ENV)}",
            "required = false",
            "",
            "[storage]",
            f"data_dir = {json.dumps(data_dir)}",
            "",
            "[approval]",
            'require_approval = ["run_shell", "write_file"]',
            "",
        ]
    )
    if workspace_root is not None:
        lines.extend(
            [
                "[workspace]",
                f"root = {json.dumps(workspace_root)}",
                "",
            ]
        )

    if provider == "openai":
        lines.extend(
            [
                "[providers.openai]",
                'type = "openai"',
                'api_key_env = "OPENAI_API_KEY"',
                "",
            ]
        )
    elif provider == "anthropic":
        lines.extend(
            [
                "[providers.anthropic]",
                'type = "anthropic"',
                'api_key_env = "ANTHROPIC_API_KEY"',
                "",
            ]
        )
    elif provider == "openai-compatible":
        lines.extend(
            [
                "[providers.local]",
                'type = "openai-compatible"',
                'base_url = "http://127.0.0.1:11434/v1"',
                'api_key_env = "OPENAI_API_KEY"',
                "",
            ]
        )
    elif provider == "github-copilot":
        lines.extend(
            [
                "[providers.copilot]",
                'type = "github-copilot"',
                "",
            ]
        )

    lines.extend(
        [
            "[extensions.builtin]",
            "enabled = true",
            "",
        ]
    )
    return "\n".join(lines)
