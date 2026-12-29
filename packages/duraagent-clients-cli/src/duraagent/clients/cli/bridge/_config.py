"""Declarative TOML configuration parser and secret-safe env resolution for the channel bridge."""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._signature import DEFAULT_SIGNATURE_HEADER

DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 8766
DEFAULT_SERVICE_URL = "http://127.0.0.1:8765"
DEFAULT_SERVICE_TOKEN_ENV = "DURA_AGENT_TOKEN"
DEFAULT_TELEGRAM_API_BASE_URL = "https://api.telegram.org"
DEFAULT_FEISHU_API_BASE_URL = "https://open.feishu.cn"

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_TOKEN_RE = re.compile(r"\$\$|\$\{([^}]*)\}")
_UNCLOSED_ENV_RE = re.compile(r"(?<!\$)\$\{[^}]*$")

_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "token",
        "auth_token",
        "service_token",
        "bot_token",
        "api_key",
        "secret",
        "signing_secret",
        "webhook_secret",
        "app_secret",
        "verification_token",
    }
)

_BRIDGE_KEYS = frozenset(
    {
        "service_url",
        "service_token_env",
        "host",
        "port",
        "state_path",
        "webhooks",
        "telegram",
        "feishu",
    }
)

_WEBHOOK_KEYS = frozenset(
    {
        "namespace",
        "signing_secret_env",
        "outbound_url",
        "signature_header",
        "allowed_senders",
        "allowed_sessions",
        "default_session_id",
        "max_timestamp_skew_seconds",
        "forward_replies",
        "timeout_seconds",
    }
)

_TELEGRAM_KEYS = frozenset(
    {
        "namespace",
        "bot_token_env",
        "webhook_secret_env",
        "api_base_url",
        "allowed_user_ids",
        "allowed_chat_ids",
        "allowed_sessions",
        "default_chat_id",
        "default_session_id",
        "polling_enabled",
        "polling_interval_seconds",
        "polling_timeout_seconds",
        "forward_replies",
        "timeout_seconds",
    }
)


_FEISHU_KEYS = frozenset(
    {
        "namespace",
        "app_id_env",
        "app_secret_env",
        "verification_token_env",
        "api_base_url",
        "allowed_open_ids",
        "allowed_chat_ids",
        "allowed_sessions",
        "default_chat_id",
        "default_session_id",
        "forward_replies",
        "timeout_seconds",
    }
)


class BridgeConfigError(ValueError):
    """Actionable configuration error pointing to the failing bridge key path."""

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
        prefix = (
            f"bridge config error at {path}: {message}"
            if path
            else f"bridge config error: {message}"
        )
        parts = [prefix]
        if hint:
            parts.append(f"(hint: {hint})")
        super().__init__(" ".join(parts))


def expand_env_string(value: str, env: Mapping[str, str], *, path: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` references (and ``$$`` escapes)."""
    if _UNCLOSED_ENV_RE.search(value):
        raise BridgeConfigError(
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
            raise BridgeConfigError(
                f"Invalid environment variable name {var_name!r}",
                path=path,
                hint="Environment variable names must match [A-Za-z_][A-Za-z0-9_]*",
            )
        resolved = env.get(var_name)
        if resolved is not None and resolved != "":
            return resolved
        if has_default:
            return default
        raise BridgeConfigError(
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


def _check_secrets(table: Mapping[str, Any], *, path: str) -> None:
    forbidden = sorted(_FORBIDDEN_SECRET_KEYS & set(table))
    if forbidden:
        key = forbidden[0]
        raise BridgeConfigError(
            f"Plaintext secret field '{key}' is not allowed in bridge configuration",
            path=f"{path}.{key}" if path else key,
            hint="Reference an environment variable via a '*_env' field instead",
        )


def _check_unknown_keys(table: Mapping[str, Any], allowed: frozenset[str], *, path: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise BridgeConfigError(
            f"Unknown field(s): {', '.join(unknown)}",
            path=path,
            hint=f"Allowed fields: {', '.join(sorted(allowed))}",
        )


def _require_table(value: Any, *, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BridgeConfigError("Expected a TOML table", path=path)
    return value


def _require_nonblank_str(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BridgeConfigError("Expected a non-empty string", path=path)
    return value.strip()


def _require_env_var_name(value: Any, *, path: str) -> str:
    name = _require_nonblank_str(value, path=path)
    if not _ENV_VAR_NAME_RE.match(name):
        raise BridgeConfigError(
            f"Invalid environment variable name {name!r}",
            path=path,
            hint="Use an environment variable name matching [A-Za-z_][A-Za-z0-9_]*",
        )
    return name


def _require_bool(value: Any, *, path: str) -> bool:
    if not isinstance(value, bool):
        raise BridgeConfigError("Expected a boolean", path=path)
    return value


def _require_positive_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BridgeConfigError("Expected a positive number", path=path)
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise BridgeConfigError("Expected a positive finite number", path=path)
    return numeric


def _require_str_tuple(value: Any, *, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise BridgeConfigError("Expected a list of non-empty strings", path=path)
    return tuple(dict.fromkeys(item.strip() for item in value))


def _require_int_tuple(value: Any, *, path: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(type(item) is not int for item in value):
        raise BridgeConfigError("Expected a list of integers", path=path)
    return tuple(dict.fromkeys(value))


def _resolve_path(raw: str, *, base_dir: Path) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve(strict=False)
    return candidate


@dataclass(frozen=True)
class WebhookChannelConfig:
    """Configuration for one named HMAC-signed Webhook channel."""

    channel_id: str
    signing_secret_env: str
    namespace: str = "default"
    outbound_url: str | None = None
    signature_header: str = DEFAULT_SIGNATURE_HEADER
    allowed_senders: tuple[str, ...] = ()
    allowed_sessions: tuple[str, ...] = ()
    default_session_id: str | None = None
    max_timestamp_skew_seconds: float | None = 300.0
    forward_replies: bool = True
    timeout_seconds: float = 10.0

    def resolve_signing_secret(self, env: Mapping[str, str]) -> str:
        secret = env.get(self.signing_secret_env, "")
        if not secret:
            raise BridgeConfigError(
                f"Webhook signing secret env var '{self.signing_secret_env}' is not set",
                path=f"bridge.webhooks.{self.channel_id}.signing_secret_env",
                hint=f"Export {self.signing_secret_env} before starting the bridge",
            )
        return secret


@dataclass(frozen=True)
class TelegramAccountConfig:
    """Configuration for one named Telegram Bot account."""

    account_id: str
    bot_token_env: str
    namespace: str = "default"
    webhook_secret_env: str | None = None
    api_base_url: str = DEFAULT_TELEGRAM_API_BASE_URL
    allowed_user_ids: tuple[int, ...] = ()
    allowed_chat_ids: tuple[int, ...] = ()
    allowed_sessions: tuple[str, ...] = ()
    default_chat_id: int | None = None
    default_session_id: str | None = None
    polling_enabled: bool = False
    polling_interval_seconds: float = 1.0
    polling_timeout_seconds: int = 20
    forward_replies: bool = True
    timeout_seconds: float = 10.0

    def resolve_bot_token(self, env: Mapping[str, str]) -> str:
        token = env.get(self.bot_token_env, "")
        if not token:
            raise BridgeConfigError(
                f"Telegram bot token environment variable '{self.bot_token_env}' is not set",
                path=f"bridge.telegram.{self.account_id}.bot_token_env",
                hint=f"Export {self.bot_token_env} before starting the bridge",
            )
        return token

    def resolve_webhook_secret(self, env: Mapping[str, str]) -> str | None:
        if self.webhook_secret_env is None:
            return None
        secret = env.get(self.webhook_secret_env, "")
        if not secret:
            raise BridgeConfigError(
                f"Telegram webhook secret env var '{self.webhook_secret_env}' is not set",
                path=f"bridge.telegram.{self.account_id}.webhook_secret_env",
                hint=f"Export {self.webhook_secret_env} before starting the bridge",
            )
        return secret


@dataclass(frozen=True)
class FeishuAccountConfig:
    """Configuration for one named Feishu/Lark Bot account."""

    account_id: str
    app_id_env: str
    app_secret_env: str
    namespace: str = "default"
    verification_token_env: str | None = None
    api_base_url: str = DEFAULT_FEISHU_API_BASE_URL
    allowed_open_ids: tuple[str, ...] = ()
    allowed_chat_ids: tuple[str, ...] = ()
    allowed_sessions: tuple[str, ...] = ()
    default_chat_id: str | None = None
    default_session_id: str | None = None
    forward_replies: bool = True
    timeout_seconds: float = 10.0


@dataclass(frozen=True)
class BridgeConfig:
    """Complete validated configuration for an external channel bridge instance."""

    service_url: str = DEFAULT_SERVICE_URL
    service_token_env: str | None = DEFAULT_SERVICE_TOKEN_ENV
    host: str = DEFAULT_BRIDGE_HOST
    port: int = DEFAULT_BRIDGE_PORT
    state_path: Path | None = None
    webhooks: tuple[WebhookChannelConfig, ...] = ()
    telegram: tuple[TelegramAccountConfig, ...] = ()
    feishu: tuple[FeishuAccountConfig, ...] = ()
    referenced_env_vars: tuple[str, ...] = field(default=())

    def resolve_service_token(self, env: Mapping[str, str]) -> str:
        if self.service_token_env is None:
            return ""
        return env.get(self.service_token_env, "")


def _parse_webhook(
    channel_id: str,
    raw: dict[str, Any],
    *,
    path: str,
    referenced_env_vars: list[str],
) -> WebhookChannelConfig:
    _check_secrets(raw, path=path)
    _check_unknown_keys(raw, _WEBHOOK_KEYS, path=path)
    if "signing_secret_env" not in raw:
        raise BridgeConfigError(
            "Webhook channel requires 'signing_secret_env'",
            path=f"{path}.signing_secret_env",
            hint='Set signing_secret_env = "DURA_BRIDGE_WEBHOOK_SECRET"',
        )
    signing_secret_env = _require_env_var_name(
        raw["signing_secret_env"], path=f"{path}.signing_secret_env"
    )
    referenced_env_vars.append(signing_secret_env)

    namespace = (
        _require_nonblank_str(raw["namespace"], path=f"{path}.namespace")
        if "namespace" in raw
        else "default"
    )
    outbound_url = (
        _require_nonblank_str(raw["outbound_url"], path=f"{path}.outbound_url")
        if "outbound_url" in raw
        else None
    )
    signature_header = (
        _require_nonblank_str(raw["signature_header"], path=f"{path}.signature_header")
        if "signature_header" in raw
        else DEFAULT_SIGNATURE_HEADER
    )
    allowed_senders = (
        _require_str_tuple(raw["allowed_senders"], path=f"{path}.allowed_senders")
        if "allowed_senders" in raw
        else ()
    )
    allowed_sessions = (
        _require_str_tuple(raw["allowed_sessions"], path=f"{path}.allowed_sessions")
        if "allowed_sessions" in raw
        else ()
    )
    default_session_id = (
        _require_nonblank_str(raw["default_session_id"], path=f"{path}.default_session_id")
        if "default_session_id" in raw
        else None
    )
    max_skew: float | None = 300.0
    if "max_timestamp_skew_seconds" in raw:
        raw_skew = raw["max_timestamp_skew_seconds"]
        if raw_skew == 0:
            max_skew = None
        else:
            max_skew = _require_positive_float(raw_skew, path=f"{path}.max_timestamp_skew_seconds")
    forward_replies = (
        _require_bool(raw["forward_replies"], path=f"{path}.forward_replies")
        if "forward_replies" in raw
        else True
    )
    timeout_seconds = (
        _require_positive_float(raw["timeout_seconds"], path=f"{path}.timeout_seconds")
        if "timeout_seconds" in raw
        else 10.0
    )
    return WebhookChannelConfig(
        channel_id=channel_id,
        signing_secret_env=signing_secret_env,
        namespace=namespace,
        outbound_url=outbound_url,
        signature_header=signature_header,
        allowed_senders=allowed_senders,
        allowed_sessions=allowed_sessions,
        default_session_id=default_session_id,
        max_timestamp_skew_seconds=max_skew,
        forward_replies=forward_replies,
        timeout_seconds=timeout_seconds,
    )


def _parse_telegram(
    account_id: str,
    raw: dict[str, Any],
    *,
    path: str,
    referenced_env_vars: list[str],
) -> TelegramAccountConfig:
    _check_secrets(raw, path=path)
    _check_unknown_keys(raw, _TELEGRAM_KEYS, path=path)
    if "bot_token_env" not in raw:
        raise BridgeConfigError(
            "Telegram account requires 'bot_token_env'",
            path=f"{path}.bot_token_env",
            hint='Set bot_token_env = "TELEGRAM_BOT_TOKEN"',
        )
    bot_token_env = _require_env_var_name(raw["bot_token_env"], path=f"{path}.bot_token_env")
    referenced_env_vars.append(bot_token_env)

    webhook_secret_env: str | None = None
    if "webhook_secret_env" in raw:
        webhook_secret_env = _require_env_var_name(
            raw["webhook_secret_env"], path=f"{path}.webhook_secret_env"
        )
        referenced_env_vars.append(webhook_secret_env)

    namespace = (
        _require_nonblank_str(raw["namespace"], path=f"{path}.namespace")
        if "namespace" in raw
        else "default"
    )
    api_base_url = (
        _require_nonblank_str(raw["api_base_url"], path=f"{path}.api_base_url").rstrip("/")
        if "api_base_url" in raw
        else DEFAULT_TELEGRAM_API_BASE_URL
    )
    allowed_user_ids = (
        _require_int_tuple(raw["allowed_user_ids"], path=f"{path}.allowed_user_ids")
        if "allowed_user_ids" in raw
        else ()
    )
    allowed_chat_ids = (
        _require_int_tuple(raw["allowed_chat_ids"], path=f"{path}.allowed_chat_ids")
        if "allowed_chat_ids" in raw
        else ()
    )
    allowed_sessions = (
        _require_str_tuple(raw["allowed_sessions"], path=f"{path}.allowed_sessions")
        if "allowed_sessions" in raw
        else ()
    )
    default_chat_id: int | None = None
    if "default_chat_id" in raw:
        if type(raw["default_chat_id"]) is not int:
            raise BridgeConfigError("Expected an integer chat ID", path=f"{path}.default_chat_id")
        default_chat_id = raw["default_chat_id"]
    elif len(allowed_chat_ids) == 1:
        default_chat_id = allowed_chat_ids[0]

    default_session_id = (
        _require_nonblank_str(raw["default_session_id"], path=f"{path}.default_session_id")
        if "default_session_id" in raw
        else None
    )
    polling_enabled = (
        _require_bool(raw["polling_enabled"], path=f"{path}.polling_enabled")
        if "polling_enabled" in raw
        else False
    )
    polling_interval_seconds = (
        _require_positive_float(
            raw["polling_interval_seconds"], path=f"{path}.polling_interval_seconds"
        )
        if "polling_interval_seconds" in raw
        else 1.0
    )
    polling_timeout_seconds = 20
    if "polling_timeout_seconds" in raw:
        val = raw["polling_timeout_seconds"]
        if type(val) is not int or val < 0:
            raise BridgeConfigError(
                "Expected a non-negative integer", path=f"{path}.polling_timeout_seconds"
            )
        polling_timeout_seconds = val
    forward_replies = (
        _require_bool(raw["forward_replies"], path=f"{path}.forward_replies")
        if "forward_replies" in raw
        else True
    )
    timeout_seconds = (
        _require_positive_float(raw["timeout_seconds"], path=f"{path}.timeout_seconds")
        if "timeout_seconds" in raw
        else 10.0
    )
    return TelegramAccountConfig(
        account_id=account_id,
        bot_token_env=bot_token_env,
        namespace=namespace,
        webhook_secret_env=webhook_secret_env,
        api_base_url=api_base_url,
        allowed_user_ids=allowed_user_ids,
        allowed_chat_ids=allowed_chat_ids,
        allowed_sessions=allowed_sessions,
        default_chat_id=default_chat_id,
        default_session_id=default_session_id,
        polling_enabled=polling_enabled,
        polling_interval_seconds=polling_interval_seconds,
        polling_timeout_seconds=polling_timeout_seconds,
        forward_replies=forward_replies,
        timeout_seconds=timeout_seconds,
    )


def _parse_feishu(
    account_id: str,
    raw: dict[str, Any],
    *,
    path: str,
    referenced_env_vars: list[str],
) -> FeishuAccountConfig:
    _check_secrets(raw, path=path)
    _check_unknown_keys(raw, _FEISHU_KEYS, path=path)
    if "app_id_env" not in raw:
        raise BridgeConfigError(
            "Feishu account requires 'app_id_env'",
            path=f"{path}.app_id_env",
            hint='Set app_id_env = "FEISHU_APP_ID"',
        )
    if "app_secret_env" not in raw:
        raise BridgeConfigError(
            "Feishu account requires 'app_secret_env'",
            path=f"{path}.app_secret_env",
            hint='Set app_secret_env = "FEISHU_APP_SECRET"',
        )
    app_id_env = _require_env_var_name(raw["app_id_env"], path=f"{path}.app_id_env")
    app_secret_env = _require_env_var_name(raw["app_secret_env"], path=f"{path}.app_secret_env")
    referenced_env_vars.extend((app_id_env, app_secret_env))

    verification_token_env: str | None = None
    if "verification_token_env" in raw:
        verification_token_env = _require_env_var_name(
            raw["verification_token_env"], path=f"{path}.verification_token_env"
        )
        referenced_env_vars.append(verification_token_env)

    namespace = (
        _require_nonblank_str(raw["namespace"], path=f"{path}.namespace")
        if "namespace" in raw
        else "default"
    )
    api_base_url = (
        _require_nonblank_str(raw["api_base_url"], path=f"{path}.api_base_url").rstrip("/")
        if "api_base_url" in raw
        else DEFAULT_FEISHU_API_BASE_URL
    )
    allowed_open_ids = (
        _require_str_tuple(raw["allowed_open_ids"], path=f"{path}.allowed_open_ids")
        if "allowed_open_ids" in raw
        else ()
    )
    allowed_chat_ids = (
        _require_str_tuple(raw["allowed_chat_ids"], path=f"{path}.allowed_chat_ids")
        if "allowed_chat_ids" in raw
        else ()
    )
    allowed_sessions = (
        _require_str_tuple(raw["allowed_sessions"], path=f"{path}.allowed_sessions")
        if "allowed_sessions" in raw
        else ()
    )
    default_chat_id: str | None = None
    if "default_chat_id" in raw:
        default_chat_id = _require_nonblank_str(
            raw["default_chat_id"], path=f"{path}.default_chat_id"
        )
    elif len(allowed_chat_ids) == 1:
        default_chat_id = allowed_chat_ids[0]

    default_session_id = (
        _require_nonblank_str(raw["default_session_id"], path=f"{path}.default_session_id")
        if "default_session_id" in raw
        else None
    )
    forward_replies = (
        _require_bool(raw["forward_replies"], path=f"{path}.forward_replies")
        if "forward_replies" in raw
        else True
    )
    timeout_seconds = (
        _require_positive_float(raw["timeout_seconds"], path=f"{path}.timeout_seconds")
        if "timeout_seconds" in raw
        else 10.0
    )
    return FeishuAccountConfig(
        account_id=account_id,
        app_id_env=app_id_env,
        app_secret_env=app_secret_env,
        namespace=namespace,
        verification_token_env=verification_token_env,
        api_base_url=api_base_url,
        allowed_open_ids=allowed_open_ids,
        allowed_chat_ids=allowed_chat_ids,
        allowed_sessions=allowed_sessions,
        default_chat_id=default_chat_id,
        default_session_id=default_session_id,
        forward_replies=forward_replies,
        timeout_seconds=timeout_seconds,
    )


def parse_bridge_toml(
    text: str,
    *,
    base_dir: Path,
    env: Mapping[str, str] | None = None,
) -> BridgeConfig:
    """Parse ``[bridge]`` from a ``duraagent.toml`` (or standalone bridge TOML) document."""
    effective_env = os.environ if env is None else env
    try:
        raw_data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise BridgeConfigError(f"Invalid TOML syntax: {error}") from error
    if not isinstance(raw_data, dict):
        raise BridgeConfigError("Top-level TOML document must be a table")

    if "bridge" in raw_data:
        bridge_raw = _require_table(raw_data["bridge"], path="bridge")
        path_prefix = "bridge"
    else:
        raise BridgeConfigError(
            "Missing [bridge] section in configuration file",
            path="bridge",
            hint="Add a [bridge] section with [bridge.webhooks.<id>] or [bridge.telegram.<id>]",
        )

    expanded = _expand_env_tree(bridge_raw, effective_env, path=path_prefix)
    _check_secrets(expanded, path=path_prefix)
    _check_unknown_keys(expanded, _BRIDGE_KEYS, path=path_prefix)

    # Derive defaults from [service] when loading a shared duraagent.toml.
    default_service_url = DEFAULT_SERVICE_URL
    default_service_token_env: str | None = DEFAULT_SERVICE_TOKEN_ENV
    if isinstance(raw_data.get("service"), dict):
        svc = raw_data["service"]
        svc_host = svc.get("host", "127.0.0.1")
        svc_port = svc.get("port", 8765)
        if isinstance(svc_host, str) and type(svc_port) is int:
            default_service_url = f"http://{svc_host}:{svc_port}"
        svc_auth = svc.get("auth")
        if isinstance(svc_auth, dict) and isinstance(svc_auth.get("token_env"), str):
            raw_tok_env = svc_auth["token_env"].strip()
            default_service_token_env = raw_tok_env if raw_tok_env else None

    service_url = (
        _require_nonblank_str(expanded["service_url"], path="bridge.service_url").rstrip("/")
        if "service_url" in expanded
        else default_service_url
    )

    referenced_env_vars: list[str] = []
    service_token_env: str | None = default_service_token_env
    if "service_token_env" in expanded:
        raw_env = expanded["service_token_env"]
        if raw_env == "":
            service_token_env = None
        else:
            service_token_env = _require_env_var_name(raw_env, path="bridge.service_token_env")
    if service_token_env is not None:
        referenced_env_vars.append(service_token_env)

    host = (
        _require_nonblank_str(expanded["host"], path="bridge.host")
        if "host" in expanded
        else DEFAULT_BRIDGE_HOST
    )
    port = DEFAULT_BRIDGE_PORT
    if "port" in expanded:
        raw_port = expanded["port"]
        if type(raw_port) is not int or not (1 <= raw_port <= 65535):
            raise BridgeConfigError(
                "port must be an integer between 1 and 65535",
                path="bridge.port",
            )
        port = raw_port

    state_path: Path | None = None
    if "state_path" in expanded:
        raw_state = _require_nonblank_str(expanded["state_path"], path="bridge.state_path")
        state_path = _resolve_path(raw_state, base_dir=base_dir)

    webhooks: list[WebhookChannelConfig] = []
    if "webhooks" in expanded:
        webhooks_table = _require_table(expanded["webhooks"], path="bridge.webhooks")
        for channel_id, channel_raw in webhooks_table.items():
            channel_table = _require_table(channel_raw, path=f"bridge.webhooks.{channel_id}")
            webhooks.append(
                _parse_webhook(
                    channel_id,
                    channel_table,
                    path=f"bridge.webhooks.{channel_id}",
                    referenced_env_vars=referenced_env_vars,
                )
            )

    telegram: list[TelegramAccountConfig] = []
    if "telegram" in expanded:
        tg_table = _require_table(expanded["telegram"], path="bridge.telegram")
        for account_id, account_raw in tg_table.items():
            account_table = _require_table(account_raw, path=f"bridge.telegram.{account_id}")
            telegram.append(
                _parse_telegram(
                    account_id,
                    account_table,
                    path=f"bridge.telegram.{account_id}",
                    referenced_env_vars=referenced_env_vars,
                )
            )

    feishu: list[FeishuAccountConfig] = []
    if "feishu" in expanded:
        feishu_table = _require_table(expanded["feishu"], path="bridge.feishu")
        for account_id, account_raw in feishu_table.items():
            account_table = _require_table(account_raw, path=f"bridge.feishu.{account_id}")
            feishu.append(
                _parse_feishu(
                    account_id,
                    account_table,
                    path=f"bridge.feishu.{account_id}",
                    referenced_env_vars=referenced_env_vars,
                )
            )

    return BridgeConfig(
        service_url=service_url,
        service_token_env=service_token_env,
        host=host,
        port=port,
        state_path=state_path,
        webhooks=tuple(webhooks),
        telegram=tuple(telegram),
        feishu=tuple(feishu),
        referenced_env_vars=tuple(dict.fromkeys(referenced_env_vars)),
    )


def load_bridge_config(
    path: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> BridgeConfig:
    """Load and validate a ``[bridge]`` configuration from disk."""
    resolved = path.expanduser()
    try:
        text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise BridgeConfigError(
            f"Configuration file not found: {resolved}",
            hint="Pass an existing duraagent.toml file via --config PATH",
        ) from error
    except OSError as error:
        raise BridgeConfigError(f"Unable to read configuration file {resolved}: {error}") from error
    return parse_bridge_toml(
        text,
        base_dir=resolved.resolve(strict=False).parent,
        env=env,
    )
