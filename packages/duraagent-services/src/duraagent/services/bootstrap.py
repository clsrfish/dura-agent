"""Service process composition with explicitly registered host extensions."""

import argparse
import asyncio
import hmac
import importlib
import json
import logging
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

from aiohttp import web

from duraagent.harness.domain import SessionChoices
from duraagent.harness.domain._validation import Json
from duraagent.harness.extensions.api import (
    DiscoveredExtension,
    Extension,
    ExtensionConfigOverride,
    ExtensionRegistrar,
    ExtensionRegistry,
    ExtensionSpec,
    ReconciledExtension,
    discover_installed_extensions,
    reconcile_extensions,
)
from duraagent.harness.runtime import InboxBatchPolicy, Runtime, create_runtime
from duraagent.services.protocol import RequestError, RequestErrorCode

from .application.extensions import (
    EXTENSIONS_STATE_FILENAME,
    ExtensionCatalog,
    load_persisted_overrides,
)
from .application.runtime import RuntimeEndpoint
from .application.triggers import TriggerManager
from .application.watchdog import WaitingCallWatchdog
from .config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    ConfigError,
    ServiceConfig,
    load_toml_config,
    normalize_allowed_origins,
    normalize_origin,
    render_initial_toml,
)
from .infrastructure.storage import DEFAULT_STORAGE_BACKEND, open_storage
from .interfaces.endpoints import Endpoints

logger = logging.getLogger(__name__)
_DEFAULT_INBOX_BATCH_POLICY = InboxBatchPolicy()

_ERROR_STATUS: dict[RequestErrorCode, int] = {
    "unauthorized": 401,
    "invalid_request": 400,
    "session_not_found": 404,
    "session_exists": 409,
    "binding_mismatch": 409,
    "execution_conflict": 409,
    "trigger_not_found": 404,
    "trigger_exists": 409,
    "trigger_paused": 409,
    "extension_not_found": 404,
    "extension_action_not_found": 404,
    "pending_input_not_found": 404,
    "input_already_consumed": 409,
}
_CORS_ALLOW_METHODS = "GET, POST, PATCH, DELETE, OPTIONS"
_CORS_ALLOW_HEADERS = "Authorization, Content-Type"
_CORS_MAX_AGE = "600"
_PUBLIC_ROUTES = frozenset(
    {
        "events",
        "runtime_events",
        "deliver_webhook",
        "healthz",
        "readyz",
        "web_ui_root",
        "web_ui_path",
    }
)

_normalize_origin = normalize_origin
_normalize_allowed_origins = normalize_allowed_origins


def _apply_cors_headers(response: web.StreamResponse, origin: str | None) -> web.StreamResponse:
    if origin is None or response.prepared:
        return response
    response.headers["Access-Control-Allow-Origin"] = origin
    existing_vary = response.headers.get("Vary")
    if not existing_vary:
        response.headers["Vary"] = "Origin"
    elif "origin" not in {part.strip().lower() for part in existing_vary.split(",")}:
        response.headers["Vary"] = f"{existing_vary}, Origin"
    return response


def _discover_trigger_manager(runtime: Runtime) -> TriggerManager | None:
    composition = getattr(runtime, "composition", None)
    extensions = getattr(composition, "extensions", None)
    if not isinstance(extensions, (tuple, list)):
        return None
    for extension in extensions:
        for service in getattr(extension, "services", ()):
            if isinstance(service, TriggerManager):
                return service
    return None


def _register_web_ui_routes(app: web.Application, web_dir: Path) -> None:
    resolved_root = web_dir.expanduser().resolve(strict=False)
    if not resolved_root.is_dir():
        raise ValueError(f"Web UI directory does not exist: {resolved_root}")
    index_file = resolved_root / "index.html"
    if not index_file.is_file():
        raise ValueError(f"Web UI directory must contain index.html: {resolved_root}")

    async def web_ui_root(_request: web.Request) -> web.StreamResponse:
        return web.FileResponse(index_file)

    async def web_ui_path(request: web.Request) -> web.StreamResponse:
        raw_path = request.match_info["path"]
        if raw_path == "v1" or raw_path.startswith("v1/"):
            raise web.HTTPNotFound()
        candidate = (resolved_root / raw_path).resolve(strict=False)
        if not candidate.is_relative_to(resolved_root):
            raise web.HTTPNotFound()
        if candidate.is_file():
            return web.FileResponse(candidate)
        if raw_path.startswith("assets/") or "." in Path(raw_path).name:
            raise web.HTTPNotFound()
        return web.FileResponse(index_file)

    app.router.add_get("/", web_ui_root, name="web_ui_root")
    app.router.add_get("/{path:.+}", web_ui_path, name="web_ui_path")


def create_app(
    runtime: Runtime,
    *,
    token: str | None = None,
    allowed_origins: Sequence[str] = (),
    triggers: TriggerManager | None = None,
    extensions: ExtensionCatalog | None = None,
    web_dir: Path | None = None,
    waiting_call_timeout_seconds: float | None = None,
) -> web.Application:
    """Compose the HTTP host and manage the lifetime of the initialized Runtime."""
    if token is not None and (not isinstance(token, str) or len(token) < 32):
        raise ValueError("Service token must contain at least 32 characters")
    permitted_origins = _normalize_allowed_origins(allowed_origins)
    resolved_triggers = triggers if triggers is not None else _discover_trigger_manager(runtime)
    target = RuntimeEndpoint(runtime, triggers=resolved_triggers, extensions=extensions)
    sockets: set[web.WebSocketResponse] = set()

    def authorized(candidate: str) -> bool:
        if token is None:
            return True
        return hmac.compare_digest(candidate.encode(), token.encode())

    @web.middleware
    async def boundary(request, handler):
        cors_origin: str | None = None
        try:
            origin = request.headers.get("Origin")
            if origin is not None and origin != f"{request.scheme}://{request.host}":
                try:
                    normalized_origin = _normalize_origin(origin)
                except ValueError:
                    normalized_origin = None
                if normalized_origin is None or normalized_origin not in permitted_origins:
                    raise RequestError(
                        code="unauthorized", message="Cross-origin access is disabled"
                    )
                cors_origin = normalized_origin
                if request.method == "OPTIONS":
                    return web.Response(
                        status=204,
                        headers={
                            "Access-Control-Allow-Origin": cors_origin,
                            "Access-Control-Allow-Methods": _CORS_ALLOW_METHODS,
                            "Access-Control-Allow-Headers": _CORS_ALLOW_HEADERS,
                            "Access-Control-Max-Age": _CORS_MAX_AGE,
                            "Vary": "Origin",
                        },
                    )
            if token is not None and request.match_info.route.name not in _PUBLIC_ROUTES:
                supplied = request.headers.get("Authorization", "")
                if not supplied.startswith("Bearer ") or not authorized(supplied[7:]):
                    raise RequestError(
                        code="unauthorized", message="A valid bearer token is required"
                    )
            return _apply_cors_headers(await handler(request), cors_origin)
        except RequestError as error:
            return _apply_cors_headers(
                web.json_response(
                    {"error": error.as_dict()},
                    status=_ERROR_STATUS[error.code],
                    headers={"WWW-Authenticate": "Bearer"}
                    if error.code == "unauthorized"
                    else None,
                ),
                cors_origin,
            )
        except web.HTTPException as error:
            return _apply_cors_headers(
                web.json_response(
                    {"error": {"code": "invalid_request", "message": error.reason}},
                    status=error.status,
                ),
                cors_origin,
            )
        except Exception:
            logger.exception("Service operation failed")
            return _apply_cors_headers(
                web.json_response(
                    {"error": {"code": "internal_error", "message": "Internal service failure"}},
                    status=500,
                ),
                cors_origin,
            )

    async def shutdown(app: web.Application) -> None:
        target.mark_draining()
        for ws in tuple(sockets):
            await ws.close(code=1001, message=b"Service shutting down")

    async def runtime_lifetime(app: web.Application):
        await runtime.start()
        target.mark_ready()
        watchdog_task: asyncio.Task[None] | None = None
        if waiting_call_timeout_seconds is not None:
            watchdog = WaitingCallWatchdog(
                endpoint=target,
                timeout_seconds=waiting_call_timeout_seconds,
            )
            poll_interval = max(0.5, min(5.0, waiting_call_timeout_seconds / 4.0))
            watchdog_task = asyncio.create_task(watchdog.run(poll_interval_seconds=poll_interval))
        try:
            yield
        finally:
            if watchdog_task is not None:
                watchdog_task.cancel()
                with suppress(asyncio.CancelledError):
                    await watchdog_task
            target.mark_draining()
            await runtime.close()
            close_store = getattr(runtime.store, "close", None)
            if callable(close_store):
                close_store()

    app = web.Application(middlewares=[boundary], client_max_size=8 * 1024 * 1024)
    app.add_routes(Endpoints(target, authorized=authorized, sockets=sockets).routes())
    if web_dir is not None:
        _register_web_ui_routes(app, web_dir)
    app.on_shutdown.append(shutdown)
    app.cleanup_ctx.append(runtime_lifetime)
    return app


def _load_extra_discovered(specifications: Sequence[str]) -> tuple[DiscoveredExtension, ...]:
    """Load explicit MODULE:REGISTER specs as additive discovered extensions."""
    discovered: list[DiscoveredExtension] = []
    for specification in specifications:
        module, separator, name = specification.partition(":")
        if not separator or not module or not name:
            raise ValueError("An extension must identify MODULE:REGISTER")
        register = getattr(importlib.import_module(module), name, None)
        if not callable(register):
            raise ValueError(f"Extension registration is not callable: {specification}")
        discovered.append(
            DiscoveredExtension(
                name=specification,
                register=cast(ExtensionRegistrar, register),
                entry_point=specification,
            )
        )
    return tuple(discovered)


async def create_service_runtime(
    location: Path,
    *,
    storage_backend: str = DEFAULT_STORAGE_BACKEND,
    storage_options: Mapping[str, Json] | None = None,
    extensions: tuple[Extension, ...] = (),
    extension_specs: tuple[ExtensionSpec, ...] = (),
    extension_registry: ExtensionRegistry | None = None,
    default_session_config: SessionChoices | None = None,
    inbox_batch_policy: InboxBatchPolicy = _DEFAULT_INBOX_BATCH_POLICY,
) -> Runtime:
    bundle = open_storage(
        storage_backend,
        data_dir=location,
        options=storage_options,
    )
    if bundle.release_stale_leases is not None:
        released = bundle.release_stale_leases()
        if released:
            logger.info("cleared %d stale session lease(s) from previous daemon process", released)
    runtime = create_runtime(
        store=bundle.store,
        tool_executions=bundle.tool_executions,
        extensions=extensions,
        extension_specs=extension_specs,
        extension_registry=extension_registry,
        default_session_config=default_session_config,
        inbox_batch_policy=inbox_batch_policy,
    )
    await runtime.initialize()
    return runtime


def _build_extension_catalog(
    registry: ExtensionRegistry,
    declarations: tuple[ExtensionSpec, ...],
    runtime: Runtime,
    *,
    data_dir: Path,
    extra_records: tuple[ReconciledExtension, ...] = (),
    persisted: Mapping[str, ExtensionConfigOverride] | None = None,
) -> ExtensionCatalog:
    overrides_path = data_dir / EXTENSIONS_STATE_FILENAME
    overrides = load_persisted_overrides(overrides_path) if persisted is None else dict(persisted)
    composition = getattr(runtime, "composition", None)
    raw_extensions = getattr(composition, "extensions", ())
    active_extensions: tuple[Extension, ...] = (
        tuple(raw_extensions) if isinstance(raw_extensions, (list, tuple, set)) else ()
    )
    records_by_id: dict[str, ReconciledExtension] = {rec.id: rec for rec in extra_records}
    for spec in declarations:
        if spec.id in records_by_id:
            continue
        try:
            schema = registry.schema(spec.id, spec.version)
            defaults = registry.defaults(spec.id, spec.version)
        except LookupError:
            schema = {}
            defaults = {}
        records_by_id[spec.id] = ReconciledExtension(
            id=spec.id,
            version=spec.version,
            status="active",
            enabled=True,
            config_schema=schema,
            defaults=defaults,
            config=spec.config,
        )
    for ext_id, override in overrides.items():
        if ext_id in records_by_id or not override.enabled:
            continue
        warning = f"Extension '{ext_id}' is configured but not installed"
        logger.warning("%s; skipping.", warning)
        records_by_id[ext_id] = ReconciledExtension(
            id=ext_id,
            version=None,
            status="missing",
            enabled=True,
            warning=warning,
            config=override.config,
        )
    return ExtensionCatalog(
        registry=registry,
        records=tuple(records_by_id.values()),
        overrides=overrides,
        active_extensions=active_extensions,
        overrides_path=overrides_path,
    )


def reconcile_service_extensions(
    data_dir: Path,
    *,
    profile_overrides: Mapping[str, ExtensionConfigOverride] | None = None,
    overrides: Mapping[str, ExtensionConfigOverride] | None = None,
    extra_specs: Sequence[str] = (),
) -> tuple[ExtensionRegistry, tuple[ExtensionSpec, ...], tuple[ReconciledExtension, ...]]:
    """Discover installed entry-point extensions and reconcile overrides.

    Precedence (lowest -> highest):
    1. Installed Python entry points (`duraagent.extensions`) + additive `extra_specs`
    2. Profile TOML overrides (`profile_overrides`, including `enabled = false`)
    3. Persisted UI/API overrides (`{data_dir}/extensions.json`)
    4. Caller-supplied explicit `overrides`
    """
    installed: list[DiscoveredExtension] = []
    seen_entry_points: set[str] = set()
    if extra_specs:
        for extra in _load_extra_discovered(extra_specs):
            if extra.entry_point not in seen_entry_points:
                installed.append(extra)
                seen_entry_points.add(extra.entry_point)
    for item in discover_installed_extensions():
        if item.entry_point not in seen_entry_points:
            installed.append(item)
            seen_entry_points.add(item.entry_point)
    persisted = load_persisted_overrides(data_dir / EXTENSIONS_STATE_FILENAME)
    merged: dict[str, ExtensionConfigOverride] = {}
    if profile_overrides:
        merged.update(profile_overrides)
    for ext_id, ov in persisted.items():
        base = merged.get(ext_id)
        if base is not None and ov.enabled:
            merged[ext_id] = ExtensionConfigOverride(
                enabled=True,
                config={**base.config, **ov.config},
            )
        else:
            merged[ext_id] = ov
    if overrides is not None:
        merged.update(overrides)
    return reconcile_extensions(installed, merged)


async def create_app_from_config(
    config: ServiceConfig,
    *,
    profile: str | None = None,
    env: Mapping[str, str] | None = None,
) -> web.Application:
    """Build an aiohttp Application directly from a validated ServiceConfig."""
    effective_env = os.environ if env is None else env
    selected = config.select_profile(profile)
    token = config.service.auth.resolve_token(effective_env, host=config.service.host)
    persisted = load_persisted_overrides(selected.data_dir / EXTENSIONS_STATE_FILENAME)
    registry, active_declarations, records = reconcile_service_extensions(
        selected.data_dir,
        profile_overrides=selected.extension_overrides(),
        extra_specs=selected.extensions,
    )
    runtime = await create_service_runtime(
        selected.data_dir,
        storage_backend=selected.storage_backend,
        storage_options=selected.storage_options,
        extension_specs=active_declarations,
        extension_registry=registry,
        default_session_config=selected.session,
        inbox_batch_policy=selected.inbox,
    )
    catalog = _build_extension_catalog(
        registry,
        active_declarations,
        runtime,
        data_dir=selected.data_dir,
        extra_records=records,
        persisted=persisted,
    )
    return create_app(
        runtime,
        token=token,
        allowed_origins=config.service.allowed_origins,
        extensions=catalog,
        web_dir=config.service.web_dir,
        waiting_call_timeout_seconds=config.service.waiting_call_timeout_seconds,
    )


def _resolve_launch_plan(
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    effective_env = os.environ if env is None else env
    if args.config is not None:
        service_config = load_toml_config(args.config, env=effective_env)
        selected = service_config.select_profile(args.profile)
        host = args.host if args.host is not None else service_config.service.host
        port = args.port if args.port is not None else service_config.service.port
        data_dir = args.data_dir.expanduser() if args.data_dir is not None else selected.data_dir
        web_dir = (
            args.web_dir.expanduser()
            if getattr(args, "web_dir", None) is not None
            else service_config.service.web_dir
        )
        cli_origins = tuple(_normalize_origin(origin) for origin in args.allow_origin)
        allowed_origins = tuple(
            dict.fromkeys((*service_config.service.allowed_origins, *cli_origins))
        )
        token = service_config.service.auth.resolve_token(effective_env, host=host)
        extra_specs = tuple(dict.fromkeys((*selected.extensions, *args.extension)))
        registry, declarations, extra_records = reconcile_service_extensions(
            data_dir,
            profile_overrides=selected.extension_overrides(),
            extra_specs=extra_specs,
        )
        return {
            "mode": "toml",
            "profile": selected.name,
            "host": host,
            "port": port,
            "data_dir": data_dir,
            "web_dir": web_dir,
            "allowed_origins": allowed_origins,
            "token": token,
            "shutdown_timeout": service_config.service.shutdown_timeout_seconds,
            "waiting_call_timeout_seconds": service_config.service.waiting_call_timeout_seconds,
            "log_level": service_config.service.log_level,
            "session_defaults": selected.session,
            "registry": registry,
            "declarations": declarations,
            "extra_records": extra_records,
            "extension_specs": extra_specs,
            "extension_config": selected.extension_config,
            "referenced_env_vars": selected.referenced_env_vars,
            "auth_token_env": service_config.service.auth.token_env,
        }

    if args.profile is not None:
        raise ConfigError(
            "--profile requires a TOML configuration file",
            hint="Pass --config duraagent.toml along with --profile",
        )
    raw_token = effective_env.get("DURA_AGENT_TOKEN", "")
    token: str | None
    if not raw_token:
        token = None
    elif len(raw_token) < 32:
        raise ValueError("Set DURA_AGENT_TOKEN to a random secret of at least 32 characters")
    else:
        token = raw_token
    host = args.host if args.host is not None else DEFAULT_HOST
    port = args.port if args.port is not None else DEFAULT_PORT
    data_dir = (
        args.data_dir.expanduser()
        if args.data_dir is not None
        else Path.home() / ".local" / "share" / "dura-agent"
    )
    web_dir = args.web_dir.expanduser() if getattr(args, "web_dir", None) is not None else None
    allowed_origins = tuple(_normalize_origin(origin) for origin in args.allow_origin)
    registry, declarations, extra_records = reconcile_service_extensions(
        data_dir,
        extra_specs=tuple(args.extension),
    )
    return {
        "mode": "flags",
        "profile": "default",
        "host": host,
        "port": port,
        "data_dir": data_dir,
        "web_dir": web_dir,
        "allowed_origins": allowed_origins,
        "token": token,
        "shutdown_timeout": DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
        "log_level": "INFO",
        "session_defaults": SessionChoices(),
        "registry": registry,
        "declarations": declarations,
        "extra_records": extra_records,
        "extension_specs": tuple(args.extension),
        "extension_config": {},
        "referenced_env_vars": (),
        "auth_token_env": "DURA_AGENT_TOKEN",
    }


def _run_validate(args: argparse.Namespace) -> int:
    if args.config is None:
        message = "error: validate requires --config PATH"
        if args.json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            print(message, file=sys.stderr)
        return 1
    try:
        plan = _resolve_launch_plan(args)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "profile": plan["profile"],
                        "host": plan["host"],
                        "port": plan["port"],
                        "data_dir": str(plan["data_dir"]),
                        "web_dir": str(plan["web_dir"]) if plan["web_dir"] is not None else None,
                        "auth_enabled": plan["token"] is not None,
                        "extensions": [spec.id for spec in plan["declarations"]],
                    }
                )
            )
        return 0
    except (ModuleNotFoundError, ValueError, LookupError, OSError) as error:
        message = str(error) or type(error).__name__
        if args.json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1


def _run_doctor(args: argparse.Namespace) -> int:
    checks: list[dict[str, Any]] = []
    ok = True
    try:
        plan = _resolve_launch_plan(args)
        checks.append({"check": "config", "status": "ok", "detail": f"profile={plan['profile']}"})
        checks.append(
            {
                "check": "auth",
                "status": "ok",
                "detail": "enabled" if plan["token"] is not None else "disabled (loopback)",
            }
        )
        checks.append(
            {
                "check": "extensions",
                "status": "ok",
                "detail": ", ".join(spec.id for spec in plan["declarations"]) or "none",
            }
        )
        data_dir: Path = plan["data_dir"]
        if data_dir.exists() and not data_dir.is_dir():
            ok = False
            checks.append(
                {
                    "check": "storage",
                    "status": "fail",
                    "detail": f"storage path exists and is not a directory: {data_dir}",
                }
            )
        else:
            checks.append({"check": "storage", "status": "ok", "detail": str(data_dir)})

        web_dir: Path | None = plan["web_dir"]
        if web_dir is not None:
            resolved_web = web_dir.expanduser().resolve(strict=False)
            if resolved_web.is_dir() and (resolved_web / "index.html").is_file():
                checks.append({"check": "web_ui", "status": "ok", "detail": str(resolved_web)})
            else:
                ok = False
                checks.append(
                    {
                        "check": "web_ui",
                        "status": "fail",
                        "detail": f"web_dir missing index.html: {resolved_web}",
                    }
                )

        ws_cfg = plan["extension_config"].get("workspace")
        if isinstance(ws_cfg, dict) and isinstance(ws_cfg.get("root"), str):
            ws_root = Path(ws_cfg["root"])
            if ws_root.is_dir():
                checks.append({"check": "workspace", "status": "ok", "detail": str(ws_root)})
            else:
                ok = False
                checks.append(
                    {
                        "check": "workspace",
                        "status": "fail",
                        "detail": f"workspace root does not exist: {ws_root}",
                    }
                )

        missing_envs = [
            name for name in plan["referenced_env_vars"] if not os.environ.get(name, "")
        ]
        if missing_envs:
            checks.append(
                {
                    "check": "provider_env",
                    "status": "warn",
                    "detail": f"unset env vars: {', '.join(missing_envs)}",
                }
            )
        elif plan["referenced_env_vars"]:
            checks.append(
                {
                    "check": "provider_env",
                    "status": "ok",
                    "detail": f"set: {', '.join(plan['referenced_env_vars'])}",
                }
            )
    except (ModuleNotFoundError, ValueError, LookupError, OSError) as error:
        ok = False
        checks.append(
            {
                "check": "config",
                "status": "fail",
                "detail": str(error) or type(error).__name__,
            }
        )

    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}))
    else:
        for item in checks:
            print(f"{item['status'].upper()} {item['check']}: {item['detail']}")
    return 0 if ok else 1


def _probe_json_endpoint(url: str, *, timeout: float) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status, body if isinstance(body, dict) else {"body": body}
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"message": raw}
        return error.code, body if isinstance(body, dict) else {"body": body}


def _run_status(args: argparse.Namespace) -> int:
    try:
        if args.url:
            base_url = args.url.rstrip("/")
        elif args.config is not None:
            service_config = load_toml_config(args.config)
            host = args.host if args.host is not None else service_config.service.host
            port = args.port if args.port is not None else service_config.service.port
            base_url = f"http://{host}:{port}"
        else:
            host = args.host if args.host is not None else DEFAULT_HOST
            port = args.port if args.port is not None else DEFAULT_PORT
            base_url = f"http://{host}:{port}"
    except (ValueError, OSError) as error:
        message = str(error) or type(error).__name__
        if args.json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1

    try:
        health_status, health_body = _probe_json_endpoint(
            f"{base_url}/healthz", timeout=args.timeout
        )
        ready_status, ready_body = _probe_json_endpoint(f"{base_url}/readyz", timeout=args.timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        message = f"Unable to reach service at {base_url}: {error}"
        if args.json:
            print(json.dumps({"ok": False, "url": base_url, "error": message}))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1

    ok = health_status == 200 and ready_status == 200
    payload = {
        "ok": ok,
        "url": base_url,
        "healthz": {"http_status": health_status, **health_body},
        "readyz": {"http_status": ready_status, **ready_body},
    }
    if args.json:
        print(json.dumps(payload))
    else:
        health_label = health_body.get("status", "unknown")
        ready_label = ready_body.get("status", "unknown")
        print(
            f"url={base_url} health={health_label}({health_status}) "
            f"ready={ready_label}({ready_status})"
        )
    return 0 if ok else 1


def _run_init(args: argparse.Namespace) -> int:
    output_path: Path = args.output.expanduser()
    if output_path.exists() and not args.force:
        message = f"Refusing to overwrite existing file: {output_path} (pass --force to overwrite)"
        if args.json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1
    try:
        content = render_initial_toml(
            provider=args.provider,
            host=args.host if args.host is not None else DEFAULT_HOST,
            port=args.port if args.port is not None else DEFAULT_PORT,
            data_dir=str(args.data_dir)
            if args.data_dir is not None
            else "~/.local/share/dura-agent",
            workspace_root=str(args.workspace) if args.workspace is not None else None,
            web_dir=str(args.web_dir) if args.web_dir is not None else None,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    except (ValueError, OSError) as error:
        message = str(error) or type(error).__name__
        if args.json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            print(f"error: {message}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "path": str(output_path),
                    "provider": args.provider,
                }
            )
        )
    else:
        print(f"wrote {output_path}")
        print(f"next: dura-agent-service validate --config {output_path}")
        print(f"next: dura-agent-service serve --config {output_path}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dura-agent-service",
        description="Daemon-ready DuraAgent HTTP/WebSocket Service host.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to declarative duraagent.toml configuration file",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Named runtime profile to boot from [profiles.<name>] in duraagent.toml",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        metavar="STORE_DIRECTORY",
        help="Directory for persisted Runtime state (overrides storage.data_dir)",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        metavar="MODULE:REGISTER",
        help="Explicitly register an additional extension (repeatable)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Explicitly allow a cross-origin browser origin (repeatable)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Bind host address (overrides service.host; default 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind TCP port (overrides service.port; default 8765)",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=None,
        metavar="WEB_DIST_DIR",
        help="Directory containing built Web UI static assets (overrides service.web_dir)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("duraagent.toml"),
        help="Output path for 'init' (default: ./duraagent.toml)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing configuration file for 'init'",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=("openai", "anthropic", "openai-compatible", "github-copilot"),
        help="Provider template to scaffold for 'init' (default: openai)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Optional workspace root directory to include in 'init' config",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Target service URL for 'status' (e.g. http://127.0.0.1:8765)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP probe timeout in seconds for 'status' (default 5.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output for init, validate, doctor, and status",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=("serve", "validate", "doctor", "status", "init"),
        help="Lifecycle command (default: serve)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "init":
        return _run_init(args)
    if args.command == "validate":
        return _run_validate(args)
    if args.command == "doctor":
        return _run_doctor(args)
    if args.command == "status":
        return _run_status(args)

    try:
        plan = _resolve_launch_plan(args)

        async def application() -> web.Application:
            if not logging.getLogger().handlers:
                logging.basicConfig(
                    level=getattr(logging, plan["log_level"], logging.INFO),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s",
                )
            base_url = f"http://{plan['host']}:{plan['port']}"
            logger.info(
                "starting dura-agent-service profile=%s host=%s port=%d "
                "data_dir=%s auth=%s extensions=%d web_dir=%s",
                plan["profile"],
                plan["host"],
                plan["port"],
                plan["data_dir"],
                "enabled" if plan["token"] is not None else "disabled",
                len(plan["declarations"]),
                str(plan["web_dir"]) if plan["web_dir"] is not None else "none",
            )
            runtime = await create_service_runtime(
                plan["data_dir"],
                extension_specs=plan["declarations"],
                extension_registry=plan["registry"],
                default_session_config=plan["session_defaults"],
            )
            catalog = _build_extension_catalog(
                plan["registry"],
                plan["declarations"],
                runtime,
                data_dir=plan["data_dir"],
                extra_records=plan.get("extra_records", ()),
            )
            app = create_app(
                runtime,
                token=plan["token"],
                allowed_origins=plan["allowed_origins"],
                extensions=catalog,
                web_dir=plan["web_dir"],
                waiting_call_timeout_seconds=plan.get("waiting_call_timeout_seconds"),
            )
            summary = f"listening url={base_url} health={base_url}/healthz"
            if plan["web_dir"] is not None:
                summary += f" web_ui={base_url}/"
            print(summary, flush=True)
            return app

        web.run_app(
            application(),
            host=plan["host"],
            port=plan["port"],
            handler_cancellation=False,
            shutdown_timeout=plan["shutdown_timeout"],
            print=None,
        )
        return 0
    except (ModuleNotFoundError, ValueError, LookupError, OSError, sqlite3.Error) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1
