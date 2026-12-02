"""Service process composition with explicitly registered host extensions."""

import argparse
import hmac
import importlib
import json
import logging
import os
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web
from yarl import URL

from duraagent.harness.domain import ModelSettings, SessionChoices
from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    typed_value,
)
from duraagent.harness.runtime import Runtime, create_runtime
from duraagent.services.protocol import RequestError, RequestErrorCode

from .application.runtime import RuntimeEndpoint
from .infrastructure.storage.sqlite import SqliteStore
from .interfaces.endpoints import Endpoints

logger = logging.getLogger(__name__)

_ERROR_STATUS: dict[RequestErrorCode, int] = {
    "unauthorized": 401,
    "runtime_not_found": 404,
    "invalid_request": 400,
    "session_not_found": 404,
    "session_exists": 409,
    "binding_mismatch": 409,
    "execution_conflict": 409,
}
_CORS_ALLOW_METHODS = "GET, POST, PATCH, OPTIONS"
_CORS_ALLOW_HEADERS = "Authorization, Content-Type"
_CORS_MAX_AGE = "600"


def _normalize_origin(origin: str) -> str:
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


def _normalize_allowed_origins(origins: Sequence[str]) -> frozenset[str]:
    if isinstance(origins, str):
        raise ValueError("allowed_origins must be a sequence of origin strings")
    return frozenset(_normalize_origin(origin) for origin in origins)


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


def create_app(
    runtimes: Mapping[str, Runtime],
    *,
    token: str,
    allowed_origins: Sequence[str] = (),
) -> web.Application:
    """Compose the HTTP host and manage the lifetime of initialized Runtime instances."""
    if not runtimes or any(not name.strip() for name in runtimes):
        raise ValueError("Service requires nonblank, explicitly named Runtime instances")
    if not isinstance(token, str) or len(token) < 32:
        raise ValueError("Service token must contain at least 32 characters")
    permitted_origins = _normalize_allowed_origins(allowed_origins)
    targets = {name: RuntimeEndpoint(runtime) for name, runtime in runtimes.items()}
    sockets: set[web.WebSocketResponse] = set()

    def authorized(candidate: str) -> bool:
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
            if request.match_info.route.name not in {"events", "runtime_events"}:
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
        for ws in tuple(sockets):
            await ws.close(code=1001, message=b"Service shutting down")

    async def runtime_lifetime(app: web.Application):
        started = []
        try:
            for runtime in dict.fromkeys(runtimes.values()):
                await runtime.start()
                started.append(runtime)
            yield
        finally:
            errors: list[Exception] = []
            for runtime in reversed(started):
                try:
                    await runtime.close()
                except Exception as error:
                    logger.exception("Runtime failed to close")
                    errors.append(error)
            if len(errors) == 1:
                raise errors[0]
            if len(errors) > 1:
                raise ExceptionGroup("One or more runtimes failed to close", errors)

    app = web.Application(middlewares=[boundary], client_max_size=1024 * 1024)
    app.add_routes(Endpoints(targets, authorized=authorized, sockets=sockets).routes())
    app.on_shutdown.append(shutdown)
    app.cleanup_ctx.append(runtime_lifetime)
    return app


def _configuration(path: Path | None) -> tuple[SessionChoices, dict[str, dict[str, Json]]]:
    if path is None:
        return SessionChoices(), {}

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate configuration field: {key}")
            result[key] = value
        return result

    data = json.loads(path.expanduser().read_text(encoding="utf-8"), object_pairs_hook=pairs)
    finite_json(data)
    if not isinstance(data, dict) or not data.keys() <= {"session", "extensions"}:
        raise ValueError("Configuration must contain only session and extensions objects")
    session = data.get("session", {})
    extensions = data.get("extensions", {})
    if (
        not isinstance(session, dict)
        or not isinstance(extensions, dict)
        or any(not isinstance(value, dict) for value in extensions.values())
    ):
        raise ValueError("Session and extension configurations must be JSON objects")
    if "model" in session:
        session["model"] = typed_value(ModelSettings, session["model"])
    try:
        choices = replace(SessionChoices(), **session)
    except TypeError as error:
        raise ValueError("Unknown Session configuration fields") from error
    return choices, extensions


def _extensions(
    specifications: list[str],
    configuration: dict[str, dict[str, Json]] | None = None,
) -> tuple[ExtensionRegistry, tuple[ExtensionSpec, ...]]:
    registry = ExtensionRegistry()
    declarations = []
    for specification in specifications:
        module, separator, name = specification.partition(":")
        if not separator or not module or not name:
            raise ValueError("An extension must identify MODULE:REGISTER")
        register = getattr(importlib.import_module(module), name, None)
        if not callable(register):
            raise ValueError(f"Extension registration is not callable: {specification}")
        declaration = register(registry)
        if not isinstance(declaration, ExtensionSpec):
            raise ValueError(f"Registration must return an ExtensionSpec: {specification}")
        declarations.append(declaration)
    configuration = {} if configuration is None else configuration
    if not configuration.keys() <= {item.id for item in declarations}:
        raise ValueError("Global configuration selects an unknown extension")
    return registry, tuple(
        registry.configure(replace(item, config={**item.config, **configuration.get(item.id, {})}))
        for item in declarations
    )


async def create_runtimes(
    locations: Mapping[str, Path],
    *,
    extensions: tuple[Extension, ...] = (),
    extension_specs: tuple[ExtensionSpec, ...] = (),
    extension_registry: ExtensionRegistry | None = None,
    default_session_config: SessionChoices | None = None,
) -> dict[str, Runtime]:
    runtimes = {}
    for name, location in locations.items():
        store = SqliteStore(location=location, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=extensions,
            extension_specs=extension_specs,
            extension_registry=extension_registry,
            default_session_config=default_session_config,
        )
        await runtime.initialize()
        runtimes[name] = runtime
    return runtimes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="append", default=[], metavar="NAME=STORE_DIRECTORY")
    parser.add_argument("--extension", action="append", default=[], metavar="MODULE:REGISTER")
    parser.add_argument(
        "--config",
        type=Path,
        help="Explicit global JSON configuration file; omitted means schema defaults",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Explicitly allow a cross-origin browser origin (repeatable)",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("command", choices=("serve",))
    args = parser.parse_args(argv)
    try:
        token = os.environ.get("DURA_AGENT_TOKEN", "")
        if len(token) < 32:
            raise ValueError("Set DURA_AGENT_TOKEN to a random secret of at least 32 characters")
        locations = {}
        for item in args.runtime:
            name, separator, path = item.partition("=")
            if not separator or not name.strip() or not path.strip() or name in locations:
                raise ValueError("Runtimes require unique NAME=STORE_DIRECTORY entries")
            locations[name] = Path(path).expanduser()
        if not locations:
            locations["main"] = Path.home() / ".local" / "share" / "dura-agent"
        allowed_origins = tuple(_normalize_origin(origin) for origin in args.allow_origin)
        defaults, extension_config = _configuration(args.config)
        registry, declarations = _extensions(args.extension, extension_config)

        async def application():
            return create_app(
                await create_runtimes(
                    locations,
                    extension_specs=declarations,
                    extension_registry=registry,
                    default_session_config=defaults,
                ),
                token=token,
                allowed_origins=allowed_origins,
            )

        web.run_app(
            application(),
            host="127.0.0.1",
            port=args.port,
            handler_cancellation=False,
            shutdown_timeout=30,
        )
        return 0
    except (ModuleNotFoundError, ValueError, LookupError, OSError, sqlite3.Error) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1
