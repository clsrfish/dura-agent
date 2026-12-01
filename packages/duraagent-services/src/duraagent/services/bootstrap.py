"""Service process composition with explicitly registered host extensions."""

import argparse
import hmac
import importlib
import json
import logging
import os
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web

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


def create_app(runtimes: Mapping[str, Runtime], *, token: str) -> web.Application:
    """Compose the HTTP host and manage the lifetime of initialized Runtime instances."""
    if not runtimes or any(not name.strip() for name in runtimes):
        raise ValueError("Service requires nonblank, explicitly named Runtime instances")
    if not isinstance(token, str) or len(token) < 32:
        raise ValueError("Service token must contain at least 32 characters")
    targets = {name: RuntimeEndpoint(runtime) for name, runtime in runtimes.items()}
    sockets: set[web.WebSocketResponse] = set()

    def authorized(candidate: str) -> bool:
        return hmac.compare_digest(candidate.encode(), token.encode())

    @web.middleware
    async def boundary(request, handler):
        try:
            origin = request.headers.get("Origin")
            if origin is not None and origin != f"{request.scheme}://{request.host}":
                raise RequestError(code="unauthorized", message="Cross-origin access is disabled")
            if request.match_info.route.name not in {"events", "runtime_events"}:
                supplied = request.headers.get("Authorization", "")
                if not supplied.startswith("Bearer ") or not authorized(supplied[7:]):
                    raise RequestError(
                        code="unauthorized", message="A valid bearer token is required"
                    )
            return await handler(request)
        except RequestError as error:
            return web.json_response(
                {"error": error.as_dict()},
                status=_ERROR_STATUS[error.code],
                headers={"WWW-Authenticate": "Bearer"} if error.code == "unauthorized" else None,
            )
        except web.HTTPException as error:
            return web.json_response(
                {"error": {"code": "invalid_request", "message": error.reason}}, status=error.status
            )
        except Exception:
            logger.exception("Service operation failed")
            return web.json_response(
                {"error": {"code": "internal_error", "message": "Internal service failure"}},
                status=500,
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
