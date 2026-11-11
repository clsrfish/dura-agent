"""Service process composition and host-side GitHub Copilot authentication."""

import argparse
import hmac
import importlib
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web
from litellm.llms.github_copilot.authenticator import Authenticator

from duraagent.harness.extensions.api import Extension
from duraagent.harness.runtime import Runtime, create_runtime
from duraagent.services.protocol import RequestError, RequestErrorCode

from .application.runtime import RuntimeEndpoint
from .infrastructure.llm.providers.github_copilot import GitHubCopilotProvider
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
            if request.match_info.route.name != "events":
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
            for runtime in reversed(started):
                await runtime.close()

    app = web.Application(middlewares=[boundary], client_max_size=1024 * 1024)
    app.add_routes(Endpoints(targets, authorized=authorized, sockets=sockets).routes())
    app.on_shutdown.append(shutdown)
    app.cleanup_ctx.append(runtime_lifetime)
    return app


def _extensions(specifications: list[str]) -> tuple[Extension, ...]:
    extensions = []
    for specification in specifications:
        module, separator, name = specification.partition(":")
        if not separator or not module or not name:
            raise ValueError("An extension must identify MODULE:FACTORY")
        factory = getattr(importlib.import_module(module), name, None)
        if not callable(factory):
            raise ValueError(f"Extension factory is not callable: {specification}")
        extension = factory()
        if not isinstance(extension, Extension):
            raise ValueError(f"Factory must return an Extension: {specification}")
        extensions.append(extension)
    return tuple(extensions)


async def create_runtimes(
    locations: Mapping[str, Path],
    *,
    extensions: tuple[Extension, ...] = (),
    provider_id: str = "github-copilot",
) -> dict[str, Runtime]:
    runtimes = {}
    provider = GitHubCopilotProvider(instance_id=provider_id)
    for name, location in locations.items():
        store = SqliteStore(location=location, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=extensions,
        )
        await runtime.initialize()
        runtimes[name] = runtime
    return runtimes


def login() -> None:
    authenticator = Authenticator()
    with redirect_stdout(sys.stderr):
        authenticator.get_access_token()
    token_file = Path(authenticator.access_token_file)
    if not token_file.is_file() or token_file.stat().st_size == 0:
        raise OSError(
            "GitHub Copilot credentials were not saved; check the LiteLLM token directory"
        )
    print(json.dumps({"authentication": "cached", "model_access_verified": False}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="append", default=[], metavar="NAME=STORE_DIRECTORY")
    parser.add_argument("--extension", action="append", default=[], metavar="MODULE:FACTORY")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--provider-id",
        default="github-copilot",
        help="Stable identity of this configured GitHub Copilot provider instance",
    )
    parser.add_argument("command", choices=("serve", "login"))
    args = parser.parse_args(argv)
    try:
        if args.command == "login":
            login()
            return 0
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
        extensions = _extensions(args.extension)

        async def application():
            return create_app(
                await create_runtimes(
                    locations, extensions=extensions, provider_id=args.provider_id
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
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1
