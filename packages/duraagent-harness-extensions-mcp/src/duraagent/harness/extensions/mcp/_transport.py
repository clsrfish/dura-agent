"""JSON-RPC 2.0 transports for MCP servers (stdio and Streamable HTTP)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections import deque
from typing import Any, Protocol

import httpx

from duraagent.harness.domain._validation import Json, finite_json

from ._config import MCPServerConfig
from ._errors import MCPProtocolError, MCPTimeoutError, MCPTransportError

_STDIO_STREAM_LIMIT = 10 * 1024 * 1024
_CLOSE_GRACE_SECONDS = 1.0
_TERMINATE_GRACE_SECONDS = 1.0
_STDERR_TAIL_LINES = 20


def _reject_non_finite_constant(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _decode_json_object(raw: str, *, context: str) -> dict[str, Json]:
    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_constant)
    except ValueError as error:
        raise MCPProtocolError(f"{context}: invalid JSON ({error})") from error
    if not isinstance(parsed, dict):
        raise MCPProtocolError(f"{context}: expected JSON object")
    finite_json(parsed)
    return parsed


def _extract_rpc_result(message: dict[str, Json], *, server_name: str) -> dict[str, Json]:
    if "error" in message and message["error"] is not None:
        error_obj = message["error"]
        if isinstance(error_obj, dict):
            code = error_obj.get("code")
            msg = error_obj.get("message")
            data = error_obj.get("data")
            raise MCPProtocolError(
                f"MCP server {server_name!r} returned error: {msg or error_obj}",
                code=code if isinstance(code, int) and not isinstance(code, bool) else None,
                data=data,
            )
        raise MCPProtocolError(f"MCP server {server_name!r} returned error: {error_obj}")
    if "result" not in message:
        raise MCPProtocolError(f"MCP server {server_name!r} response missing 'result'")
    result = message["result"]
    if not isinstance(result, dict):
        raise MCPProtocolError(
            f"MCP server {server_name!r} response 'result' must be a JSON object"
        )
    return result


def _parse_sse_messages(body: str, *, server_name: str) -> list[dict[str, Json]]:
    messages: list[dict[str, Json]] = []
    data_lines: list[str] = []

    def flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        messages.append(_decode_json_object(payload, context=f"MCP SSE event from {server_name!r}"))

    for raw_line in body.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
    flush()
    return messages


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_GRACE_SECONDS)
        return
    except TimeoutError:
        pass
    if proc.returncode is not None:
        return
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_GRACE_SECONDS)


class MCPTransport(Protocol):
    async def start(self) -> None: ...

    def set_protocol_version(self, version: str) -> None: ...

    async def request(
        self,
        method: str,
        params: dict[str, Json] | None = None,
        *,
        timeout: float,
        cancelled: asyncio.Event | None = None,
    ) -> dict[str, Json]: ...

    async def notify(self, method: str, params: dict[str, Json] | None = None) -> None: ...

    async def close(self) -> None: ...


class StdioMCPTransport:
    """Line-delimited JSON-RPC 2.0 transport over a child process's stdio."""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._pending: dict[int, asyncio.Future[dict[str, Json]]] = {}
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._closed = False
        self._reader_error: MCPTransportError | None = None

    def set_protocol_version(self, version: str) -> None:
        del version

    async def start(self) -> None:
        if self._proc is not None:
            return
        assert self._config.command is not None
        env = self._config.resolve_env()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                self._config.command,
                *self._config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self._config.cwd,
                limit=_STDIO_STREAM_LIMIT,
                start_new_session=(os.name == "posix"),
            )
        except OSError as error:
            raise MCPTransportError(
                f"Failed to start stdio MCP server {self._config.name!r}: {error}"
            ) from error
        self._closed = False
        self._reader_error = None
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_tail.append(text)
        except asyncio.CancelledError:
            return
        except Exception:
            return

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return ""
        return f" (stderr: {' | '.join(self._stderr_tail)})"

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    message = _decode_json_object(
                        text, context=f"MCP stdio message from {self._config.name!r}"
                    )
                except MCPProtocolError:
                    continue
                if "id" not in message:
                    # Server notification; ignore.
                    continue
                if "method" in message and "result" not in message and "error" not in message:
                    # Server-initiated requests are unsupported; reply with method not found.
                    await self._send_raw(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                    continue
                msg_id = message["id"]
                if isinstance(msg_id, int) and not isinstance(msg_id, bool):
                    future = self._pending.pop(msg_id, None)
                    if future is not None and not future.done():
                        future.set_result(message)
        except asyncio.CancelledError:
            return
        except Exception as error:
            transport_error = MCPTransportError(
                f"MCP stdio server {self._config.name!r} read failed: {error}"
                f"{self._stderr_summary()}"
            )
            self._reader_error = transport_error
            self._fail_pending(transport_error)
            return
        if not self._closed:
            transport_error = MCPTransportError(
                f"MCP stdio server {self._config.name!r} closed stdout unexpectedly"
                f"{self._stderr_summary()}"
            )
            self._reader_error = transport_error
            self._fail_pending(transport_error)

    def _fail_pending(self, error: Exception) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for future in pending:
            if not future.done():
                future.set_exception(error)

    async def _send_raw(self, payload: dict[str, Json]) -> None:
        if self._proc is None or self._proc.stdin is None or self._closed:
            raise MCPTransportError(f"MCP stdio server {self._config.name!r} is not running")
        encoded = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode(
            "utf-8"
        )
        async with self._write_lock:
            if self._proc.stdin.is_closing():
                raise MCPTransportError(f"MCP stdio server {self._config.name!r} stdin is closed")
            try:
                self._proc.stdin.write(encoded)
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as error:
                raise MCPTransportError(
                    f"Failed to write to MCP stdio server {self._config.name!r}: {error}"
                    f"{self._stderr_summary()}"
                ) from error

    async def notify(self, method: str, params: dict[str, Json] | None = None) -> None:
        payload: dict[str, Json] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_raw(payload)

    async def request(
        self,
        method: str,
        params: dict[str, Json] | None = None,
        *,
        timeout: float,
        cancelled: asyncio.Event | None = None,
    ) -> dict[str, Json]:
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError("MCP request cancelled")
        if self._proc is None or self._closed:
            raise MCPTransportError(f"MCP stdio server {self._config.name!r} is not running")
        if self._reader_error is not None:
            raise self._reader_error
        if self._reader_task is not None and self._reader_task.done():
            raise MCPTransportError(
                f"MCP stdio server {self._config.name!r} reader is not running"
                f"{self._stderr_summary()}"
            )

        self._next_id += 1
        request_id = self._next_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Json]] = loop.create_future()
        self._pending[request_id] = future

        payload: dict[str, Json] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            await self._send_raw(payload)
        except Exception:
            self._pending.pop(request_id, None)
            raise

        cancel_task = asyncio.create_task(cancelled.wait()) if cancelled is not None else None
        try:
            waiters: set[asyncio.Future[Any]] = {future}
            if cancel_task is not None:
                waiters.add(cancel_task)
            done, _ = await asyncio.wait(
                waiters,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task is not None and (
                cancel_task in done or (cancelled and cancelled.is_set())
            ):
                raise asyncio.CancelledError("MCP request cancelled")
            if future not in done:
                self._pending.pop(request_id, None)
                with contextlib.suppress(Exception):
                    await self.notify(
                        "notifications/cancelled",
                        {"requestId": request_id, "reason": "timeout"},
                    )
                raise MCPTimeoutError(
                    f"MCP stdio server {self._config.name!r} timed out on {method!r} "
                    f"after {timeout}s"
                )
            message = future.result()
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            with contextlib.suppress(Exception):
                await self.notify(
                    "notifications/cancelled",
                    {"requestId": request_id, "reason": "cancelled"},
                )
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancel_task

        return _extract_rpc_result(message, server_name=self._config.name)

    async def close(self) -> None:
        self._closed = True
        self._reader_error = None
        self._fail_pending(MCPTransportError(f"MCP stdio server {self._config.name!r} closed"))
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=_CLOSE_GRACE_SECONDS)
            except TimeoutError:
                await _terminate_process(proc)
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._reader_task = None
        self._stderr_task = None


class StreamableHTTPMCPTransport:
    """Streamable HTTP JSON-RPC 2.0 transport via httpx."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._protocol_version: str | None = None
        self._next_id = 0

    def set_protocol_version(self, version: str) -> None:
        self._protocol_version = version

    async def start(self) -> None:
        if self._client is not None:
            return
        self._client = httpx.AsyncClient(
            transport=self._http_transport,
            headers=self._config.resolve_headers(),
        )

    def _request_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        if self._protocol_version is not None:
            headers["MCP-Protocol-Version"] = self._protocol_version
        return headers

    async def notify(self, method: str, params: dict[str, Json] | None = None) -> None:
        if self._client is None:
            raise MCPTransportError(f"MCP HTTP server {self._config.name!r} is not started")
        assert self._config.url is not None
        payload: dict[str, Json] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        try:
            response = await self._client.post(
                self._config.url,
                json=payload,
                headers=self._request_headers(),
                timeout=float(self._config.request_timeout_seconds),
            )
        except httpx.TimeoutException as error:
            raise MCPTimeoutError(
                f"MCP HTTP server {self._config.name!r} timed out on notification {method!r}"
            ) from error
        except httpx.HTTPError as error:
            raise MCPTransportError(
                f"MCP HTTP server {self._config.name!r} notification {method!r} failed: {error}"
            ) from error
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        if response.status_code not in (200, 202, 204):
            raise MCPTransportError(
                f"MCP HTTP server {self._config.name!r} rejected notification {method!r} "
                f"with HTTP {response.status_code}: {response.text[:200]}"
            )

    async def request(
        self,
        method: str,
        params: dict[str, Json] | None = None,
        *,
        timeout: float,
        cancelled: asyncio.Event | None = None,
    ) -> dict[str, Json]:
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError("MCP request cancelled")
        if self._client is None:
            raise MCPTransportError(f"MCP HTTP server {self._config.name!r} is not started")
        assert self._config.url is not None

        self._next_id += 1
        request_id = self._next_id
        payload: dict[str, Json] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params

        http_task = asyncio.create_task(
            self._client.post(
                self._config.url,
                json=payload,
                headers=self._request_headers(),
                timeout=timeout,
            )
        )
        cancel_task = asyncio.create_task(cancelled.wait()) if cancelled is not None else None
        try:
            waiters: set[asyncio.Future[Any]] = {http_task}
            if cancel_task is not None:
                waiters.add(cancel_task)
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            if cancel_task is not None and (
                cancel_task in done or (cancelled and cancelled.is_set())
            ):
                http_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await http_task
                with contextlib.suppress(Exception):
                    await self.notify(
                        "notifications/cancelled",
                        {"requestId": request_id, "reason": "cancelled"},
                    )
                raise asyncio.CancelledError("MCP request cancelled")
            try:
                response = http_task.result()
            except httpx.TimeoutException as error:
                raise MCPTimeoutError(
                    f"MCP HTTP server {self._config.name!r} timed out on {method!r} "
                    f"after {timeout}s"
                ) from error
            except httpx.HTTPError as error:
                raise MCPTransportError(
                    f"MCP HTTP server {self._config.name!r} request {method!r} failed: {error}"
                ) from error
        except asyncio.CancelledError:
            if not http_task.done():
                http_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await http_task
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancel_task

        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        if response.status_code < 200 or response.status_code >= 300:
            raise MCPTransportError(
                f"MCP HTTP server {self._config.name!r} returned HTTP {response.status_code} "
                f"for {method!r}: {response.text[:200]}"
            )

        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type == "application/json":
            message = _decode_json_object(
                response.text, context=f"MCP HTTP response from {self._config.name!r}"
            )
            return _extract_rpc_result(message, server_name=self._config.name)
        if content_type == "text/event-stream":
            messages = _parse_sse_messages(response.text, server_name=self._config.name)
            for message in messages:
                if message.get("id") == request_id:
                    return _extract_rpc_result(message, server_name=self._config.name)
            raise MCPProtocolError(
                f"MCP HTTP server {self._config.name!r} SSE stream ended without response "
                f"for request {request_id}"
            )
        raise MCPProtocolError(
            f"MCP HTTP server {self._config.name!r} returned unsupported content-type "
            f"{content_type!r}"
        )

    async def close(self) -> None:
        client = self._client
        self._client = None
        session_id = self._session_id
        self._session_id = None
        self._protocol_version = None
        if client is None:
            return
        try:
            if session_id is not None and self._config.url is not None:
                with contextlib.suppress(Exception):
                    await client.delete(
                        self._config.url,
                        headers={"Mcp-Session-Id": session_id},
                        timeout=min(float(self._config.request_timeout_seconds), 5.0),
                    )
        finally:
            await client.aclose()
