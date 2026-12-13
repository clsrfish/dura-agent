from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import httpx

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import (
    Json,
    finite_json,
    matches_schema,
    nonblank,
    revalidated,
)
from duraagent.harness.runtime import (
    ModelContext,
    ModelDescriptor,
    ModelResponse,
    parse_model_selector,
)


@dataclass
class _Gate:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_request: float = 0.0


_gates: WeakKeyDictionary[asyncio.AbstractEventLoop, _Gate] = WeakKeyDictionary()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def _request_slot(timeout: float) -> AsyncIterator[_Gate]:
    loop = asyncio.get_running_loop()
    gate = _gates.setdefault(loop, _Gate())
    async with asyncio.timeout(timeout):
        async with gate.lock:
            await asyncio.sleep(max(0.0, gate.next_request - loop.time()))
            try:
                yield gate
            finally:
                gate.next_request = max(gate.next_request, loop.time() + 1.0)


def _cooldown(gate: _Gate, header: str | None) -> None:
    gate.next_request = asyncio.get_running_loop().time() + _retry_delay(header)


def _retry_delay(header: str | None) -> float:
    if header is None:
        return 1.0
    try:
        delay = float(header)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds()
        except ValueError, TypeError, OverflowError:
            logger.warning("GitHub Copilot returned an invalid Retry-After header")
            return 1.0
    if not math.isfinite(delay):
        logger.warning("GitHub Copilot returned a non-finite Retry-After header")
        return 1.0
    return max(1.0, delay)


def _wire_id(scope_id: str, call_id: str) -> str:
    origin = json.dumps([scope_id, call_id]).encode()
    return "call_" + hashlib.sha256(origin).hexdigest()[:32]


def _json(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _messages(value: ModelContext) -> list[dict[str, Json]]:
    messages: list[dict[str, Json]] = []
    origins = {
        event.call_id: event.origin
        for event in value.events
        if isinstance(event, ToolCallRequestEvent)
    }
    if value.system_prompt:
        messages.append({"role": "system", "content": value.system_prompt})
    if value.prompt is not None:
        messages.append({"role": "user", "content": value.prompt})
    pending_tools: set[tuple[str, str]] = set()
    deferred: list[dict[str, Json]] = []
    for event in value.events:
        if isinstance(event, UserInputEvent):
            target = deferred if pending_tools else messages
            target.append({"role": "user", "content": event.content})
        elif isinstance(event, ExternalInputEvent):
            target = deferred if pending_tools else messages
            target.append(
                {
                    "role": "user",
                    "content": _json(
                        {
                            "source": event.source,
                            "name": event.name,
                            "value": event.value,
                        }
                    ),
                }
            )
        elif isinstance(event, ModelResultEvent):
            if deferred:
                messages.extend(deferred)
                deferred.clear()
            message: dict[str, Json] = {
                "role": "assistant",
                "content": event.content
                if event.outcome == "succeeded"
                else _json({"outcome": event.outcome, "error": event.error}),
            }
            if event.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": _wire_id(event.call_id, tool.tool_call_id),
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "arguments": _json(tool.arguments),
                        },
                    }
                    for tool in event.tool_calls
                ]
                pending_tools.update(
                    (event.call_id, tool.tool_call_id) for tool in event.tool_calls
                )
            messages.append(message)
        elif isinstance(event, ToolResultEvent):
            origin = origins.get(event.call_id)
            if origin is None:
                raise ValueError("Conversation tool result lacks its accepted request")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _wire_id(origin.call_id, origin.key),
                    "content": _json({"outcome": event.outcome, "result": event.result}),
                }
            )
            pending_tools.discard((origin.call_id, origin.key))
            if not pending_tools and deferred:
                messages.extend(deferred)
                deferred.clear()
    if deferred:
        messages.extend(deferred)
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("GitHub Copilot input requires a user message or explicit child prompt")
    return messages


def _object(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _original_response(raw: object) -> dict:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("GitHub Copilot did not expose its original response")
    return raw


def _finish_reason(raw: dict) -> str:
    if "stop_reason" in raw:
        reason = raw["stop_reason"]
    else:
        choices = raw.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("GitHub Copilot must return one original response choice")
        reason = choices[0].get("finish_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("GitHub Copilot response is missing its finish reason")
    return {"max_tokens": "length", "tool_use": "tool_calls", "stop_sequence": "stop"}.get(
        reason, reason
    )


def _metadata(raw: dict) -> ModelResponseMetadata:
    usage = raw.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError("GitHub Copilot usage must be an object")
    usage = {} if usage is None else usage
    if "stop_reason" in raw:
        input_tokens = usage.get("input_tokens")
        cached = [
            usage.get(name) for name in ("cache_read_input_tokens", "cache_creation_input_tokens")
        ]
        for value in [input_tokens, *cached]:
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("GitHub Copilot input usage must be nonnegative integers")
        if input_tokens is not None:
            input_tokens += sum(value for value in cached if value is not None)
        output_tokens = usage.get("output_tokens")
    else:
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
    return ModelResponseMetadata(
        response_id=raw.get("id"),
        model=raw.get("model"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _response(
    session_id: str,
    call_id: str,
    value: ModelContext,
    response: object,
    reason: str,
    metadata: ModelResponseMetadata,
) -> ModelResponse:
    from litellm.types.utils import Choices
    from litellm.types.utils import ModelResponse as LiteLLMResponse

    if (
        not isinstance(response, LiteLLMResponse)
        or len(response.choices) != 1
        or not isinstance(response.choices[0], Choices)
    ):
        raise ValueError("GitHub Copilot must return exactly one non-streaming response choice")
    choice = response.choices[0]
    message = choice.message
    if message.role != "assistant" or message.function_call is not None:
        raise ValueError("GitHub Copilot returned an unsupported message shape")
    refusal = getattr(message, "refusal", None)
    if refusal is not None:
        if not isinstance(refusal, str) or not refusal.strip():
            raise ValueError("GitHub Copilot returned an invalid refusal")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            outcome="failed",
            error=refusal,
            stop_reason=reason,
            metadata=metadata,
        )
    tool_calls = []
    tools = {tool.name: tool for tool in value.tools}
    for call in message.tool_calls or ():
        if call.type != "function" or call.function.name not in tools:
            raise ValueError("GitHub Copilot proposed an unavailable tool")
        if not isinstance(call.function.arguments, str):
            raise ValueError("GitHub Copilot tool arguments must be JSON text")
        arguments: Json = json.loads(call.function.arguments, object_pairs_hook=_object)
        if not isinstance(arguments, dict):
            raise ValueError("GitHub Copilot tool arguments must be a JSON object")
        finite_json(arguments)
        matches_schema(arguments, tools[call.function.name].input_schema)
        tool_calls.append(
            ModelToolCall(
                tool_call_id=call.id,
                name=call.function.name,
                arguments=arguments,
            )
        )
    if (reason == "tool_calls" and not tool_calls) or (
        reason in {"stop", "end_turn"} and tool_calls
    ):
        raise ValueError("GitHub Copilot finish reason disagrees with its tool calls")
    content = message.content
    if content is None and (tool_calls or reason not in {"stop", "end_turn"}):
        content = ""
    if not isinstance(content, str):
        raise ValueError("GitHub Copilot response lacks text or tool calls")
    return ModelResponse(
        session_id=session_id,
        call_id=call_id,
        content=content,
        tool_calls=tuple(tool_calls),
        stop_reason=reason,
        metadata=metadata,
    )


@dataclass(frozen=True, kw_only=True)
class InstanceConfig:
    provider_id: str = "github-copilot"
    timeout: float | int = 30.0

    def __post_init__(self):
        nonblank(self.provider_id, "provider instance identity")
        if (
            type(self.timeout) not in {int, float}
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("GitHub Copilot timeout must be a positive finite number")


class GitHubCopilotProvider:
    """Single-completion adapter; Harness execution owns tools and durable progress."""

    def __init__(self, *, instance_id: str = "github-copilot", timeout: float = 30.0):
        config = InstanceConfig(provider_id=instance_id, timeout=timeout)
        self.timeout = float(config.timeout)
        self.instance_id = config.provider_id

    async def models(self) -> tuple[ModelDescriptor, ...]:
        from litellm.llms.github_copilot.authenticator import Authenticator
        from litellm.llms.github_copilot.common_utils import (
            DEFAULT_GITHUB_COPILOT_API_BASE,
            get_copilot_default_headers,
        )

        async with _request_slot(self.timeout) as gate:
            authenticator = Authenticator()
            headers = get_copilot_default_headers(authenticator.get_api_key())
            base = authenticator.get_api_base() or DEFAULT_GITHUB_COPILOT_API_BASE
            address = urlsplit(base)
            if (
                address.scheme != "https"
                or not address.hostname
                or not address.hostname.endswith(".githubcopilot.com")
                or address.username is not None
                or address.password is not None
                or address.port not in (None, 443)
                or address.query
                or address.fragment
                or address.path not in ("", "/")
            ):
                raise ValueError("GitHub Copilot returned an invalid API endpoint")
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, follow_redirects=False
                ) as client:
                    response = await client.get(base.rstrip("/") + "/models", headers=headers)
            except httpx.TimeoutException as error:
                raise TimeoutError("GitHub Copilot model discovery timed out") from error
            except httpx.TransportError as error:
                raise ConnectionError("GitHub Copilot model discovery is unavailable") from error
            if response.status_code == 429:
                _cooldown(gate, response.headers.get("retry-after"))
                raise ConnectionError("GitHub Copilot model discovery was rate limited")
            if response.status_code >= 500:
                raise ConnectionError("GitHub Copilot model discovery is temporarily unavailable")
            if response.status_code in (401, 403):
                raise PermissionError("GitHub Copilot model discovery was not authorized")
            if response.status_code != 200:
                raise ValueError(
                    f"GitHub Copilot model discovery returned HTTP {response.status_code}"
                )
            payload = json.loads(response.text, object_pairs_hook=_object)
            finite_json(payload)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("GitHub Copilot model discovery requires a data array")
        models = []
        for item in payload["data"]:
            if not isinstance(item, dict):
                raise ValueError("GitHub Copilot model entry must be an object")
            vendor, model_id = item.get("vendor"), item.get("id")
            if not isinstance(vendor, str) or not vendor.strip():
                raise ValueError("GitHub Copilot model vendor must be nonblank text")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("GitHub Copilot model identity must be nonblank text")
            capabilities = item.get("capabilities")
            if not isinstance(capabilities, dict) or not isinstance(capabilities.get("type"), str):
                raise ValueError("GitHub Copilot model entry lacks its capability type")
            policy = item.get("policy")
            if policy is not None and (
                not isinstance(policy, dict) or not isinstance(policy.get("state"), str)
            ):
                raise ValueError("GitHub Copilot model policy must declare its state")
            endpoints = item.get("supported_endpoints")
            if endpoints is not None and (
                not isinstance(endpoints, list)
                or any(not isinstance(endpoint, str) for endpoint in endpoints)
            ):
                raise ValueError("GitHub Copilot supported endpoints must be an array of strings")
            if (
                capabilities["type"] != "chat"
                or (policy is not None and policy["state"] != "enabled")
                or (endpoints is not None and "/chat/completions" not in endpoints)
            ):
                continue
            raw_display_name = item.get("name")
            display_name = (
                raw_display_name.strip()
                if isinstance(raw_display_name, str) and raw_display_name.strip()
                else None
            )
            supports = capabilities.get("supports")
            reasoning_efforts: tuple[str, ...] | None = None
            if isinstance(supports, dict):
                raw_efforts = supports.get("reasoning_effort")
                if isinstance(raw_efforts, list) and all(
                    isinstance(effort, str) and effort.strip() for effort in raw_efforts
                ):
                    reasoning_efforts = tuple(
                        dict.fromkeys(effort.strip() for effort in raw_efforts)
                    )
                else:
                    reasoning_efforts = ()
            limits = capabilities.get("limits")
            max_context_window_tokens: int | None = None
            max_output_tokens: int | None = None
            if isinstance(limits, dict):
                raw_ctx = limits.get("max_context_window_tokens")
                if type(raw_ctx) is int and raw_ctx > 0:
                    max_context_window_tokens = raw_ctx
                raw_out = limits.get("max_output_tokens")
                if type(raw_out) is int and raw_out > 0:
                    max_output_tokens = raw_out
            models.append(
                ModelDescriptor(
                    provider_id=self.instance_id,
                    provider_type="github-copilot",
                    vendor=vendor.casefold(),
                    model_id=model_id,
                    display_name=display_name,
                    reasoning_efforts=reasoning_efforts,
                    max_context_window_tokens=max_context_window_tokens,
                    max_output_tokens=max_output_tokens,
                )
            )
        if len({model.name for model in models}) != len(models):
            raise ValueError("GitHub Copilot returned duplicate model identities")
        return tuple(models)

    async def complete(
        self, model_context: ModelContext, *, session_id: str, call_id: str
    ) -> ModelResponse:
        nonblank(session_id, "Session identity")
        nonblank(call_id, "Call identity")
        if not isinstance(model_context, ModelContext):
            raise ValueError("GitHub Copilot requires prepared ModelContext")
        value = revalidated(model_context)
        if any(event.session_id != session_id for event in value.events):
            raise ValueError("GitHub Copilot input belongs to another Session")
        if parse_model_selector(value.model.name)[0] != self.instance_id:
            raise ValueError("Select a model from this GitHub Copilot provider instance")
        if value.model.context_window_tokens is not None:
            raise ValueError("GitHub Copilot does not support a custom context-window budget yet")
        tools: list[dict[str, Json]] = []
        for tool in value.tools:
            if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool.name) is None:
                raise ValueError(
                    "GitHub Copilot tool names must use 1-64 letters, digits, '_' or '-'"
                )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": deepcopy(tool.input_schema),
                    },
                }
            )
        messages = _messages(value)
        model = next(
            (model for model in await self.models() if model.name == value.model.name),
            None,
        )
        if model is None:
            raise ValueError(
                f"Model is not available from GitHub Copilot instance {self.instance_id}"
            )
        import litellm
        from litellm.exceptions import (
            APIConnectionError,
            InternalServerError,
            RateLimitError,
            ServiceUnavailableError,
            Timeout,
        )
        from litellm.llms.github_copilot.authenticator import Authenticator
        from litellm.llms.github_copilot.common_utils import get_copilot_default_headers

        # LiteLLM otherwise downgrades GitHub Copilot system messages to assistant messages.
        litellm.disable_copilot_system_to_assistant = True
        originals: list[tuple[str, ModelResponseMetadata] | ValueError] = []

        # Capture before LiteLLM normalizes unknown finish reasons to successful stops.
        def capture(details: dict[str, object]) -> None:
            if details.get("log_event_type") == "post_api_call":
                try:
                    raw = _original_response(details.get("original_response"))
                    originals.append((_finish_reason(raw), _metadata(raw)))
                except ValueError as error:
                    originals.append(error)

        async with _request_slot(self.timeout) as gate:
            try:
                response = await litellm.acompletion(
                    model=f"github_copilot/{model.model_id}",
                    messages=messages,
                    tools=tools or None,
                    reasoning_effort=value.model.reasoning_effort,
                    n=1,
                    stream=False,
                    timeout=self.timeout,
                    num_retries=0,
                    fallbacks=[],
                    caching=False,
                    drop_params=False,
                    logger_fn=capture,
                    extra_headers={
                        **get_copilot_default_headers(Authenticator().get_api_key()),
                        "Idempotency-Key": _wire_id(session_id, call_id),
                    },
                )
            except RateLimitError as error:
                _cooldown(
                    gate,
                    error.response.headers.get("retry-after")
                    if error.response is not None
                    else None,
                )
                raise ConnectionError("GitHub Copilot request was rate limited") from error
            except Timeout as error:
                raise TimeoutError("GitHub Copilot request timed out") from error
            except (APIConnectionError, InternalServerError, ServiceUnavailableError) as error:
                raise ConnectionError(
                    "GitHub Copilot service is temporarily unavailable"
                ) from error
        if len(originals) != 1:
            raise ValueError("GitHub Copilot must expose exactly one original execution response")
        original = originals[0]
        if isinstance(original, ValueError):
            raise original
        reason, metadata = original
        return _response(session_id, call_id, value, response, reason, metadata)
