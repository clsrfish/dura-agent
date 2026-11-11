from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from weakref import WeakKeyDictionary

from duraagent.harness.domain import (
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
from duraagent.harness.runtime import ModelInput, ModelResponse


@dataclass
class _Gate:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_request: float = 0.0


_gates: WeakKeyDictionary[asyncio.AbstractEventLoop, _Gate] = WeakKeyDictionary()
logger = logging.getLogger(__name__)


def _retry_delay(header: str | None) -> float:
    if header is None:
        return 1.0
    try:
        delay = float(header)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            logger.warning("Copilot returned an invalid Retry-After header")
            return 1.0
    if not math.isfinite(delay):
        logger.warning("Copilot returned a non-finite Retry-After header")
        return 1.0
    return max(1.0, delay)


def _wire_id(scope_id: str, call_id: str) -> str:
    origin = json.dumps([scope_id, call_id]).encode()
    return "call_" + hashlib.sha256(origin).hexdigest()[:32]


def _json(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _messages(value: ModelInput) -> list[dict[str, Json]]:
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
    for event in value.events:
        if isinstance(event, UserInputEvent):
            messages.append({"role": "user", "content": event.content})
        elif isinstance(event, ModelResultEvent):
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
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("Copilot input requires a user message or explicit child prompt")
    return messages


def _object(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate tool argument key: {key}")
        result[key] = value
    return result


def _finish_reason(raw: object) -> str:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("Copilot did not expose its original response")
    if "stop_reason" in raw:
        reason = raw["stop_reason"]
    else:
        choices = raw.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Copilot must return one original response choice")
        reason = choices[0].get("finish_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Copilot response is missing its finish reason")
    return {"max_tokens": "length", "tool_use": "tool_calls", "stop_sequence": "stop"}.get(
        reason, reason
    )


def _response(
    session_id: str, call_id: str, value: ModelInput, response: object, reason: str
) -> ModelResponse:
    from litellm.types.utils import Choices
    from litellm.types.utils import ModelResponse as LiteLLMResponse

    if (
        not isinstance(response, LiteLLMResponse)
        or len(response.choices) != 1
        or not isinstance(response.choices[0], Choices)
    ):
        raise ValueError("Copilot must return exactly one non-streaming response choice")
    choice = response.choices[0]
    message = choice.message
    if message.role != "assistant" or message.function_call is not None:
        raise ValueError("Copilot returned an unsupported message shape")
    refusal = getattr(message, "refusal", None)
    if refusal is not None:
        if not isinstance(refusal, str) or not refusal.strip():
            raise ValueError("Copilot returned an invalid refusal")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            outcome="failed",
            error=refusal,
        )
    tool_calls = []
    tools = {tool.name: tool for tool in value.tools}
    for call in message.tool_calls or ():
        if call.type != "function" or call.function.name not in tools:
            raise ValueError("Copilot proposed an unavailable tool")
        if not isinstance(call.function.arguments, str):
            raise ValueError("Copilot tool arguments must be JSON text")
        arguments: Json = json.loads(call.function.arguments, object_pairs_hook=_object)
        if not isinstance(arguments, dict):
            raise ValueError("Copilot tool arguments must be a JSON object")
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
        raise ValueError("Copilot finish reason disagrees with its tool calls")
    content = message.content
    if content is None and (tool_calls or reason not in {"stop", "end_turn"}):
        content = ""
    if not isinstance(content, str):
        raise ValueError("Copilot response lacks text or tool calls")
    return ModelResponse(
        session_id=session_id,
        call_id=call_id,
        content=content,
        tool_calls=tuple(tool_calls),
        stop_reason=reason,
    )


class CopilotProvider:
    """Single-completion adapter; Harness execution owns tools and durable progress."""

    def __init__(self, *, timeout: float = 30.0):
        if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Copilot timeout must be a positive finite number")
        self.timeout = timeout

    async def complete(
        self, model_input: ModelInput, *, session_id: str, call_id: str
    ) -> ModelResponse:
        nonblank(session_id, "Session identity")
        nonblank(call_id, "Call identity")
        if not isinstance(model_input, ModelInput):
            raise ValueError("Copilot requires prepared ModelInput")
        value = revalidated(model_input)
        if any(event.session_id != session_id for event in value.events):
            raise ValueError("Copilot input belongs to another Session")
        model = value.model.name
        if (
            not model.startswith("github_copilot/")
            or not model.removeprefix("github_copilot/").strip()
        ):
            raise ValueError("Select an explicit github_copilot/<model-id> model")
        if value.model.context_window_tokens is not None:
            raise ValueError("Copilot does not support a custom context-window budget yet")
        tools: list[dict[str, Json]] = []
        for tool in value.tools:
            if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool.name) is None:
                raise ValueError("Copilot tool names must use 1-64 letters, digits, '_' or '-'")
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

        # LiteLLM otherwise downgrades Copilot system messages to assistant messages.
        litellm.disable_copilot_system_to_assistant = True
        reasons: list[str | ValueError] = []

        # Capture before LiteLLM normalizes unknown finish reasons to successful stops.
        def capture(details: dict[str, object]) -> None:
            if details.get("log_event_type") == "post_api_call":
                try:
                    reasons.append(_finish_reason(details.get("original_response")))
                except ValueError as error:
                    reasons.append(error)

        loop = asyncio.get_running_loop()
        gate = _gates.setdefault(loop, _Gate())
        async with asyncio.timeout(self.timeout):
            async with gate.lock:
                await asyncio.sleep(max(0.0, gate.next_request - loop.time()))
                delay = 1.0
                try:
                    response = await litellm.acompletion(
                        model=model,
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
                    delay = _retry_delay(
                        error.response.headers.get("retry-after")
                        if error.response is not None
                        else None
                    )
                    raise ConnectionError("Copilot request was rate limited") from error
                except Timeout as error:
                    raise TimeoutError("Copilot request timed out") from error
                except (APIConnectionError, InternalServerError, ServiceUnavailableError) as error:
                    raise ConnectionError("Copilot service is temporarily unavailable") from error
                finally:
                    gate.next_request = loop.time() + delay
        if len(reasons) != 1:
            raise ValueError("Copilot must expose exactly one original execution response")
        reason = reasons[0]
        if isinstance(reason, ValueError):
            raise reason
        return _response(session_id, call_id, value, response, reason)
