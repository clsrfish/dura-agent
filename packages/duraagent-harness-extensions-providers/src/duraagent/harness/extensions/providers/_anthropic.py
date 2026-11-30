"""Anthropic Messages API provider adapter."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from urllib.parse import urlencode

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
from duraagent.harness.domain._validation import Json, finite_json, matches_schema, nonblank
from duraagent.harness.runtime import (
    EphemeralUpdate,
    ModelDescriptor,
    ModelInput,
    ModelResponse,
    emit_ephemeral,
    has_ephemeral_subscribers,
)

from ._common import (
    canonical_json,
    resolve_api_key,
    send_json_request,
    send_sse_or_json_request,
    strict_json_object,
    validate_base_url,
    validate_headers,
    validate_model_input,
    validate_models_catalog,
    validate_timeout,
    validate_tool_name,
    wire_id,
)
from ._errors import ProviderHTTPError

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"

_ANTHROPIC_STREAM_ERROR_STATUS = {
    "invalid_request_error": 400,
    "request_too_large": 413,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


def _raise_anthropic_stream_error(
    error: object,
    *,
    provider_id: str,
    body: str,
) -> None:
    if isinstance(error, dict):
        raw_type = error.get("type")
        err_type = (
            raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "stream_error"
        )
        raw_message = error.get("message")
        err_message = (
            raw_message.strip()
            if isinstance(raw_message, str) and raw_message.strip()
            else json.dumps(error, ensure_ascii=False)
        )
        status_code = _ANTHROPIC_STREAM_ERROR_STATUS.get(err_type, 500)
    else:
        err_type = "stream_error"
        err_message = str(error) if error is not None else "Unknown stream error"
        status_code = 500
    raise ProviderHTTPError(
        status_code=status_code,
        message=f"Anthropic stream error ({err_type}): {err_message}",
        body=body,
        provider_id=provider_id,
    )


@dataclass(frozen=True, kw_only=True)
class AnthropicConfig:
    provider_id: str = "anthropic"
    vendor: str = "anthropic"
    base_url: str = DEFAULT_ANTHROPIC_BASE_URL
    api_key: str | None = None
    api_key_env: str | None = "ANTHROPIC_API_KEY"
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION
    max_tokens: int = 4096
    models: list[str] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 60.0

    def __post_init__(self) -> None:
        nonblank(self.provider_id, "provider_id")
        nonblank(self.vendor, "vendor")
        nonblank(self.anthropic_version, "anthropic_version")
        base_url = validate_base_url(self.base_url, field_name="base_url")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string or None")
        if self.api_key_env is not None:
            nonblank(self.api_key_env, "api_key_env")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("Anthropic max_tokens must be a positive integer")
        models = validate_models_catalog(self.models, provider_name="Anthropic")
        headers = validate_headers(self.headers)
        timeout = validate_timeout(self.timeout, provider_name="Anthropic")
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "headers", headers)
        object.__setattr__(self, "timeout", timeout)

    def public_config(self) -> dict[str, Json]:
        config: dict[str, Json] = {
            "provider_id": self.provider_id,
            "vendor": self.vendor,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "anthropic_version": self.anthropic_version,
            "max_tokens": self.max_tokens,
            "models": list(self.models) if self.models is not None else None,
            "timeout": self.timeout,
        }
        return config


def _append_user_block(messages: list[dict[str, Json]], block: dict[str, Json]) -> None:
    if messages and messages[-1]["role"] == "user":
        content = messages[-1]["content"]
        if isinstance(content, list):
            content.append(block)
            return
    messages.append({"role": "user", "content": [block]})


def _append_assistant_blocks(messages: list[dict[str, Json]], blocks: list[Json]) -> None:
    if not blocks:
        return
    if messages and messages[-1]["role"] == "assistant":
        content = messages[-1]["content"]
        if isinstance(content, list):
            content.extend(blocks)
            return
    messages.append({"role": "assistant", "content": blocks})


def _build_messages(value: ModelInput) -> list[Json]:
    messages: list[dict[str, Json]] = []
    origins = {
        event.call_id: event.origin
        for event in value.events
        if isinstance(event, ToolCallRequestEvent)
    }
    if value.prompt:
        _append_user_block(messages, {"type": "text", "text": value.prompt})
    pending_tools: set[tuple[str, str]] = set()
    deferred: list[dict[str, Json]] = []
    for event in value.events:
        if isinstance(event, UserInputEvent):
            if not event.content:
                continue
            block: dict[str, Json] = {"type": "text", "text": event.content}
            if pending_tools:
                deferred.append(block)
            else:
                _append_user_block(messages, block)
        elif isinstance(event, ExternalInputEvent):
            block = {
                "type": "text",
                "text": canonical_json(
                    {
                        "source": event.source,
                        "name": event.name,
                        "value": event.value,
                    }
                ),
            }
            if pending_tools:
                deferred.append(block)
            else:
                _append_user_block(messages, block)
        elif isinstance(event, ModelResultEvent):
            if deferred:
                for item in deferred:
                    _append_user_block(messages, item)
                deferred.clear()
            blocks: list[Json] = []
            text = (
                event.content
                if event.outcome == "succeeded"
                else canonical_json({"outcome": event.outcome, "error": event.error})
            )
            if text:
                blocks.append({"type": "text", "text": text})
            if event.tool_calls:
                for tool in event.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": wire_id(event.call_id, tool.tool_call_id, prefix="toolu_"),
                            "name": tool.name,
                            "input": deepcopy(tool.arguments),
                        }
                    )
                pending_tools.update(
                    (event.call_id, tool.tool_call_id) for tool in event.tool_calls
                )
            _append_assistant_blocks(messages, blocks)
        elif isinstance(event, ToolResultEvent):
            origin = origins.get(event.call_id)
            if origin is None:
                raise ValueError("Conversation tool result lacks its accepted request")
            _append_user_block(
                messages,
                {
                    "type": "tool_result",
                    "tool_use_id": wire_id(origin.call_id, origin.key, prefix="toolu_"),
                    "content": canonical_json({"outcome": event.outcome, "result": event.result}),
                    "is_error": event.outcome != "succeeded",
                },
            )
            pending_tools.discard((origin.call_id, origin.key))
            if not pending_tools and deferred:
                for item in deferred:
                    _append_user_block(messages, item)
                deferred.clear()
    if deferred:
        for item in deferred:
            _append_user_block(messages, item)
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("Anthropic input requires a user message or explicit child prompt")
    return list(messages)


def _parse_metadata(raw: dict[str, Json]) -> ModelResponseMetadata:
    usage = raw.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError("Anthropic usage must be a JSON object")
    usage_map = {} if usage is None else usage
    response_id = raw.get("id")
    model = raw.get("model")
    if response_id is not None and (not isinstance(response_id, str) or not response_id.strip()):
        raise ValueError("Anthropic response id must be nonblank text")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("Anthropic response model must be nonblank text")
    raw_input = usage_map.get("input_tokens")
    raw_cache_read = usage_map.get("cache_read_input_tokens")
    raw_cache_creation = usage_map.get("cache_creation_input_tokens")
    for token_count in (raw_input, raw_cache_read, raw_cache_creation):
        if token_count is not None and (type(token_count) is not int or token_count < 0):
            raise ValueError("Anthropic input usage counts must be nonnegative integers")
    input_tokens: int | None = None
    if isinstance(raw_input, int) and not isinstance(raw_input, bool):
        input_tokens = raw_input
        if isinstance(raw_cache_read, int) and not isinstance(raw_cache_read, bool):
            input_tokens += raw_cache_read
        if isinstance(raw_cache_creation, int) and not isinstance(raw_cache_creation, bool):
            input_tokens += raw_cache_creation
    raw_output = usage_map.get("output_tokens")
    if raw_output is not None and (type(raw_output) is not int or raw_output < 0):
        raise ValueError("Anthropic output_tokens must be a nonnegative integer")
    output_tokens = (
        raw_output if isinstance(raw_output, int) and not isinstance(raw_output, bool) else None
    )
    return ModelResponseMetadata(
        response_id=response_id,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _parse_response(
    *,
    session_id: str,
    call_id: str,
    value: ModelInput,
    raw: dict[str, Json],
) -> ModelResponse:
    if raw.get("role") != "assistant":
        raise ValueError("Anthropic response must have role 'assistant'")
    raw_reason = raw.get("stop_reason")
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raise ValueError("Anthropic response is missing its stop_reason")
    reason = {
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "stop_sequence": "stop",
    }.get(raw_reason, raw_reason)
    metadata = _parse_metadata(raw)
    content_blocks = raw.get("content")
    if not isinstance(content_blocks, list):
        raise ValueError("Anthropic response content must be a list of content blocks")
    tools = {tool.name: tool for tool in value.tools}
    text_parts: list[str] = []
    tool_calls: list[ModelToolCall] = []
    for block in content_blocks:
        if not isinstance(block, dict):
            raise ValueError("Anthropic content block must be an object")
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("Anthropic text block must contain string text")
            text_parts.append(text)
        elif block_type == "tool_use":
            tc_id = block.get("id")
            name = block.get("name")
            arguments = block.get("input")
            if not isinstance(tc_id, str) or not tc_id.strip():
                raise ValueError("Anthropic tool_use block is missing id")
            if not isinstance(name, str) or name not in tools:
                raise ValueError("Anthropic proposed an unavailable tool")
            if not isinstance(arguments, dict):
                raise ValueError("Anthropic tool_use input must be a JSON object")
            finite_json(arguments)
            matches_schema(arguments, tools[name].input_schema)
            tool_calls.append(ModelToolCall(tool_call_id=tc_id, name=name, arguments=arguments))
    content = "".join(text_parts)
    if reason == "refusal":
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            outcome="failed",
            error=content.strip() or "Anthropic refused the request",
            stop_reason=reason,
            metadata=metadata,
        )
    if (reason == "tool_calls" and not tool_calls) or (
        reason in {"stop", "end_turn"} and tool_calls
    ):
        raise ValueError("Anthropic stop_reason disagrees with its tool calls")
    return ModelResponse(
        session_id=session_id,
        call_id=call_id,
        content=content,
        tool_calls=tuple(tool_calls),
        stop_reason=reason,
        metadata=metadata,
    )


class AnthropicProvider:
    """Anthropic Messages API provider adapter."""

    def __init__(
        self,
        config: AnthropicConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self.provider_id = config.provider_id
        self.provider_type = "anthropic"
        self.vendor = config.vendor
        self._transport = transport

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        api_key = resolve_api_key(
            self._config.api_key,
            self._config.api_key_env,
            required=True,
            provider_name="Anthropic",
        )
        assert api_key is not None
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": self._config.anthropic_version,
        }
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        headers.update(self._config.headers)
        return headers

    async def models(self) -> tuple[ModelDescriptor, ...]:
        if self._config.models is not None:
            return tuple(
                ModelDescriptor(
                    provider_id=self.provider_id,
                    provider_type=self.provider_type,
                    vendor=self.vendor,
                    model_id=model_id,
                )
                for model_id in self._config.models
            )
        descriptors: list[ModelDescriptor] = []
        seen_cursors: set[str] = set()
        after_id: str | None = None
        while True:
            params: dict[str, str | int] = {"limit": 1000}
            if after_id is not None:
                params["after_id"] = after_id
            payload = await send_json_request(
                method="GET",
                url=f"{self._config.base_url}/models?{urlencode(params)}",
                headers=self._headers(),
                timeout=self._config.timeout,
                provider_name="Anthropic",
                provider_id=self.provider_id,
                transport=self._transport,
            )
            data = payload.get("data")
            if not isinstance(data, list):
                raise ValueError("Anthropic model discovery requires a data array")
            for item in data:
                if not isinstance(item, dict):
                    raise ValueError("Anthropic model entry must be an object")
                model_id = item.get("id")
                if not isinstance(model_id, str) or not model_id.strip():
                    raise ValueError("Anthropic model id must be nonblank text")
                descriptors.append(
                    ModelDescriptor(
                        provider_id=self.provider_id,
                        provider_type=self.provider_type,
                        vendor=self.vendor,
                        model_id=model_id,
                    )
                )
            if payload.get("has_more") is not True:
                break
            last_id = payload.get("last_id")
            if not isinstance(last_id, str) or not last_id.strip() or last_id in seen_cursors:
                break
            seen_cursors.add(last_id)
            after_id = last_id
        if len({descriptor.name for descriptor in descriptors}) != len(descriptors):
            raise ValueError("Anthropic returned duplicate model identities")
        return tuple(descriptors)

    async def complete(
        self, model_input: ModelInput, *, session_id: str, call_id: str
    ) -> ModelResponse:
        value, model_id = validate_model_input(
            model_input,
            session_id=session_id,
            call_id=call_id,
            provider_id=self.provider_id,
            vendor=self.vendor,
            provider_name="Anthropic",
        )
        available = await self.models()
        if not any(descriptor.name == value.model.name for descriptor in available):
            raise ValueError(
                f"Model {value.model.name!r} is not available from Anthropic "
                f"instance {self.provider_id!r}"
            )
        tools: list[Json] = []
        for tool in value.tools:
            validate_tool_name(tool.name, provider_name="Anthropic")
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": deepcopy(tool.input_schema),
                }
            )
        messages = _build_messages(value)
        streaming = has_ephemeral_subscribers(session_id)
        request_body: dict[str, Json] = {
            "model": model_id,
            "max_tokens": self._config.max_tokens,
            "messages": messages,
        }
        if streaming:
            request_body["stream"] = True
        if value.system_prompt:
            request_body["system"] = value.system_prompt
        if tools:
            request_body["tools"] = tools
        url = f"{self._config.base_url}/messages"
        headers = self._headers(idempotency_key=wire_id(session_id, call_id, prefix="toolu_"))
        if not streaming:
            raw = await send_json_request(
                method="POST",
                url=url,
                headers=headers,
                timeout=self._config.timeout,
                provider_name="Anthropic",
                provider_id=self.provider_id,
                payload=request_body,
                transport=self._transport,
            )
        else:
            raw = await self._complete_streaming(
                url=url,
                headers=headers,
                request_body=request_body,
                session_id=session_id,
                call_id=call_id,
            )
        return _parse_response(
            session_id=session_id,
            call_id=call_id,
            value=value,
            raw=raw,
        )

    async def _complete_streaming(
        self,
        *,
        url: str,
        headers: dict[str, str],
        request_body: dict[str, Json],
        session_id: str,
        call_id: str,
    ) -> dict[str, Json]:
        response_id: str | None = None
        response_model: str | None = None
        role: str = "assistant"
        stop_reason: str | None = None
        usage: dict[str, Json] = {}
        blocks_by_index: dict[int, dict[str, object]] = {}

        def on_event(event_name: str | None, data: str) -> None:
            nonlocal response_id, response_model, role, stop_reason
            stripped = data.strip()
            if not stripped:
                return
            payload = json.loads(stripped, object_pairs_hook=strict_json_object)
            if not isinstance(payload, dict):
                raise ValueError("Anthropic stream event must be a JSON object")
            event_type = payload.get("type") or event_name
            if event_type == "message_start":
                message = payload.get("message")
                if isinstance(message, dict):
                    if isinstance(message.get("id"), str) and message["id"].strip():
                        response_id = message["id"]
                    if isinstance(message.get("model"), str) and message["model"].strip():
                        response_model = message["model"]
                    if isinstance(message.get("role"), str):
                        role = message["role"]
                    if isinstance(message.get("usage"), dict):
                        usage.update(message["usage"])
            elif event_type == "content_block_start":
                idx = payload.get("index")
                block = payload.get("content_block")
                if type(idx) is int and idx >= 0 and isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        initial_text = block.get("text")
                        parts = (
                            [initial_text] if isinstance(initial_text, str) and initial_text else []
                        )
                        if parts:
                            emit_ephemeral(
                                EphemeralUpdate(
                                    session_id=session_id,
                                    call_id=call_id,
                                    kind="model_delta",
                                    text=parts[0],
                                )
                            )
                        blocks_by_index[idx] = {"type": "text", "parts": parts}
                    elif btype == "tool_use":
                        blocks_by_index[idx] = {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "input": block.get("input"),
                            "json_parts": [],
                        }
            elif event_type == "content_block_delta":
                idx = payload.get("index")
                delta = payload.get("delta")
                if type(idx) is int and idx in blocks_by_index and isinstance(delta, dict):
                    entry = blocks_by_index[idx]
                    dtype = delta.get("type")
                    if dtype == "text_delta" and entry.get("type") == "text":
                        delta_text = delta.get("text")
                        if isinstance(delta_text, str) and delta_text:
                            parts = entry["parts"]
                            if isinstance(parts, list):
                                parts.append(delta_text)
                            emit_ephemeral(
                                EphemeralUpdate(
                                    session_id=session_id,
                                    call_id=call_id,
                                    kind="model_delta",
                                    text=delta_text,
                                )
                            )
                    elif dtype == "input_json_delta" and entry.get("type") == "tool_use":
                        partial = delta.get("partial_json")
                        if isinstance(partial, str) and partial:
                            json_parts = entry["json_parts"]
                            if isinstance(json_parts, list):
                                json_parts.append(partial)
            elif event_type == "message_delta":
                delta = payload.get("delta")
                if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                    stop_reason = delta["stop_reason"]
                if isinstance(payload.get("usage"), dict):
                    usage.update(payload["usage"])
            elif event_type == "error":
                _raise_anthropic_stream_error(
                    payload.get("error"),
                    provider_id=self.provider_id,
                    body=stripped,
                )

        fallback = await send_sse_or_json_request(
            url=url,
            headers=headers,
            timeout=self._config.timeout,
            provider_name="Anthropic",
            provider_id=self.provider_id,
            payload=request_body,
            on_event=on_event,
            transport=self._transport,
        )
        if fallback is not None:
            return fallback

        content: list[Json] = []
        for idx in sorted(blocks_by_index):
            entry = blocks_by_index[idx]
            if entry["type"] == "text":
                parts = entry["parts"]
                content.append(
                    {"type": "text", "text": "".join(parts) if isinstance(parts, list) else ""}
                )
            elif entry["type"] == "tool_use":
                json_parts = entry["json_parts"]
                raw_json = "".join(json_parts) if isinstance(json_parts, list) else ""
                if raw_json:
                    parsed_input: Json = json.loads(raw_json, object_pairs_hook=strict_json_object)
                elif isinstance(entry.get("input"), dict):
                    parsed_input = entry["input"]  # type: ignore[assignment]
                else:
                    parsed_input = {}
                content.append(
                    {
                        "type": "tool_use",
                        "id": str(entry["id"]),
                        "name": str(entry["name"]),
                        "input": parsed_input,
                    }
                )
        assembled: dict[str, Json] = {
            "role": role,
            "stop_reason": stop_reason,
            "content": content,
        }
        if response_id is not None:
            assembled["id"] = response_id
        if response_model is not None:
            assembled["model"] = response_model
        if usage:
            assembled["usage"] = usage
        return assembled
