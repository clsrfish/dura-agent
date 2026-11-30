"""OpenAI and OpenAI-compatible Chat Completions provider adapters."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field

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

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

_OPENAI_STREAM_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "insufficient_quota": 429,
    "overloaded_error": 503,
    "overloaded": 503,
    "server_error": 500,
}


def _raise_stream_error(
    error: object,
    *,
    provider_name: str,
    provider_id: str,
    body: str,
) -> None:
    if isinstance(error, dict):
        raw_type = error.get("type")
        raw_code = error.get("code")
        err_type = (
            raw_type.strip()
            if isinstance(raw_type, str) and raw_type.strip()
            else str(raw_code).strip()
            if isinstance(raw_code, str) and raw_code.strip()
            else "stream_error"
        )
        raw_message = error.get("message")
        err_message = (
            raw_message.strip()
            if isinstance(raw_message, str) and raw_message.strip()
            else json.dumps(error, ensure_ascii=False)
        )
        if type(raw_code) is int and 400 <= raw_code <= 599:
            status_code = raw_code
        else:
            status_code = _OPENAI_STREAM_ERROR_STATUS.get(err_type, 500)
    else:
        err_type = "stream_error"
        err_message = str(error)
        status_code = 500
    raise ProviderHTTPError(
        status_code=status_code,
        message=f"{provider_name} stream error ({err_type}): {err_message}",
        body=body,
        provider_id=provider_id,
    )


@dataclass(frozen=True, kw_only=True)
class OpenAIConfig:
    provider_id: str = "openai"
    vendor: str = "openai"
    base_url: str = DEFAULT_OPENAI_BASE_URL
    api_key: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    organization: str | None = None
    models: list[str] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 60.0

    def __post_init__(self) -> None:
        nonblank(self.provider_id, "provider_id")
        nonblank(self.vendor, "vendor")
        base_url = validate_base_url(self.base_url, field_name="base_url")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string or None")
        if self.api_key_env is not None:
            nonblank(self.api_key_env, "api_key_env")
        if self.organization is not None:
            nonblank(self.organization, "organization")
        models = validate_models_catalog(self.models, provider_name="OpenAI")
        headers = validate_headers(self.headers)
        timeout = validate_timeout(self.timeout, provider_name="OpenAI")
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
            "organization": self.organization,
            "models": list(self.models) if self.models is not None else None,
            "timeout": self.timeout,
        }
        return config


@dataclass(frozen=True, kw_only=True)
class OpenAICompatibleConfig:
    provider_id: str
    base_url: str
    vendor: str = "openai-compatible"
    api_key: str | None = None
    api_key_env: str | None = None
    models: list[str] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 60.0

    def __post_init__(self) -> None:
        nonblank(self.provider_id, "provider_id")
        nonblank(self.vendor, "vendor")
        base_url = validate_base_url(self.base_url, field_name="base_url")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string or None")
        if self.api_key_env is not None:
            nonblank(self.api_key_env, "api_key_env")
        models = validate_models_catalog(self.models, provider_name="OpenAI-compatible")
        headers = validate_headers(self.headers)
        timeout = validate_timeout(self.timeout, provider_name="OpenAI-compatible")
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
            "models": list(self.models) if self.models is not None else None,
            "timeout": self.timeout,
        }
        return config


def _build_messages(value: ModelInput, *, provider_name: str) -> list[Json]:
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
                    "content": canonical_json(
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
                else canonical_json({"outcome": event.outcome, "error": event.error}),
            }
            if event.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": wire_id(event.call_id, tool.tool_call_id),
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "arguments": canonical_json(tool.arguments),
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
                    "tool_call_id": wire_id(origin.call_id, origin.key),
                    "content": canonical_json({"outcome": event.outcome, "result": event.result}),
                }
            )
            pending_tools.discard((origin.call_id, origin.key))
            if not pending_tools and deferred:
                messages.extend(deferred)
                deferred.clear()
    if deferred:
        messages.extend(deferred)
    if not any(message["role"] == "user" for message in messages):
        raise ValueError(f"{provider_name} input requires a user message or explicit child prompt")
    return list(messages)


def _parse_metadata(raw: dict[str, Json], *, provider_name: str) -> ModelResponseMetadata:
    usage = raw.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError(f"{provider_name} usage must be a JSON object")
    usage_map = {} if usage is None else usage
    response_id = raw.get("id")
    model = raw.get("model")
    if response_id is not None and (not isinstance(response_id, str) or not response_id.strip()):
        raise ValueError(f"{provider_name} response id must be nonblank text")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError(f"{provider_name} response model must be nonblank text")
    input_tokens = usage_map.get("prompt_tokens")
    output_tokens = usage_map.get("completion_tokens")
    if input_tokens is not None and (type(input_tokens) is not int or input_tokens < 0):
        raise ValueError(f"{provider_name} prompt_tokens must be a nonnegative integer")
    if output_tokens is not None and (type(output_tokens) is not int or output_tokens < 0):
        raise ValueError(f"{provider_name} completion_tokens must be a nonnegative integer")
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
    provider_name: str,
) -> ModelResponse:
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError(f"{provider_name} must return exactly one response choice")
    choice = choices[0]
    reason = choice.get("finish_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"{provider_name} response is missing its finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError(f"{provider_name} returned an unsupported message shape")
    if message.get("function_call") is not None:
        raise ValueError(f"{provider_name} returned deprecated function_call instead of tool_calls")
    metadata = _parse_metadata(raw, provider_name=provider_name)
    refusal = message.get("refusal")
    if refusal is not None:
        if not isinstance(refusal, str) or not refusal.strip():
            raise ValueError(f"{provider_name} returned an invalid refusal")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            outcome="failed",
            error=refusal,
            stop_reason=reason,
            metadata=metadata,
        )
    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
        raise ValueError(f"{provider_name} tool_calls must be a list")
    tools = {tool.name: tool for tool in value.tools}
    tool_calls: list[ModelToolCall] = []
    for item in raw_tool_calls or ():
        if not isinstance(item, dict) or item.get("type") != "function":
            raise ValueError(f"{provider_name} returned an unsupported tool call entry")
        tc_id = item.get("id")
        function = item.get("function")
        if not isinstance(tc_id, str) or not tc_id.strip() or not isinstance(function, dict):
            raise ValueError(f"{provider_name} tool call entry is missing id or function")
        name = function.get("name")
        if not isinstance(name, str) or name not in tools:
            raise ValueError(f"{provider_name} proposed an unavailable tool")
        raw_args = function.get("arguments")
        if not isinstance(raw_args, str):
            raise ValueError(f"{provider_name} tool arguments must be JSON text")
        arguments: Json = json.loads(raw_args, object_pairs_hook=strict_json_object)
        if not isinstance(arguments, dict):
            raise ValueError(f"{provider_name} tool arguments must be a JSON object")
        finite_json(arguments)
        matches_schema(arguments, tools[name].input_schema)
        tool_calls.append(ModelToolCall(tool_call_id=tc_id, name=name, arguments=arguments))
    if (reason == "tool_calls" and not tool_calls) or (
        reason in {"stop", "end_turn"} and tool_calls
    ):
        raise ValueError(f"{provider_name} finish_reason disagrees with its tool calls")
    content = message.get("content")
    if content is None and (tool_calls or reason not in {"stop", "end_turn"}):
        content = ""
    if not isinstance(content, str):
        raise ValueError(f"{provider_name} response lacks text or tool calls")
    return ModelResponse(
        session_id=session_id,
        call_id=call_id,
        content=content,
        tool_calls=tuple(tool_calls),
        stop_reason=reason,
        metadata=metadata,
    )


class OpenAIProvider:
    """OpenAI / OpenAI-compatible Chat Completions provider adapter."""

    def __init__(
        self,
        config: OpenAIConfig | OpenAICompatibleConfig,
        *,
        provider_type: str = "openai",
        require_api_key: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self.provider_id = config.provider_id
        self.provider_type = provider_type
        self.vendor = config.vendor
        self._require_api_key = require_api_key
        self._provider_name = "OpenAI" if provider_type == "openai" else "OpenAI-compatible"
        self._transport = transport

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        api_key = resolve_api_key(
            self._config.api_key,
            self._config.api_key_env,
            required=self._require_api_key,
            provider_name=self._provider_name,
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        organization = getattr(self._config, "organization", None)
        if organization:
            headers["OpenAI-Organization"] = organization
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
        payload = await send_json_request(
            method="GET",
            url=f"{self._config.base_url}/models",
            headers=self._headers(),
            timeout=self._config.timeout,
            provider_name=self._provider_name,
            provider_id=self.provider_id,
            transport=self._transport,
        )
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError(f"{self._provider_name} model discovery requires a data array")
        descriptors: list[ModelDescriptor] = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(f"{self._provider_name} model entry must be an object")
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError(f"{self._provider_name} model id must be nonblank text")
            descriptors.append(
                ModelDescriptor(
                    provider_id=self.provider_id,
                    provider_type=self.provider_type,
                    vendor=self.vendor,
                    model_id=model_id,
                )
            )
        if len({descriptor.name for descriptor in descriptors}) != len(descriptors):
            raise ValueError(f"{self._provider_name} returned duplicate model identities")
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
            provider_name=self._provider_name,
        )
        available = await self.models()
        if not any(descriptor.name == value.model.name for descriptor in available):
            raise ValueError(
                f"Model {value.model.name!r} is not available from {self._provider_name} "
                f"instance {self.provider_id!r}"
            )
        tools: list[Json] = []
        for tool in value.tools:
            validate_tool_name(tool.name, provider_name=self._provider_name)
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
        messages = _build_messages(value, provider_name=self._provider_name)
        streaming = has_ephemeral_subscribers(session_id)
        request_body: dict[str, Json] = {
            "model": model_id,
            "messages": messages,
            "n": 1,
            "stream": streaming,
        }
        if streaming:
            request_body["stream_options"] = {"include_usage": True}
        if tools:
            request_body["tools"] = tools
        if value.model.reasoning_effort is not None:
            request_body["reasoning_effort"] = value.model.reasoning_effort
        url = f"{self._config.base_url}/chat/completions"
        headers = self._headers(idempotency_key=wire_id(session_id, call_id))
        if not streaming:
            raw = await send_json_request(
                method="POST",
                url=url,
                headers=headers,
                timeout=self._config.timeout,
                provider_name=self._provider_name,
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
            provider_name=self._provider_name,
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
        usage: dict[str, Json] | None = None
        finish_reason: str | None = None
        content_parts: list[str] = []
        refusal_parts: list[str] = []
        tool_calls_by_index: dict[int, dict[str, object]] = {}

        def on_event(_event_name: str | None, data: str) -> None:
            nonlocal response_id, response_model, usage, finish_reason
            stripped = data.strip()
            if not stripped or stripped == "[DONE]":
                return
            chunk = json.loads(stripped, object_pairs_hook=strict_json_object)
            if not isinstance(chunk, dict):
                raise ValueError(f"{self._provider_name} stream chunk must be a JSON object")
            if chunk.get("error") is not None:
                _raise_stream_error(
                    chunk["error"],
                    provider_name=self._provider_name,
                    provider_id=self.provider_id,
                    body=stripped,
                )
            if isinstance(chunk.get("id"), str) and chunk["id"].strip():
                response_id = chunk["id"]
            if isinstance(chunk.get("model"), str) and chunk["model"].strip():
                response_model = chunk["model"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                return
            choice = choices[0]
            if not isinstance(choice, dict):
                return
            if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"].strip():
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                return
            delta_content = delta.get("content")
            if isinstance(delta_content, str) and delta_content:
                content_parts.append(delta_content)
                emit_ephemeral(
                    EphemeralUpdate(
                        session_id=session_id,
                        call_id=call_id,
                        kind="model_delta",
                        text=delta_content,
                    )
                )
            delta_refusal = delta.get("refusal")
            if isinstance(delta_refusal, str) and delta_refusal:
                refusal_parts.append(delta_refusal)
            delta_tool_calls = delta.get("tool_calls")
            if isinstance(delta_tool_calls, list):
                for item in delta_tool_calls:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index", 0)
                    if type(idx) is not int or idx < 0:
                        continue
                    entry = tool_calls_by_index.setdefault(
                        idx,
                        {"id": "", "type": "function", "name": "", "arguments": []},
                    )
                    if isinstance(item.get("id"), str) and item["id"]:
                        entry["id"] = item["id"]
                    if isinstance(item.get("type"), str) and item["type"]:
                        entry["type"] = item["type"]
                    fn = item.get("function")
                    if isinstance(fn, dict):
                        if isinstance(fn.get("name"), str) and fn["name"]:
                            entry["name"] = str(entry["name"]) + fn["name"]
                        if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                            args_list = entry["arguments"]
                            if isinstance(args_list, list):
                                args_list.append(fn["arguments"])

        fallback = await send_sse_or_json_request(
            url=url,
            headers=headers,
            timeout=self._config.timeout,
            provider_name=self._provider_name,
            provider_id=self.provider_id,
            payload=request_body,
            on_event=on_event,
            transport=self._transport,
        )
        if fallback is not None:
            return fallback

        message: dict[str, Json] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if refusal_parts:
            message["refusal"] = "".join(refusal_parts)
        if tool_calls_by_index:
            assembled_calls: list[Json] = []
            for idx in sorted(tool_calls_by_index):
                entry = tool_calls_by_index[idx]
                args_parts = entry["arguments"]
                assembled_calls.append(
                    {
                        "id": str(entry["id"]),
                        "type": str(entry["type"]),
                        "function": {
                            "name": str(entry["name"]),
                            "arguments": "".join(args_parts)
                            if isinstance(args_parts, list)
                            else "",
                        },
                    }
                )
            message["tool_calls"] = assembled_calls
        assembled: dict[str, Json] = {
            "choices": [{"finish_reason": finish_reason, "message": message}],
        }
        if response_id is not None:
            assembled["id"] = response_id
        if response_model is not None:
            assembled["model"] = response_model
        if usage is not None:
            assembled["usage"] = usage
        return assembled
