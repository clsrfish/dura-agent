"""Shared validation, serialization, and HTTP utilities for LLM providers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from urllib.parse import urlsplit

import httpx

from duraagent.harness.domain._validation import Json, finite_json, nonblank, revalidated
from duraagent.harness.runtime import ModelInput, parse_model_selector

from ._errors import raise_for_http_status

TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def wire_id(scope_id: str, call_id: str, *, prefix: str = "call_") -> str:
    origin = json.dumps([scope_id, call_id]).encode()
    return prefix + hashlib.sha256(origin).hexdigest()[:32]


def canonical_json(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def strict_json_object(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json_response(response: httpx.Response, *, provider_name: str) -> dict[str, Json]:
    try:
        payload = json.loads(response.text, object_pairs_hook=strict_json_object)
    except ValueError as error:
        raise ValueError(f"{provider_name} returned invalid JSON") from error
    finite_json(payload)
    if not isinstance(payload, dict):
        raise ValueError(f"{provider_name} response must be a JSON object")
    return payload


def validate_base_url(url: str, *, field_name: str) -> str:
    nonblank(url, field_name)
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{field_name} must be an http or https URL with a hostname")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{field_name} must not contain query parameters or fragments")
    return url.strip().rstrip("/")


def validate_timeout(timeout: float | int, *, provider_name: str) -> float:
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{provider_name} timeout must be a positive finite number")
    return float(timeout)


def validate_headers(headers: dict[str, str]) -> dict[str, str]:
    if not isinstance(headers, dict):
        raise ValueError("headers must be a mapping of header names to string values")
    validated: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Header names must be nonblank strings")
        if not isinstance(value, str):
            raise ValueError("Header values must be strings")
        validated[key] = value
    return validated


def validate_models_catalog(models: list[str] | None, *, provider_name: str) -> list[str] | None:
    if models is None:
        return None
    if not isinstance(models, list) or not models:
        raise ValueError(f"{provider_name} models must be None or a nonempty list of model IDs")
    for model_id in models:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"{provider_name} model IDs must be nonblank strings")
    if len(set(models)) != len(models):
        raise ValueError(f"{provider_name} models must not contain duplicates")
    return list(models)


def resolve_api_key(
    api_key: str | None,
    api_key_env: str | None,
    *,
    required: bool,
    provider_name: str,
) -> str | None:
    if api_key is not None and api_key.strip():
        return api_key.strip()
    if api_key_env is not None and api_key_env.strip():
        value = os.environ.get(api_key_env.strip())
        if value is not None and value.strip():
            return value.strip()
    if required:
        env_hint = f" or set {api_key_env}" if api_key_env else ""
        raise PermissionError(f"{provider_name} requires an API key (configure api_key{env_hint})")
    return None


def validate_tool_name(name: str, *, provider_name: str) -> None:
    if TOOL_NAME_PATTERN.fullmatch(name) is None:
        raise ValueError(f"{provider_name} tool names must use 1-64 letters, digits, '_' or '-'")


def validate_model_input(
    model_input: ModelInput,
    *,
    session_id: str,
    call_id: str,
    provider_id: str,
    vendor: str,
    provider_name: str,
) -> tuple[ModelInput, str]:
    nonblank(session_id, "Session identity")
    nonblank(call_id, "Call identity")
    if not isinstance(model_input, ModelInput):
        raise ValueError(f"{provider_name} requires prepared ModelInput")
    value = revalidated(model_input)
    if any(event.session_id != session_id for event in value.events):
        raise ValueError(f"{provider_name} input belongs to another Session")
    selected_provider_id, selected_vendor, selected_model_id = parse_model_selector(
        value.model.name
    )
    if selected_provider_id != provider_id:
        raise ValueError(f"Select a model from {provider_name} provider instance {provider_id}")
    if selected_vendor != vendor:
        raise ValueError(f"Model vendor {selected_vendor!r} does not match {vendor!r}")
    return value, selected_model_id


async def send_json_request(
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    timeout: float,
    provider_name: str,
    provider_id: str,
    payload: dict[str, Json] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Json]:
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        ) as client:
            if method == "GET":
                response = await client.get(url, headers=headers)
            else:
                response = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as error:
        raise TimeoutError(f"{provider_name} request timed out") from error
    except httpx.TransportError as error:
        raise ConnectionError(f"{provider_name} service is unreachable: {error}") from error
    raise_for_http_status(response, provider_name=provider_name, provider_id=provider_id)
    return parse_json_response(response, provider_name=provider_name)
