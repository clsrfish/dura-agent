"""Structured HTTP errors for LLM provider extensions."""

from __future__ import annotations

import json

import httpx


class ProviderHTTPError(RuntimeError):
    """Structured HTTP error returned by an upstream LLM provider."""

    def __init__(
        self,
        *,
        status_code: int,
        message: str,
        retry_after: str | None = None,
        body: str | None = None,
        provider_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.body = body
        self.provider_id = provider_id


def _extract_error_detail(response: httpx.Response) -> str:
    text = response.text.strip()
    if not text:
        return response.reason_phrase or f"HTTP {response.status_code}"
    try:
        payload = json.loads(text)
    except ValueError:
        return text[:300]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
            return error["message"]
        if isinstance(error, str) and error.strip():
            return error.strip()
        if isinstance(payload.get("message"), str) and payload["message"].strip():
            return payload["message"].strip()
    return text[:300]


def raise_for_http_status(
    response: httpx.Response, *, provider_name: str, provider_id: str | None = None
) -> None:
    """Raise ProviderHTTPError when the upstream provider returns an HTTP error status."""
    if response.status_code < 400:
        return
    detail = _extract_error_detail(response)
    retry_after = response.headers.get("retry-after")
    raise ProviderHTTPError(
        status_code=response.status_code,
        message=f"{provider_name} request failed with HTTP {response.status_code}: {detail}",
        retry_after=retry_after,
        body=response.text,
        provider_id=provider_id,
    )
