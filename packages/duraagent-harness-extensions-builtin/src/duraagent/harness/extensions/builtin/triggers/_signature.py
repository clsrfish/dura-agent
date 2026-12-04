"""Webhook HMAC-SHA256 signature signing and constant-time verification."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping


def compute_webhook_signature(secret: str, payload: bytes) -> str:
    """Compute a ``sha256=<hex>`` HMAC-SHA256 signature for a raw webhook payload."""
    if not isinstance(secret, str) or not secret:
        raise ValueError("Webhook secret must be a non-empty string")
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _lookup_header(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def verify_webhook_signature(
    *,
    secret: str,
    payload: bytes,
    headers: Mapping[str, str],
    signature_header: str = "X-DuraAgent-Signature",
) -> bool:
    """Verify an inbound webhook HMAC-SHA256 signature using constant-time comparison.

    Accepts ``sha256=<hex>`` or bare ``<hex>`` values from ``signature_header``
    (case-insensitive header lookup).
    """
    if not secret:
        return False
    supplied = _lookup_header(headers, signature_header)
    if not supplied or not supplied.strip():
        return False
    candidate = supplied.strip()
    expected_prefixed = compute_webhook_signature(secret, payload)
    expected_hex = expected_prefixed.removeprefix("sha256=")
    if candidate.startswith("sha256="):
        return hmac.compare_digest(candidate.lower(), expected_prefixed)
    return hmac.compare_digest(candidate.lower(), expected_hex)
