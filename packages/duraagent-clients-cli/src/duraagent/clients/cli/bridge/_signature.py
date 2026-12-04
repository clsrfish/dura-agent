"""HMAC-SHA256 signing/verification and Telegram secret-token checks for channel bridges."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping

DEFAULT_SIGNATURE_HEADER = "X-DuraAgent-Signature"
DEFAULT_TIMESTAMP_HEADER = "X-DuraAgent-Timestamp"
DEFAULT_DELIVERY_ID_HEADER = "X-DuraAgent-Delivery-Id"
DEFAULT_TELEGRAM_SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"


def lookup_header(headers: Mapping[str, str], name: str) -> str | None:
    """Perform a case-insensitive header lookup."""
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def compute_hmac_signature(secret: str, payload: bytes) -> str:
    """Compute a ``sha256=<hex>`` HMAC-SHA256 signature for a raw payload."""
    if not isinstance(secret, str) or not secret:
        raise ValueError("Signing secret must be a non-empty string")
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_hmac_signature(
    *,
    secret: str,
    payload: bytes,
    headers: Mapping[str, str],
    signature_header: str = DEFAULT_SIGNATURE_HEADER,
) -> bool:
    """Verify an inbound HMAC-SHA256 signature using constant-time comparison.

    Accepts ``sha256=<hex>`` or bare ``<hex>`` values from ``signature_header``.
    """
    if not secret:
        return False
    supplied = lookup_header(headers, signature_header)
    if not supplied or not supplied.strip():
        return False
    candidate = supplied.strip().lower()
    expected_prefixed = compute_hmac_signature(secret, payload)
    expected_hex = expected_prefixed.removeprefix("sha256=")
    if candidate.startswith("sha256="):
        return hmac.compare_digest(candidate, expected_prefixed)
    return hmac.compare_digest(candidate, expected_hex)


def verify_telegram_secret_token(
    *,
    secret: str,
    headers: Mapping[str, str],
    header_name: str = DEFAULT_TELEGRAM_SECRET_HEADER,
) -> bool:
    """Verify Telegram's ``X-Telegram-Bot-Api-Secret-Token`` header in constant time."""
    if not secret:
        return False
    supplied = lookup_header(headers, header_name)
    if not supplied:
        return False
    return hmac.compare_digest(supplied.encode("utf-8"), secret.encode("utf-8"))


def verify_timestamp_window(
    timestamp_value: str | None,
    *,
    now: float,
    max_skew_seconds: float | None,
) -> bool:
    """Check whether an optional Unix-epoch timestamp header falls within the allowed skew."""
    if max_skew_seconds is None or timestamp_value is None:
        return True
    try:
        parsed = float(timestamp_value.strip())
    except ValueError:
        return False
    return abs(now - parsed) <= max_skew_seconds
