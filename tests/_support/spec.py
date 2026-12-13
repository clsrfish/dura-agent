"""Typed behavioral specification decorator built on pytest marks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import pytest

F = TypeVar("F", bound=Callable[..., object])

SPEC_MARK_NAME = "spec"


@dataclass(frozen=True)
class Spec:
    """Structured Given-When-Then specification attached to a test function."""

    given: tuple[str, ...]
    when: tuple[str, ...]
    then: tuple[str, ...]
    notes: str = ""


def _normalize_clauses(value: str | Sequence[str], *, field: str) -> tuple[str, ...]:
    items = (value,) if isinstance(value, str) else tuple(value)
    if not items:
        raise ValueError(f"@spec({field}=...) requires at least one non-empty clause")
    cleaned: list[str] = []
    for item in items:
        if not item.strip():
            raise ValueError(f"@spec({field}=...) clauses must be non-empty strings")
        cleaned.append(" ".join(item.split()))
    return tuple(cleaned)


def spec(
    *,
    given: str | Sequence[str],
    when: str | Sequence[str],
    then: str | Sequence[str],
    notes: str = "",
) -> Callable[[F], F]:
    """Attach a typed Given-When-Then specification to a pytest test via pytest.mark.spec."""
    normalized = Spec(
        given=_normalize_clauses(given, field="given"),
        when=_normalize_clauses(when, field="when"),
        then=_normalize_clauses(then, field="then"),
        notes=notes.strip(),
    )
    mark = pytest.mark.spec(normalized)

    def _decorator(func: F) -> F:
        return mark(func)

    return _decorator
