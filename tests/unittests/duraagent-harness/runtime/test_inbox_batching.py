"""InboxBatchPolicy validation and default wake classification contracts."""

from __future__ import annotations

import math

import pytest

from duraagent.harness.runtime import InboxBatchPolicy
from tests._support.spec import spec

pytestmark = pytest.mark.contract


@spec(
    given="default InboxBatchPolicy construction",
    when="instantiated with no arguments",
    then="disable debounce with zero delay, no max_wait cap, and no custom classifier",
)
def test_default_inbox_batch_policy_disables_debouncing():
    policy = InboxBatchPolicy()
    assert policy.debounce_seconds == 0.0
    assert policy.max_wait_seconds is None
    assert policy.wake_classifier is None


@spec(
    given="an invalid debounce_seconds value <value>",
    when="constructing InboxBatchPolicy",
    then="raise ValueError",
)
@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, -math.inf])
def test_rejects_invalid_debounce_seconds(value):
    with pytest.raises(ValueError):
        InboxBatchPolicy(debounce_seconds=value)


@spec(
    given="an invalid max_wait_seconds value <value>",
    when="constructing InboxBatchPolicy",
    then="raise ValueError",
)
@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, -math.inf])
def test_rejects_invalid_max_wait_seconds(value):
    with pytest.raises(ValueError):
        InboxBatchPolicy(debounce_seconds=0.0, max_wait_seconds=value)


@spec(
    given="max_wait_seconds smaller than debounce_seconds",
    when="constructing InboxBatchPolicy",
    then="raise ValueError",
)
def test_rejects_max_wait_smaller_than_debounce():
    with pytest.raises(ValueError):
        InboxBatchPolicy(debounce_seconds=0.5, max_wait_seconds=0.2)


@spec(
    given="a non-callable wake_classifier",
    when="constructing InboxBatchPolicy",
    then="raise TypeError",
)
def test_rejects_non_callable_wake_classifier():
    with pytest.raises(TypeError):
        InboxBatchPolicy(wake_classifier="immediate")  # type: ignore[arg-type]
