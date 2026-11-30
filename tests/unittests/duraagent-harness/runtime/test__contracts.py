from itertools import product

import pytest

from duraagent.harness.runtime import Await, parse_model_selector
from tests._support.model_catalog import descriptor


@pytest.mark.contract
@pytest.mark.requirement("EXT-008", "DEP-003")
def test_await_requires_at_least_one_derived_request():
    """Given a processing decision, when no work is proposed, then it cannot suspend progress."""
    with pytest.raises(ValueError):
        Await(calls=())


@pytest.mark.contract
@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("ModelDescriptor")
@pytest.mark.diagram("harness/execution/contracts.class:catalog")
def test_model_identity_separates_instance_vendor_and_model_without_separator_collisions():
    """Given ambiguous components, when names are formed, then keep every coordinate distinct."""
    values = ("a", "a/b", "a%2Fb", "a b", "a+b", "\N{GREEK SMALL LETTER ALPHA}")
    models = [
        descriptor(provider_id=provider, vendor=vendor, model_id=model)
        for provider, vendor, model in product(values, repeat=3)
    ]
    assert len({model.name for model in models}) == len(models)
    assert descriptor().name == "work/vendor/model"
    assert (
        descriptor(provider_id="a/b", vendor="a%2Fb", model_id="a b").name == "a%2Fb/a%252Fb/a%20b"
    )
    assert descriptor().name == descriptor(provider_type="another-type").name
    assert descriptor().name != descriptor(provider_id="personal").name
    assert descriptor().name != descriptor(vendor="another-vendor").name
    assert descriptor().name != descriptor(model_id="another-model").name
    for model in models:
        assert parse_model_selector(model.name) == (
            model.provider_id,
            model.vendor,
            model.model_id,
        )


@pytest.mark.contract
@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("ModelDescriptor")
@pytest.mark.parametrize("field", ["provider_id", "provider_type", "vendor", "model_id"])
@pytest.mark.parametrize("value", ["", " ", None, 7])
def test_model_coordinates_require_nonblank_text(field, value):
    """Given malformed model coordinates, when declared, then reject an unusable identity."""
    with pytest.raises(ValueError):
        descriptor(**{field: value})


@pytest.mark.contract
@pytest.mark.requirement("MOD-003")
@pytest.mark.parametrize(
    "selector",
    [
        "default",
        "provider/model",
        "provider/vendor/model/extra",
        "provider//model",
        "provider/vendor/",
        "provider/%20/model",
        "provider/vendor/%ff",
        "provider/vendor/%",
        "provider/vendor/a%2fb",
        "provider/vendor/%6Dodel",
        "provider/vendor/a b",
        "provider/vendor/a+b",
        "provider/vendor/\N{GREEK SMALL LETTER ALPHA}",
    ],
)
def test_noncanonical_model_selectors_are_rejected_without_discovery(selector):
    """Given a malformed or alternate spelling, when decoded, then reject it rather than alias."""
    with pytest.raises(ValueError):
        parse_model_selector(selector)


@pytest.mark.contract
@pytest.mark.requirement("RUN-013", "EXT-008", "EXT-009")
@pytest.mark.mechanism("RetryDecision")
@pytest.mark.diagram("harness/execution/call-execution.activity:retry")
def test_retry_decision_and_continue_validate_override_values():
    """Given RetryDecision or Continue overrides, reject malformed timestamps or payloads."""
    from datetime import UTC, datetime

    from duraagent.harness.domain import ModelSettings
    from duraagent.harness.runtime import Continue, RetryDecision

    aware = datetime(2026, 1, 1, tzinfo=UTC)
    assert RetryDecision(retryable=True, retry_at=aware, reason="HTTP 429").retry_at == aware
    with pytest.raises(ValueError):
        RetryDecision(retryable=False, retry_at=aware)
    with pytest.raises(ValueError):
        RetryDecision(retryable=True, retry_at=aware.replace(tzinfo=None))
    with pytest.raises(ValueError):
        RetryDecision(retryable=True, reason="  ")
    with pytest.raises(ValueError):
        Continue(arguments={"bad": float("nan")})
    override = Continue(model=ModelSettings(name="work/vendor/model"), arguments={"a": 1})
    assert override.model is not None and override.arguments == {"a": 1}
