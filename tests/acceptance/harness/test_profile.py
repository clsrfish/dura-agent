import pytest

from duraagent.harness.domain import ModelSettings, Profile, SessionChoices
from duraagent.harness.extensions.api import SessionBinding, ToolDefinition

pytestmark = pytest.mark.acceptance


@pytest.mark.requirement("PRO-001")
@pytest.mark.terms("Profile")
@pytest.mark.diagram("harness/domain/model.class:profile")
def test_profile_is_a_standalone_configuration_template():
    """Given instructions and choices, when defining a Profile, then no Runtime is needed."""
    profile = Profile(
        name="reviewer",
        system_prompt="Read before changing",
        model=ModelSettings(name="review-model"),
        tools=("read", "search"),
    )
    assert profile.system_prompt == "Read before changing"
    assert profile.model.name == "review-model"
    assert profile.tools == ("read", "search")


@pytest.mark.requirement("PRO-001")
def test_profile_rejects_duplicate_tool_choices():
    """Given repeated tool choices, when defining a Profile, then the choice is rejected."""
    with pytest.raises(ValueError):
        Profile(name="reviewer", system_prompt="Review", tools=("read", "read"))


@pytest.mark.requirement("PRO-002")
@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_execution_binding_preserves_json_type_distinctions(value):
    """Given an execution setting, when its JSON type changes, then bindings are incompatible."""

    def binding(setting):
        return SessionBinding(
            tools=(
                ToolDefinition(
                    name="read", description="Read", input_schema={}, binding={"setting": setting}
                ),
            )
        )

    assert binding(1).matches(binding(1))
    assert not binding(1).matches(binding(value))


@pytest.mark.requirement("PRO-002")
def test_metadata_is_not_execution_configuration(make_session):
    """Given equal execution choices, when annotation changes, then bindings still match."""
    binding = SessionBinding()
    config = SessionChoices(max_operations_per_run=4)
    first = make_session(binding=binding, config=config, metadata={"title": "first"})
    second = make_session(
        session_id="other", binding=binding, config=config, metadata={"title": "second"}
    )
    assert first.metadata != second.metadata
    assert first.binding.matches(second.binding)
