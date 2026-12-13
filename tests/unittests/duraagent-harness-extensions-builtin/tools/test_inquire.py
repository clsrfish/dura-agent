"""Focused tests for the independently packaged builtin extension."""

from duraagent.harness.extensions.builtin import builtin
from tests._support.spec import spec


@spec(
    given="the inquire tool",
    when="prepared",
    then="set no expiry and require only answer",
)
async def test_inquiry_prepares_only_its_answer_constraints():
    (inquiry,) = builtin().tools
    result_spec = await inquiry.prepare(inquiry.arguments_type(prompt="Which file?"))
    assert result_spec.expires_at is None
    assert result_spec.result_schema == {
        "type": "object",
        "properties": {"answer": {}},
        "required": ["answer"],
        "additionalProperties": False,
    }
