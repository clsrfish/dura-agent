import pytest

from duraagent.harness.codec import decode_fact, encode_fact
from duraagent.harness.domain import (
    ContributedFact,
    ModelCallRequest,
    ModelResult,
    ToolProposal,
    ToolReceipt,
    UserInput,
)


@pytest.mark.spec("EVT-001")
def test_event_roundtrip_preserves_owner_identity_and_distinct_causal_roles():
    """Given an owned fact, when serialized alone, then every causal role survives."""
    event = UserInput(
        session_id="s",
        fact_id="message",
        content="work",
        causation_id="cause",
        correlation_id="interaction",
        dependencies=("prerequisite",),
    )
    restored = decode_fact(encode_fact(event))
    assert restored == event
    assert (restored.causation_id, restored.correlation_id, restored.dependencies) == (
        "cause",
        "interaction",
        ("prerequisite",),
    )


@pytest.mark.spec("EVT-001")
@pytest.mark.parametrize("field", ["session_id", "fact_id", "call_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_call_fact_requires_its_business_identity(field, value):
    """Given a result candidate, when an identity is absent, then construction fails."""
    fields = dict(session_id="s", fact_id="fact", call_id="call", content="done")
    fields[field] = value
    with pytest.raises(ValueError):
        ModelResult(**fields)


@pytest.mark.spec("EVT-002")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["proposal", "extension", "receipt"])
def test_nonfinite_json_is_rejected_before_it_can_become_a_fact(number, location):
    """Given nonfinite nested data, when proposed for persistence, then it is rejected."""
    with pytest.raises(ValueError):
        if location == "proposal":
            ToolProposal(proposal_id="tool", name="read", arguments={"nested": [number]})
        elif location == "extension":
            ContributedFact(
                session_id="s",
                call_id="call",
                origin_id="policy",
                origin_version="1",
                hook="model_call",
                phase="before",
                name="observation",
                value={"nested": [number]},
            )
        else:
            ToolReceipt(
                session_id="s",
                call_id="tool",
                assignment_id="assignment",
                outcome="succeeded",
                result=[number],
            )


@pytest.mark.spec("EVT-002")
def test_model_cannot_propose_an_unidentifiable_tool_call():
    """Given model output, when a proposed tool lacks identity, then output is invalid."""
    with pytest.raises(ValueError):
        ToolProposal(proposal_id="", name="read", arguments={})


@pytest.mark.spec("CAL-004")
@pytest.mark.parametrize(
    "fields",
    [
        {"outcome": "succeeded"},
        {"outcome": "succeeded", "content": "done", "error": "failed"},
        {"outcome": "failed"},
        {"outcome": "failed", "error": "failed", "content": "done"},
        {"outcome": "unknown", "content": "maybe"},
    ],
)
def test_model_outcomes_cannot_express_contradictory_facts(fields):
    """Given a model outcome, when success and failure conflict, then it is rejected."""
    with pytest.raises(ValueError):
        ModelResult(session_id="s", call_id="call", **fields)


@pytest.mark.spec("CAL-004")
@pytest.mark.terms("Model Call")
@pytest.mark.diagram("domain:proposal")
def test_successful_model_output_may_request_tools_without_text():
    """Given a tool proposal, when text is empty, then successful output remains valid."""
    request = ModelCallRequest(session_id="s")
    result = ModelResult(
        session_id="s",
        call_id=request.call_id,
        content="",
        tool_calls=(ToolProposal(proposal_id="read", name="read", arguments={}),),
    )
    assert result.outcome == "succeeded"
    assert result.content == ""
    assert result.tool_calls[0].proposal_id == "read"


@pytest.mark.spec("CAL-002", "CAL-004")
@pytest.mark.terms("Tool proposal")
@pytest.mark.diagram("domain:proposal")
def test_one_model_response_cannot_reuse_a_proposal_identity():
    """Given duplicate identities in one response, when proposing a Final result, then reject it."""
    proposals = (
        ToolProposal(proposal_id="same", name="read", arguments={"key": "a"}),
        ToolProposal(proposal_id="same", name="read", arguments={"key": "b"}),
    )
    with pytest.raises(ValueError):
        ModelResult(session_id="session", call_id="model", content="", tool_calls=proposals)
