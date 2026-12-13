"""Domain value and payload validation rules."""

from dataclasses import replace
from urllib import request as urllib_request

import pytest

from duraagent.harness.domain import (
    Session,
    ToolResponse,
)
from tests._support.spec import spec


@spec(
    given="schema references",
    when="validating receipts",
    then="use only local resources",
)
@pytest.mark.contract
@pytest.mark.parametrize("external", [False, True])
def test_receipt_schema_validation_uses_only_local_resources(
    tool_session, receipt_time, monkeypatch, external
):

    def network_forbidden(*args, **kwargs):
        raise AssertionError("Domain validation must not retrieve remote resources")

    monkeypatch.setattr(urllib_request, "urlopen", network_forbidden)
    session, request, start = tool_session
    schema = (
        {"$ref": "https://example.invalid/schema"}
        if external
        else {"$defs": {"value": {"type": "integer"}}, "$ref": "#/$defs/value"}
    )
    start = replace(start, result_spec=replace(start.result_spec, result_schema=schema))
    session = session.accept(start)
    receipt = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time,
        result=7,
    )
    if external:
        with pytest.raises(ValueError):
            session.accept(receipt.final_result())
        assert not session.calls[request.call_id].finished
    else:
        finished = session.accept(receipt.final_result())
        assert finished.calls[request.call_id].result.result == 7
        assert Session.replay(finished.history).calls == finished.calls
