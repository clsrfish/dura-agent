"""Before interceptor deriving an inquiry for configured tool approvals."""

import json

from duraagent.harness.domain import ToolCallRequestEvent, ToolResultEvent
from duraagent.harness.extensions.api import Json
from duraagent.harness.runtime import Await, CallContext, Continue, Reject


class ToolApproval:
    id = "tool-approval"
    version = "1"
    phases: tuple[str, ...] = ("before",)

    def __init__(self, require_approval: tuple[str, ...]) -> None:
        self._require_approval = require_approval
        self.binding: dict[str, Json] = {"require_approval": list(require_approval)}

    async def intercept(self, context: CallContext) -> Continue | Reject | Await:
        request = context.request
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Tool approval requires a Tool Call")
        if request.name not in self._require_approval:
            return Continue()

        inquiry_request = context.derive(
            ToolCallRequestEvent(
                session_id=context.session_id,
                name="inquire",
                arguments={
                    "prompt": (
                        f"Allow tool {request.name!r} with arguments "
                        f"{json.dumps(request.arguments, sort_keys=True)}? "
                        "Answer with a JSON boolean: true or false."
                    )
                },
            ),
            key="approval",
        )
        inquiry = next(
            (call for call in context.derived if call.request.call_id == inquiry_request.call_id),
            None,
        )
        if inquiry is None or inquiry.result is None:
            return Await(calls=(inquiry_request,))

        result = inquiry.result
        if not isinstance(result, ToolResultEvent) or result.outcome != "succeeded":
            return Reject(reason="Approval inquiry failed")
        if not isinstance(result.result, dict) or not isinstance(result.result.get("answer"), bool):
            return Reject(reason="Approval requires a JSON boolean: true or false")
        if result.result["answer"]:
            return Continue()
        return Reject(reason="Tool execution was not approved")
