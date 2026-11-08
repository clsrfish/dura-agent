from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace

from duraagent.harness.application._contracts import CallContext, ModelResponse
from duraagent.harness.domain._model_input import ModelInput


class MockModelProvider:
    def __init__(self, responses: Iterable[ModelResponse | Exception]):
        self._responses = deque(responses)
        self.requests: list[ModelInput] = []

    async def complete(self, context: CallContext) -> ModelResponse:
        if context.model_input is None:
            raise ValueError("A model invocation requires prepared input")
        self.requests.append(deepcopy(context.model_input))
        if not self._responses:
            raise AssertionError("Scripted model responses exhausted")
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        return replace(response, session_id=context.session_id, call_id=context.request.call_id)
