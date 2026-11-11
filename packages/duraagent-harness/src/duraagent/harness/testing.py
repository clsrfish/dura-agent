from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace

from duraagent.harness.runtime._contracts import ModelDescriptor, ModelResponse
from duraagent.harness.runtime._model_input import ModelInput


class MockModelProvider:
    def __init__(
        self,
        responses: Iterable[ModelResponse | Exception],
        *,
        models: Iterable[ModelDescriptor] = (),
    ):
        self._responses = deque(responses)
        self._models = tuple(models)
        self.requests: list[ModelInput] = []

    async def models(self) -> tuple[ModelDescriptor, ...]:
        return deepcopy(self._models)

    async def complete(
        self, model_input: ModelInput, *, session_id: str, call_id: str
    ) -> ModelResponse:
        self.requests.append(deepcopy(model_input))
        if not self._responses:
            raise AssertionError("Scripted model responses exhausted")
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        return replace(response, session_id=session_id, call_id=call_id)
