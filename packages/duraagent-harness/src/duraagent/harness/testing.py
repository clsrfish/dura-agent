from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace

from duraagent.harness.domain import ModelSettings
from duraagent.harness.extensions.api import BoundProvider, Extension
from duraagent.harness.runtime._contracts import ModelDescriptor, ModelResponse
from duraagent.harness.runtime._model_context import ModelContext

MOCK_MODEL = ModelSettings(name="mock/vendor/model")


class MockModelProvider:
    def __init__(
        self,
        responses: Iterable[ModelResponse | Exception],
        *,
        models: Iterable[ModelDescriptor] = (),
        provider_id: str = "mock",
        provider_type: str = "mock",
    ):
        self._responses = deque(responses)
        self._models = tuple(models)
        self.provider_id = provider_id
        self.provider_type = provider_type
        self.requests: list[ModelContext] = []

    def extension(self) -> Extension:
        return Extension(
            id=f"provider:{self.provider_id}",
            version="1",
            providers=(
                BoundProvider(
                    provider_id=self.provider_id, provider_type=self.provider_type, provider=self
                ),
            ),
        )

    async def models(self) -> tuple[ModelDescriptor, ...]:
        return deepcopy(self._models)

    async def complete(
        self, model_context: ModelContext, *, session_id: str, call_id: str
    ) -> ModelResponse:
        self.requests.append(deepcopy(model_context))
        if not self._responses:
            raise AssertionError("Scripted model responses exhausted")
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        return replace(response, session_id=session_id, call_id=call_id)
