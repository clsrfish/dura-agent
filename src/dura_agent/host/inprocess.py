from contextlib import AbstractAsyncContextManager

from dura_agent.host.contracts import Environment, EnvironmentFactory


class InProcessHost:
    """Assemble local environment resources using an application-owned factory."""

    def __init__(self, factory: EnvironmentFactory) -> None:
        self._factory = factory

    def environment(self) -> AbstractAsyncContextManager[Environment]:
        return self._factory()
