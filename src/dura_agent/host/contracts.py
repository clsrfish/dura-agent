from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from dura_agent.core.ports.model import ModelProvider
from dura_agent.core.ports.runtime import RuntimeRepository
from dura_agent.core.ports.tools import ToolExecutionStore


@dataclass(frozen=True, slots=True)
class Environment:
    """Environment-provided dependencies; configuration and execution live elsewhere."""

    repository: RuntimeRepository
    tool_executions: ToolExecutionStore
    provider: ModelProvider


type EnvironmentFactory = Callable[[], AbstractAsyncContextManager[Environment]]


class Host(Protocol):
    """Provision scoped environment resources, without driving agent execution."""

    def environment(self) -> AbstractAsyncContextManager[Environment]: ...
