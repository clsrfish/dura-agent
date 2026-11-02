from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from dura_agent.runtime.contracts import ModelProvider
from dura_agent.runtime.storage import RuntimeStore, ToolExecutionStore


@dataclass(frozen=True, slots=True)
class Environment:
    """Environment-provided dependencies; configuration and execution live elsewhere."""

    store: RuntimeStore
    tool_executions: ToolExecutionStore
    provider: ModelProvider


type EnvironmentFactory = Callable[[], AbstractAsyncContextManager[Environment]]


class Host(Protocol):
    """Provision scoped environment resources, without driving agent execution."""

    def environment(self) -> AbstractAsyncContextManager[Environment]: ...
