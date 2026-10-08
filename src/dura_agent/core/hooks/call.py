from __future__ import annotations

from dataclasses import dataclass

from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSession


@dataclass(frozen=True, slots=True)
class CallContext:
    operation: Operation
    session: AgentSession
