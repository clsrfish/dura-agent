from __future__ import annotations

from dataclasses import dataclass

from dura_agent.core.events import AgentId, SessionId
from dura_agent.core.pipeline import LifecycleObserver
from dura_agent.core.runs import RunOutcome


@dataclass(frozen=True, slots=True)
class RunContext:
    run_id: str
    session_id: SessionId
    agent_id: AgentId
    agent_name: str | None = None


type RunObserver = LifecycleObserver[RunContext, RunOutcome]


@dataclass(frozen=True, slots=True)
class RunExtensionPoint:
    observers: tuple[RunObserver, ...] = ()
