from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.events import AgentId, Event, InputReceivedEvent, SessionId, UserMessageEvent
from dura_agent.core.session import AgentSessionConfig, AgentSessionRecord, EventEnvelope


class EnqueueResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event: UserMessageEvent | InputReceivedEvent
    created: bool


class RunLeaseLostError(RuntimeError):
    pass


class RuntimeRepository(Protocol):
    async def initialize(self) -> None: ...

    async def acquire_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
    ) -> bool: ...

    async def release_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
    ) -> None: ...

    async def renew_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
    ) -> bool: ...

    async def create_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        config: AgentSessionConfig,
        metadata: dict[str, JsonValue],
    ) -> AgentSessionRecord: ...

    async def read_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> AgentSessionRecord | None: ...

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        event: UserMessageEvent | InputReceivedEvent,
    ) -> EnqueueResult:
        """Accept replies atomically against live input state, stamping receipt at acceptance.

        Identical previously accepted replies remain idempotent after expiration/consumption.
        """
        ...

    async def promote_next(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
        request_id: str | None = None,
    ) -> EventEnvelope | None:
        """Promote input, or atomically expire an unanswered request when request_id is set.

        An already accepted reply wins over expiry. With no request_id, promote a user message.
        """
        ...

    async def ready_sessions(
        self, *, limit: int = 100, bindings: dict[str, JsonValue] | None = None
    ) -> list[tuple[SessionId, AgentId]]: ...

    async def read_response(
        self, *, session_id: SessionId, agent_id: AgentId, request_id: str
    ) -> InputReceivedEvent | None: ...

    async def append(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
        expected_next_index: int,
        events: Sequence[Event],
    ) -> list[EventEnvelope]: ...

    async def read_history(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        index: int = 0,
    ) -> list[EventEnvelope]: ...
