from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCall,
    ToolCall,
    ToolResponse,
)
from duraagent.harness.domain._validation import Json, nonblank
from duraagent.harness.domain.events import CallRequestEvent, Event, new_id
from duraagent.harness.domain.model_input import ModelInput
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import ModelResponse as ModelResponse

type Report = ModelResponse | ToolResponse


@dataclass(frozen=True, kw_only=True)
class Continue:
    events: tuple[Event, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Reject:
    reason: str
    events: tuple[Event, ...] = ()

    def __post_init__(self):
        nonblank(self.reason, "rejection reason")


@dataclass(frozen=True, kw_only=True)
class Await:
    calls: tuple[CallRequestEvent, ...]
    events: tuple[Event, ...] = ()

    def __post_init__(self):
        if not self.calls or any(
            not isinstance(call, CallRequestEvent) or call.origin is None for call in self.calls
        ):
            raise ValueError("Await requires nonempty derived requests")
        if len({call.origin for call in self.calls}) != len(self.calls):
            raise ValueError("Await requires distinct derivation positions")
        object.__setattr__(self, "calls", tuple(self.calls))


type Decision = Continue | Reject | Await


@dataclass(frozen=True, kw_only=True)
class CallContext:
    session_id: str
    request: CallRequestEvent
    derived: tuple[ModelCall | ToolCall, ...] = ()
    start: CallStartedEvent | None = None
    execution_id: str | None = None
    model_input: ModelInput | None = None
    result: Report | None = None
    events: tuple[ContributedEvent, ...] = ()
    origin_id: str | None = None
    origin_version: str | None = None
    phase: str = "before"
    point: str = "execution"
    _call: ModelCall | ToolCall | None = field(default=None, repr=False)

    def derive(self, request: CallRequestEvent, *, key: str) -> CallRequestEvent:
        if self._call is None or self.phase == "after":
            raise ValueError("Derivation requires a bound before or execution point")
        return self._call.derive(request, point=self.point, key=key)

    def event(self, name: str, value: Json) -> ContributedEvent:
        if self.origin_id is None or self.origin_version is None:
            raise ValueError("Only a bound interceptor may propose contributed Events")
        return ContributedEvent(
            session_id=self.session_id,
            call_id=self.request.call_id,
            origin_id=self.origin_id,
            origin_version=self.origin_version,
            hook=f"{self.request.kind}_call",
            phase=self.phase,
            name=name,
            value=value,
            correlation_id=self.request.correlation_id,
        )


@dataclass(frozen=True, kw_only=True)
class RunContext:
    session_id: str
    run_id: str = field(default_factory=new_id)


@dataclass(frozen=True, kw_only=True)
class SessionSnapshot:
    history: tuple[HistoryEntry, ...]
    pending_inputs: tuple[Event, ...]


@dataclass(frozen=True, kw_only=True)
class Admission:
    created: bool
    item: Event


@dataclass(frozen=True, kw_only=True)
class StagedResult:
    result_id: str
    response: Report


@dataclass(frozen=True, kw_only=True)
class TurnState:
    turn_id: str
    operations: int = 0
    inflight_call_id: str | None = None
    exhausted: bool = False


@dataclass(frozen=True, kw_only=True)
class Activation:
    state: str
    activation_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class ToolExecution:
    state: str
    outcome: str | None = None
    result: Json = None
    received_at: datetime | None = None


class SessionNotFoundError(KeyError):
    """The requested Session has no accepted history."""

    def __str__(self) -> str:
        return str(self.args[0])


class SessionAlreadyExistsError(ValueError):
    """Strict creation found an existing Session instead of creating a new one."""


class SessionBindingError(ValueError):
    """The host capabilities cannot execute the stored Session binding."""


class InputRejectedError(ValueError):
    """An input conflicts with the accepted execution contract."""


class ExecutionNotFoundError(KeyError):
    """A response references an execution absent from the target Session."""


class RunLeaseLostError(RuntimeError):
    """Protected work no longer belongs to this execution attempt."""


class ReceiptPendingError(ValueError):
    """A concurrently admitted receipt must be processed before advancing this Call."""


class Provider(Protocol):
    async def complete(self, context: CallContext) -> ModelResponse | Await: ...
