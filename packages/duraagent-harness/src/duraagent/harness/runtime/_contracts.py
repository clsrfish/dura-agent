from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite
from typing import Literal, Protocol
from urllib.parse import quote, unquote

from duraagent.harness.domain import ToolResponse
from duraagent.harness.domain._validation import (
    Json,
    aware_time,
    finite_json,
    nonblank,
    revalidated,
)
from duraagent.harness.domain.events import (
    CallRequestEvent,
    Event,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ToolCallRequestEvent,
    new_id,
)
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import ModelResponse as ModelResponse
from duraagent.harness.domain.value_objects import ModelSettings, ToolDefinition

from ._model_context import ModelContext

type Report = ModelResponse | ToolResponse
type EphemeralKind = Literal["model_delta", "tool_progress"]
type EphemeralSubscriber = Callable[[EphemeralUpdate], None]
type SessionExecutionState = Literal["running", "waiting", "idle"]
type InboxDisposition = Literal["queued", "pending"]
type WakePolicy = Literal["immediate", "batch", "passive"]
type RuntimeNotificationKind = Literal[
    "session_created",
    "session_metadata_updated",
    "session_config_updated",
    "session_state_changed",
]
type RuntimeSubscriber = Callable[[RuntimeNotification], None]


def _validate_nonnegative_seconds(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


@dataclass(frozen=True, kw_only=True)
class InboxBatchPolicy:
    """Activation batching and tiered wake-up policy for a Session's Agent Inbox."""

    debounce_seconds: float = 0.0
    max_wait_seconds: float | None = None
    wake_classifier: Callable[[Event], WakePolicy | None] | None = None

    def __post_init__(self):
        debounce = _validate_nonnegative_seconds(self.debounce_seconds, "debounce_seconds")
        max_wait = (
            None
            if self.max_wait_seconds is None
            else _validate_nonnegative_seconds(self.max_wait_seconds, "max_wait_seconds")
        )
        if max_wait is not None and max_wait < debounce:
            raise ValueError("max_wait_seconds must be >= debounce_seconds")
        if self.wake_classifier is not None and not callable(self.wake_classifier):
            raise TypeError("wake_classifier must be callable")
        object.__setattr__(self, "debounce_seconds", debounce)
        object.__setattr__(self, "max_wait_seconds", max_wait)

    def classify(self, event: Event) -> WakePolicy:
        """Resolve the effective wake-up policy for an admitted inbox event."""
        if self.wake_classifier is not None:
            decision = self.wake_classifier(event)
            if decision is not None:
                if decision not in ("immediate", "batch", "passive"):
                    raise ValueError(
                        "wake_classifier must return 'immediate', 'batch', or 'passive', "
                        f"got {decision!r}"
                    )
                return decision
        if self.debounce_seconds <= 0:
            return "immediate"
        if isinstance(event, ExternalInputEvent):
            return "batch"
        return "immediate"


@dataclass(frozen=True, kw_only=True)
class SessionSummary:
    session_id: str
    model: str | None = None
    metadata: dict[str, Json] = field(default_factory=dict)
    execution_state: SessionExecutionState = "idle"
    activation_state: str = "absent"
    waiting_call_count: int = 0
    pending_input_count: int = 0
    last_wake_source: str | None = None
    needs_attention: bool = False
    can_resume: bool = False
    history_version: int = 0
    created_at: datetime
    updated_at: datetime

    def __post_init__(self):
        nonblank(self.session_id, "session identity")
        if self.model is not None:
            nonblank(self.model, "model selector")
        if not isinstance(self.metadata, dict):
            raise ValueError("Session metadata must be a JSON object")
        finite_json(self.metadata)
        if self.execution_state not in ("running", "waiting", "idle"):
            raise ValueError("Session execution state must be 'running', 'waiting', or 'idle'")
        if self.activation_state not in ("active", "idle", "absent"):
            raise ValueError("Session activation state must be 'active', 'idle', or 'absent'")
        for count_name in ("waiting_call_count", "pending_input_count", "history_version"):
            count = getattr(self, count_name)
            if type(count) is not int or count < 0:
                raise ValueError(f"{count_name} must be a nonnegative integer")
        if self.last_wake_source is not None:
            nonblank(self.last_wake_source, "last wake source")
        if type(self.needs_attention) is not bool:
            raise ValueError("needs_attention must be a boolean")
        if type(self.can_resume) is not bool:
            raise ValueError("can_resume must be a boolean")
        if not isinstance(self.created_at, datetime) or not isinstance(self.updated_at, datetime):
            raise ValueError("Session timestamps must be aware datetimes")
        aware_time(self.created_at)
        aware_time(self.updated_at)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, kw_only=True)
class CancellationResult:
    session_id: str
    cancelled: bool
    execution_state: SessionExecutionState
    event_id: str | None = None

    def __post_init__(self):
        nonblank(self.session_id, "session identity")
        if type(self.cancelled) is not bool:
            raise ValueError("cancelled must be a boolean")
        if self.execution_state not in ("running", "waiting", "idle"):
            raise ValueError("Session execution state must be 'running', 'waiting', or 'idle'")
        if self.event_id is not None:
            nonblank(self.event_id, "cancellation event identity")


@dataclass(frozen=True, kw_only=True)
class RuntimeNotification:
    kind: RuntimeNotificationKind
    session_id: str
    summary: SessionSummary
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        if self.kind not in (
            "session_created",
            "session_metadata_updated",
            "session_config_updated",
            "session_state_changed",
        ):
            raise ValueError("Invalid Runtime notification kind")
        nonblank(self.session_id, "session identity")
        if not isinstance(self.summary, SessionSummary):
            raise TypeError("Runtime notification summary must be a SessionSummary")
        if self.summary.session_id != self.session_id:
            raise ValueError("Runtime notification session_id must match summary.session_id")
        if not isinstance(self.timestamp, datetime):
            raise ValueError("Runtime notification timestamp must be an aware datetime")
        aware_time(self.timestamp)
        object.__setattr__(self, "summary", deepcopy(self.summary))


@dataclass(frozen=True, kw_only=True)
class EphemeralUpdate:
    session_id: str
    call_id: str
    kind: EphemeralKind
    text: str | None = None
    data: Json = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        nonblank(self.session_id, "session identity")
        nonblank(self.call_id, "call identity")
        if self.kind not in ("model_delta", "tool_progress"):
            raise ValueError("Ephemeral update kind must be 'model_delta' or 'tool_progress'")
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError("Ephemeral update text must be a string or None")
        finite_json(self.data)
        aware_time(self.timestamp)
        object.__setattr__(self, "data", deepcopy(self.data))


class SessionConfigurationError(ValueError):
    """Session settings were rejected before creation or execution."""


@dataclass(frozen=True, kw_only=True)
class Continue:
    events: tuple[Event, ...] = ()
    model: ModelSettings | None = None
    arguments: dict[str, Json] | None = None
    report: Report | None = None

    def __post_init__(self):
        if self.model is not None:
            if not isinstance(self.model, ModelSettings):
                raise ValueError("Model override must be ModelSettings")
            object.__setattr__(self, "model", revalidated(self.model))
        if self.arguments is not None:
            if not isinstance(self.arguments, dict):
                raise ValueError("Tool argument overrides must be a JSON object")
            finite_json(self.arguments)
            object.__setattr__(self, "arguments", deepcopy(self.arguments))
        if self.report is not None:
            if not isinstance(self.report, ModelResponse | ToolResponse):
                raise ValueError("Report override must be a ModelResponse or ToolResponse")
            object.__setattr__(self, "report", revalidated(self.report))


@dataclass(frozen=True, kw_only=True)
class Retry:
    retry_at: datetime | None = None
    reason: str | None = None

    def __post_init__(self):
        if self.retry_at is not None:
            if not isinstance(self.retry_at, datetime):
                raise ValueError("Retry requires an aware timestamp")
            aware_time(self.retry_at)
        if self.reason is not None:
            nonblank(self.reason, "retry reason")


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


type Decision = Continue | Reject | Await | Retry


@dataclass(frozen=True, kw_only=True)
class ExecutionPoint:
    origin_id: str
    origin_version: str
    hook: str
    phase: str
    point: str

    def __post_init__(self):
        nonblank(self.origin_id, "execution origin")
        nonblank(self.origin_version, "execution origin version")
        nonblank(self.point, "execution point")
        if self.hook not in {"model_call", "tool_call"} or self.phase not in {
            "before",
            "around",
            "after",
            "on_error",
        }:
            raise ValueError("Invalid execution point")


@dataclass(frozen=True, kw_only=True)
class ObservationContext:
    runtime_id: str


@dataclass(frozen=True, kw_only=True)
class RunContext:
    session_id: str
    run_id: str = field(default_factory=new_id)


@dataclass(frozen=True, kw_only=True)
class ModelInvocation:
    request: ModelCallRequestEvent
    model_context: ModelContext
    provider_id: str
    provider_type: str


@dataclass(frozen=True, kw_only=True)
class ToolInvocation:
    request: ToolCallRequestEvent
    definition: ToolDefinition
    model_tool_call_id: str | None = None


type InvocationContext = ModelInvocation | ToolInvocation


@dataclass(frozen=True, kw_only=True)
class SessionSnapshot:
    history: tuple[HistoryEntry, ...]
    pending_inputs: tuple[Event, ...]


@dataclass(frozen=True, kw_only=True)
class Admission:
    created: bool
    item: Event
    disposition: InboxDisposition = "pending"

    def __post_init__(self) -> None:
        if self.disposition not in ("queued", "pending"):
            raise ValueError("Inbox disposition must be 'queued' or 'pending'")


@dataclass(frozen=True, kw_only=True)
class ResponseAdmission:
    created: bool
    response_id: str
    response: Report


@dataclass(frozen=True, kw_only=True)
class StagedResult:
    result_id: str
    response: Report
    created: bool = field(default=False, compare=False)


@dataclass(frozen=True, kw_only=True)
class TurnState:
    turn_id: str
    operations: int = 0
    inflight_call_id: str | None = None
    inflight_call_ids: tuple[str, ...] = ()
    exhausted: bool = False

    def __post_init__(self) -> None:
        if self.inflight_call_ids:
            ids = tuple(dict.fromkeys(self.inflight_call_ids))
            object.__setattr__(self, "inflight_call_ids", ids)
            if self.inflight_call_id is None:
                object.__setattr__(self, "inflight_call_id", ids[0])
        elif self.inflight_call_id is not None:
            object.__setattr__(self, "inflight_call_ids", (self.inflight_call_id,))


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


@dataclass(frozen=True, kw_only=True)
class ForkResult:
    session_id: str
    created: bool
    fork_sequence: int

    def __post_init__(self) -> None:
        nonblank(self.session_id, "session identity")
        if type(self.created) is not bool:
            raise ValueError("created must be a boolean")
        if type(self.fork_sequence) is not int or self.fork_sequence < 0:
            raise ValueError("fork_sequence must be a nonnegative integer")


class SessionNotFoundError(KeyError):
    """The requested Session has no accepted history."""

    def __str__(self) -> str:
        return str(self.args[0])


class SessionAlreadyExistsError(ValueError):
    """Strict creation found an existing Session instead of creating a new one."""


class InvalidForkBoundaryError(ValueError):
    """The requested fork sequence is out of range or not a consistent Call boundary."""


class SessionBindingError(ValueError):
    """The host capabilities cannot execute the stored Session binding."""


class InputRejectedError(ValueError):
    """An input conflicts with the accepted execution contract."""


class PendingInputNotFoundError(LookupError):
    """No Agent Inbox entry matches the requested input identity."""


class InputAlreadyConsumedError(RuntimeError):
    """The Agent Inbox entry has already been consumed by the execution loop."""


class RunLeaseLostError(RuntimeError):
    """Protected work no longer belongs to this execution attempt."""


class ReceiptPendingError(ValueError):
    """A concurrently admitted receipt must be processed before advancing this Call."""


class SessionVersionConflictError(RuntimeError):
    """Concurrent admission invalidated the candidate aggregate version."""


@dataclass(frozen=True, kw_only=True)
class ModelDescriptor:
    provider_id: str
    provider_type: str
    vendor: str
    model_id: str
    display_name: str | None = None
    reasoning_efforts: tuple[str, ...] | None = None
    max_context_window_tokens: int | None = None
    max_output_tokens: int | None = None

    def __post_init__(self):
        for field_name in ("provider_id", "provider_type", "vendor", "model_id"):
            nonblank(getattr(self, field_name), field_name)
        if self.display_name is not None:
            nonblank(self.display_name, "display_name")
        if self.reasoning_efforts is not None:
            if not isinstance(self.reasoning_efforts, tuple):
                raise ValueError("reasoning_efforts must be a tuple of nonblank strings")
            seen: set[str] = set()
            for effort in self.reasoning_efforts:
                nonblank(effort, "reasoning_effort")
                if effort in seen:
                    raise ValueError(f"Duplicate reasoning_effort: {effort}")
                seen.add(effort)
        if self.max_context_window_tokens is not None and (
            type(self.max_context_window_tokens) is not int or self.max_context_window_tokens <= 0
        ):
            raise ValueError("max_context_window_tokens must be a positive integer")
        if self.max_output_tokens is not None and (
            type(self.max_output_tokens) is not int or self.max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")

    @property
    def name(self) -> str:
        return "/".join(
            quote(value, safe="") for value in (self.provider_id, self.vendor, self.model_id)
        )


class Provider(Protocol):
    async def models(self) -> tuple[ModelDescriptor, ...]: ...

    async def complete(
        self, model_context: ModelContext, *, session_id: str, call_id: str
    ) -> ModelResponse: ...


def parse_model_selector(name: str) -> tuple[str, str, str]:
    """Decode only canonical instance/vendor/model selectors, without discovery."""
    nonblank(name, "model selector")
    parts = name.split("/")
    if len(parts) != 3:
        raise ValueError("Model selector must identify provider/vendor/model")
    values = tuple(unquote(part, encoding="utf-8", errors="strict") for part in parts)
    for value in values:
        nonblank(value, "model coordinate")
    if "/".join(quote(value, safe="") for value in values) != name:
        raise ValueError("Model selector must use canonical percent encoding")
    return values[0], values[1], values[2]
