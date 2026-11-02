"""Application invocation contexts, provider ports and execution handlers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from dura_agent.core.execution import (
    BeforeInterception,
    Continue,
    Interceptor,
    ModelRequest,
    Wait,
)
from dura_agent.core.session.call import Call
from dura_agent.core.session.events import (
    CallRequestedEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.session.models import InterceptorBinding, SessionId


def bind_interceptors(
    model_call: Sequence[Interceptor], tool_call: Sequence[Interceptor]
) -> tuple[InterceptorBinding, ...]:
    bindings: list[InterceptorBinding] = []
    for hook, interceptors in (("model_call", model_call), ("tool_call", tool_call)):
        if len({item.id for item in interceptors}) != len(interceptors):
            raise ValueError(f"interceptor ids must be unique within {hook}")
        for item in interceptors:
            if (
                not item.phases
                or len(set(item.phases)) != len(item.phases)
                or any(phase not in ("before", "after") for phase in item.phases)
            ):
                raise ValueError("interceptor phases must be unique before/after values")
            bindings.append(
                InterceptorBinding(
                    hook="model_call" if hook == "model_call" else "tool_call",
                    id=item.id,
                    version=item.version,
                    config=item.binding,
                    phases=item.phases,
                )
            )
    return tuple(bindings)


class ModelProvider(Protocol):
    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        """Encode model_request and return a candidate owned by this Session and operation.

        Reject unsupported model settings. Runtime supplies causality and owns staging
        and commitment; returning an event does not commit it.
        """
        ...


@dataclass(frozen=True, slots=True)
class CallContext:
    """One detached invocation input for execution, Providers and wrappers.

    Identity and attempt metadata have one source; parent and child views carry
    no Session mutation or lease capability.
    """

    operation: CallRequestedEvent
    session_id: SessionId
    model_request: ModelRequest | None = None
    run_id: str | None = None
    agent_name: str | None = None
    event_id: str | None = None
    attempt_id: str | None = None
    parent: CallRequestedEvent | None = None
    children: tuple[Call, ...] = ()

    def __post_init__(self) -> None:
        if (self.operation.kind == "model") != (self.model_request is not None):
            raise ValueError("only model operations require a prepared model request")

    def child(self, key: str) -> Call | None:
        return next(
            (
                child
                for child in self.children
                if child.requested.child_key == key and child.requested.source_id is None
            ),
            None,
        )


@dataclass(frozen=True, slots=True)
class RunContext:
    run_id: str
    session_id: SessionId
    agent_name: str | None = None
    start_event_index: int = 0


type OperationResult = ModelCallFinishedEvent | ToolCallFinishedEvent | ToolCallDispatchedEvent

type ToolCallConsumer = Callable[
    [ToolCallDispatchedEvent, CallContext], Awaitable[ToolCallFinishedEvent | Wait | None]
]


@dataclass(frozen=True, slots=True)
class OperationHandler:
    """The terminal interceptor; dependency checks precede execution and consumption."""

    execute: Callable[
        [CallContext], Awaitable[ModelCallFinishedEvent | ToolCallDispatchedEvent | Wait]
    ]
    consume_tool_call: ToolCallConsumer | None = None
    unhandled_tools: tuple[str, ...] = ()

    def pending_dependency(self, children: Sequence[Call]) -> Wait | None:
        dependencies = tuple(child.requested.event_id for child in children if not child.finished)
        return Wait(dependencies=dependencies) if dependencies else None

    async def intercept(self, context: BeforeInterception) -> Continue | Wait:
        return self.pending_dependency(context.children) or Continue()

    async def __call__(
        self,
        context: CallContext,
    ) -> ModelCallFinishedEvent | ToolCallDispatchedEvent | Wait:
        waiting = self.pending_dependency(context.children)
        if waiting is not None:
            return waiting
        return await self.execute(context)
