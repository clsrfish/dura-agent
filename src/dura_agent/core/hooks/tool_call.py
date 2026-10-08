from __future__ import annotations

from dataclasses import dataclass

from dura_agent.core.events import InputRequestedEvent, ToolCallFinishedEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.interception import Interceptor
from dura_agent.core.pipeline import LifecycleObserver, PipelineHandler, PipelineWrapper

type ToolCallResult = ToolCallFinishedEvent | InputRequestedEvent
type ToolCallHandler = PipelineHandler[CallContext, ToolCallResult]
type ToolCallWrapper = PipelineWrapper[CallContext, ToolCallResult]
type ToolCallObserver = LifecycleObserver[CallContext, ToolCallResult]


@dataclass(frozen=True, slots=True)
class ToolCallExtensionPoint:
    """Durable before-call policies, followed by local execution wrappers and observers."""

    interceptors: tuple[Interceptor, ...] = ()
    observers: tuple[ToolCallObserver, ...] = ()
    control_wrappers: tuple[ToolCallWrapper, ...] = ()
