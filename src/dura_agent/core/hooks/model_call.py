from __future__ import annotations

from dataclasses import dataclass

from dura_agent.core.events import ReasoningEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.interception import Interceptor
from dura_agent.core.pipeline import LifecycleObserver, PipelineHandler, PipelineWrapper

type ModelCallHandler = PipelineHandler[CallContext, ReasoningEvent]
type ModelCallWrapper = PipelineWrapper[CallContext, ReasoningEvent]
type ModelCallObserver = LifecycleObserver[CallContext, ReasoningEvent]


@dataclass(frozen=True, slots=True)
class ModelCallExtensionPoint:
    """Durable before-call policies, followed by local execution wrappers and observers."""

    interceptors: tuple[Interceptor, ...] = ()
    observers: tuple[ModelCallObserver, ...] = ()
    control_wrappers: tuple[ModelCallWrapper, ...] = ()
