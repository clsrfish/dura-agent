"""Behavioral tests for context compaction ModelContext projection and atomic split boundaries."""

from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ContextCompactedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from duraagent.harness.extensions.builtin.compaction import CompactionConfig, compaction
from duraagent.harness.runtime import (
    Await,
    Continue,
    ExecutionPoint,
    ModelContext,
    ToolResultSpec,
    prepare_model_context,
)
from tests._support.spec import spec


@runtime_checkable
class _BeforeInterceptor(Protocol):
    async def intercept(
        self,
        session: Session,
        call_id: str,
        point: ExecutionPoint,
        *,
        report: object = None,
    ) -> object: ...


def _tool_exchange(session_id: str, model_call_id: str, tool_call_id: str, name: str):
    model_req = ModelCallRequestEvent(session_id=session_id, call_id=model_call_id)
    model_start = CallStartedEvent(session_id=session_id, call_id=model_call_id)
    model_result = ModelResultEvent(
        session_id=session_id,
        call_id=model_call_id,
        content="",
        tool_calls=(ModelToolCall(tool_call_id=tool_call_id, name=name, arguments={"x": 1}),),
    )
    tool_req = ToolCallRequestEvent(
        session_id=session_id,
        name=name,
        arguments={"x": 1},
        origin=CallOrigin(
            call_id=model_call_id,
            status="completed",
            point="result",
            key=tool_call_id,
        ),
    )
    tool_start = CallStartedEvent(
        session_id=session_id,
        call_id=tool_req.call_id,
        result_spec=ToolResultSpec(),
    )
    tool_res = ToolResultEvent(
        session_id=session_id,
        call_id=tool_req.call_id,
        outcome="succeeded",
        result={"ok": True},
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return model_req, model_start, model_result, tool_req, tool_start, tool_res


def _compaction_binding(ext) -> SessionBinding:
    return SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call",
                id=ext.model_call[0].id,
                version=ext.model_call[0].version,
                phases=("before",),
            ),
        )
    )


def _before_point(ext) -> ExecutionPoint:
    interceptor = ext.model_call[0]
    return ExecutionPoint(
        origin_id=interceptor.id,
        origin_version=interceptor.version,
        hook="model_call",
        phase="before",
        point=interceptor.id,
    )


@spec(
    given="history ending with a tool exchange and interleaved external input",
    when="compaction triggers with a small keep_recent_events",
    then="the derived summary call never splits the tool group",
)
async def test_compaction_keeps_atomic_tool_group_and_interleaved_external_input():
    ext = compaction(
        CompactionConfig(
            max_context_tokens=100,
            trigger_ratio=0.1,
            keep_recent_events=1,
            chars_per_token=1,
        )
    )
    u1 = UserInputEvent(session_id="s", content="a" * 80)
    m_req, m_start, m_res, trq, t_start, trs = _tool_exchange("s", "m1", "tc-1", "read")
    ext_ev = ExternalInputEvent(session_id="s", source="timer", name="tick", value={"n": 1})
    next_req = ModelCallRequestEvent(session_id="s")
    session = Session(
        (
            SessionCreatedEvent(
                session_id="s",
                config=SessionChoices(model=ModelSettings(name="m")),
                binding=_compaction_binding(ext),
            ),
            u1,
            m_req,
            m_start,
            m_res,
            trq,
            t_start,
            ext_ev,
            trs,
            next_req,
        )
    )
    interceptor = ext.model_call[0]
    assert isinstance(interceptor, _BeforeInterceptor)
    decision = await interceptor.intercept(session, next_req.call_id, _before_point(ext))
    assert isinstance(decision, Await)
    assert len(decision.calls) == 1
    derived = decision.calls[0]
    assert isinstance(derived, ModelCallRequestEvent)
    derived_prompt = derived.prompt or ""
    assert "a" * 80 in derived_prompt
    assert "tick" not in derived_prompt
    assert ModelContext(events=(m_res, trq, ext_ev, trs)).events == (m_res, trq, ext_ev, trs)


@spec(
    given="a compaction derived call and committed ContextCompactedEvent",
    when="preparing ModelContext",
    then=(
        "the derived call strips tools and core projects compacted history without needing the "
        "extension"
    ),
)
async def test_compaction_derived_call_strips_tools_and_core_projects_compacted_history():
    ext = compaction(
        CompactionConfig(
            max_context_tokens=100,
            trigger_ratio=0.1,
            keep_recent_events=1,
            chars_per_token=1,
        )
    )
    u1 = UserInputEvent(session_id="s", content="old message " * 10)
    m1_req = ModelCallRequestEvent(session_id="s")
    m1_start = CallStartedEvent(session_id="s", call_id=m1_req.call_id)
    m1_res = ModelResultEvent(session_id="s", call_id=m1_req.call_id, content="old reply")
    u2 = UserInputEvent(session_id="s", content="recent message")
    m2_req = ModelCallRequestEvent(session_id="s")

    session = Session(
        (
            SessionCreatedEvent(
                session_id="s",
                config=SessionChoices(
                    system_prompt="Base prompt",
                    model=ModelSettings(name="m"),
                ),
                binding=_compaction_binding(ext),
            ),
            u1,
            m1_req,
            m1_start,
            m1_res,
            u2,
            m2_req,
        )
    )
    interceptor = ext.model_call[0]
    assert isinstance(interceptor, _BeforeInterceptor)
    decision = await interceptor.intercept(session, m2_req.call_id, _before_point(ext))
    assert isinstance(decision, Await)
    derived = decision.calls[0]
    assert isinstance(derived, ModelCallRequestEvent)
    session = session.accept(derived)
    tools = (ToolDefinition(name="read", description="Read file", input_schema={}),)

    derived_context = prepare_model_context(derived, session, tools, projectors=ext.model_context)
    assert derived_context.prompt == derived.prompt
    assert derived_context.events == ()
    assert derived_context.tools == ()

    session = session.accept(
        CallStartedEvent(session_id="s", call_id=derived.call_id),
        ModelResultEvent(session_id="s", call_id=derived.call_id, content="Summary of old turns"),
        ContextCompactedEvent(
            session_id="s",
            call_id=m2_req.call_id,
            origin_id=ext.model_call[0].id,
            origin_version=ext.model_call[0].version,
            through_event_id=m1_res.event_id,
            summary="Summary of old turns",
            summary_call_id=derived.call_id,
        ),
        CallStartedEvent(session_id="s", call_id=m2_req.call_id),
    )

    # Core projects ContextCompactedEvent without needing any compaction projector installed.
    projected = prepare_model_context(m2_req, session, tools)
    assert projected.events == (u2,)
    assert "Base prompt" in projected.system_prompt
    assert "Summary of old turns" in projected.system_prompt
    assert projected.tools == tools
    assert u1 in session.history and m1_res in session.history


@spec(
    given="a prior ContextCompactedEvent after a high-token turn",
    when="evaluating compaction for a small follow-up turn",
    then="stale pre-compaction token usage does not re-trigger compaction",
)
async def test_compaction_ignores_pre_compaction_usage_metadata():
    ext = compaction(
        CompactionConfig(
            max_context_tokens=1000,
            trigger_ratio=0.5,
            keep_recent_events=1,
            chars_per_token=4,
        )
    )
    u1 = UserInputEvent(session_id="s", content="a" * 400)
    m1_req = ModelCallRequestEvent(session_id="s")
    m1_res = ModelResultEvent(
        session_id="s",
        call_id=m1_req.call_id,
        content="short",
        metadata=ModelResponseMetadata(input_tokens=9000, output_tokens=50),
    )
    u2 = UserInputEvent(session_id="s", content="next")
    m2_req = ModelCallRequestEvent(session_id="s")
    compact_event = ContextCompactedEvent(
        session_id="s",
        call_id=m2_req.call_id,
        origin_id=ext.model_call[0].id,
        origin_version=ext.model_call[0].version,
        through_event_id=u1.event_id,
        summary="concise summary",
        summary_call_id="sum-1",
    )
    m2_res = ModelResultEvent(session_id="s", call_id=m2_req.call_id, content="ok")
    u3 = UserInputEvent(session_id="s", content="follow up")
    m3_req = ModelCallRequestEvent(session_id="s")

    session = Session(
        (
            SessionCreatedEvent(
                session_id="s",
                config=SessionChoices(model=ModelSettings(name="m")),
                binding=_compaction_binding(ext),
            ),
            u1,
            m1_req,
            CallStartedEvent(session_id="s", call_id=m1_req.call_id),
            m1_res,
            u2,
            m2_req,
            compact_event,
            CallStartedEvent(session_id="s", call_id=m2_req.call_id),
            m2_res,
            u3,
            m3_req,
        )
    )
    interceptor = ext.model_call[0]
    assert isinstance(interceptor, _BeforeInterceptor)
    assert isinstance(
        await interceptor.intercept(session, m3_req.call_id, _before_point(ext)),
        Continue,
    )
