import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from execution_helpers import model_result
from pydantic import BaseModel, ConfigDict
from test_event_runtime import KEY, Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import Continue
from dura_agent.core.session.events import (
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.tools import BoundTool, FunctionTool, ToolCall, ToolDefinition, ToolDispatch
from dura_agent.extensions import CallContributions, Extension


class RenderArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str


class RenderDocument:
    arguments_type = RenderArguments
    definition = ToolDefinition(
        name="render_document",
        description="Render a document.",
        input_schema=RenderArguments.model_json_schema(),
    )

    def __init__(self):
        self.prepared = []

    async def prepare(self, arguments: RenderArguments) -> ToolDispatch:
        self.prepared.append(arguments)
        return ToolDispatch(
            arguments={"document_id": arguments.document_id, "format": "pdf"},
            result_schema={
                "type": "object",
                "properties": {"artifact_id": {"type": "string"}},
                "required": ["artifact_id"],
                "additionalProperties": False,
            },
        )


def render_call():
    return model_result(
        content="",
        tool_calls=(
            ToolCall(
                tool_call_id="render",
                name="render_document",
                arguments={"document_id": "document"},
            ),
        ),
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_dispatch_rejects_non_json_executor_arguments(value):
    with pytest.raises(ValueError):
        ToolDispatch(arguments={"value": value})


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
async def test_worker_consumes_the_same_tool_protocol_without_hitl(
    tmp_path: Path,
    outcome: str,
) -> None:
    tool = RenderDocument()
    observed, phases = [], []

    class Settlement:
        id, version, binding, phases = "settlement", "1", {}, ("before", "after")

        async def intercept(self, context):
            phases.append(context.phase)
            if context.phase == "after":
                assert context.result.outcome == outcome
            return Continue()

    async def committed(envelope, call_next):
        observed.append(envelope.event)
        await call_next(envelope)

    database = tmp_path / "runtime.db"

    def assemble(provider):
        store = SqliteRuntimeStore(database)
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                Extension(
                    id="rendering",
                    version="1",
                    tools=(
                        BoundTool(
                            definition=tool.definition,
                            arguments_type=tool.arguments_type,
                            prepare=tool.prepare,
                        ),
                    ),
                    tool_call=CallContributions(interceptors=(Settlement(),)),
                    event_commit=(committed,),
                ),
            ),
        )
        return runtime, store

    runtime, _ = assemble(Provider(render_call()))
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_operation.waiting is not None
    (dispatch,) = [event for event in observed if isinstance(event, ToolCallDispatchedEvent)]
    assert dispatch.tool_name == "render_document"
    assert dispatch.request.arguments == {"document_id": "document", "format": "pdf"}
    assert "prompt" not in ToolDispatch.model_fields
    assert "input_schema" not in ToolDispatch.model_fields
    assert "kind" not in ToolDispatch.model_fields
    assert phases == ["before"]
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM tool_executions").fetchone() == (0,)

    provider = Provider(model_result(content="Done"))
    runtime, store = assemble(provider)
    submission = dict(**KEY, tool_call_id="render", request_id=dispatch.request.request_id)
    for update, message in (({"result": {"unexpected": True}}, "schema"),):
        with pytest.raises(ValueError, match=message):
            await runtime.submit_tool_result(**(submission | update))
    result = {"artifact_id": "pdf"} if outcome == "succeeded" else {"error": "renderer offline"}
    receipt = await runtime.submit_tool_result(**submission, outcome=outcome, result=result)
    assert receipt.created
    assert receipt.event.causation_id == dispatch.event_id
    assert receipt.event.correlation_id == dispatch.correlation_id
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert phases == ["before", "after"]
    assert tool.prepared == [RenderArguments(document_id="document")]
    assert not (
        await runtime.submit_tool_result(
            **submission,
            outcome=outcome,
            result=result,
        )
    ).created
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_tool_result(
            **submission,
            outcome="failed" if outcome == "succeeded" else "succeeded",
            result=result,
        )
    events = [entry.event for entry in await runtime.history(**KEY)]
    assert not any("approval" in event.event_type for event in events)
    assert [event for event in events if isinstance(event, ToolCallFinishedEvent)] == [
        receipt.event
    ]
    assert len([event for event in events if isinstance(event, ToolCallDispatchedEvent)]) == 1
    assert isinstance(provider.requests[-1].events[-1], ToolCallFinishedEvent)
    assert provider.requests[-1].events[-1].result == result
    await store.rebuild_scheduling_projection()
    await runtime.run_ready()
    assert [entry.event for entry in await runtime.history(**KEY)] == events


async def test_tool_result_survives_interruption_before_finished(tmp_path: Path) -> None:
    class InterruptedStore(SqliteRuntimeStore):
        async def append(self, **kwargs):
            if any(
                isinstance(event, ToolCallFinishedEvent) and event.operation_id == "render"
                for event in kwargs["events"]
            ):
                raise asyncio.CancelledError()
            return await super().append(**kwargs)

    database = tmp_path / "runtime.db"
    tool = RenderDocument()

    def assemble(store, provider):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                Extension(
                    id="rendering",
                    version="1",
                    tools=(
                        BoundTool(
                            definition=tool.definition,
                            arguments_type=tool.arguments_type,
                            prepare=tool.prepare,
                        ),
                    ),
                ),
            ),
        )

    runtime = assemble(InterruptedStore(database), Provider(render_call()))
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    await runtime.run(**KEY)
    dispatch = (await runtime.restore(**KEY)).active_operation.dispatch
    await runtime.submit_tool_result(
        **KEY,
        tool_call_id="render",
        request_id=dispatch.request.request_id,
        result={"artifact_id": "pdf"},
    )
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    runtime = assemble(SqliteRuntimeStore(database), Provider(model_result(content="Done")))
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert len(tool.prepared) == 1
    events = [item.event for item in await runtime.history(**KEY)]
    assert sum(isinstance(event, ToolCallFinishedEvent) for event in events) == 1
    assert (
        sum(
            isinstance(event, ToolCallDispatchedEvent) and event.operation_id == "render"
            for event in events
        )
        == 1
    )


@pytest.mark.parametrize(
    "phase",
    [
        "before_dispatch",
        "after_dispatch",
        "before_receipt",
        "after_receipt",
        "after_promotion",
    ],
)
async def test_function_handler_only_consumes_committed_calls_and_recovers(
    tmp_path: Path,
    phase: str,
) -> None:
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            is_dispatch = any(isinstance(e, ToolCallDispatchedEvent) for e in kwargs["events"])
            if (
                is_dispatch
                and phase in ("before_dispatch", "after_dispatch")
                and not self.interrupted
            ):
                self.interrupted = True
                if phase == "after_dispatch":
                    await super().append(**kwargs)
                raise asyncio.CancelledError()
            return await super().append(**kwargs)

        async def enqueue(self, **kwargs):
            if (
                isinstance(kwargs["event"], ToolCallFinishedEvent)
                and phase in ("before_receipt", "after_receipt")
                and not self.interrupted
            ):
                self.interrupted = True
                if phase == "after_receipt":
                    await super().enqueue(**kwargs)
                raise asyncio.CancelledError()
            return await super().enqueue(**kwargs)

        async def pending_result(self, **kwargs):
            result = await super().pending_result(**kwargs)
            if (
                isinstance(result, ToolCallFinishedEvent)
                and phase == "after_promotion"
                and not self.interrupted
            ):
                self.interrupted = True
                raise asyncio.CancelledError()
            return result

    database = tmp_path / "runtime.db"
    effects = []

    def assemble(store, provider):
        async def render(arguments: RenderArguments):
            history = await store.read_history(**KEY)
            dispatches = [
                item.event for item in history if isinstance(item.event, ToolCallDispatchedEvent)
            ]
            assert len(dispatches) == 1
            assert dispatches[0].tool_call_id == "render"
            assert not any(isinstance(item.event, ToolCallFinishedEvent) for item in history)
            effects.append(arguments.document_id)
            return {"artifact_id": "pdf"}

        return create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                Extension(
                    id="rendering",
                    version="1",
                    tools=(
                        BoundTool.from_tool(
                            FunctionTool(
                                name="render_document",
                                description="Render",
                                arguments_type=RenderArguments,
                                function=render,
                            )
                        ),
                    ),
                ),
            ),
        )

    runtime = assemble(InterruptedStore(database), Provider(render_call()))
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    assert effects == ([] if phase in ("before_dispatch", "after_dispatch") else ["document"])
    runtime = assemble(SqliteRuntimeStore(database), Provider(model_result(content="Done")))
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert effects == ["document"]
    events = [item.event for item in await runtime.history(**KEY)]
    (dispatch,) = [e for e in events if isinstance(e, ToolCallDispatchedEvent)]
    (result,) = [e for e in events if isinstance(e, ToolCallFinishedEvent)]
    assert result.request_id == dispatch.request.request_id
    assert result.causation_id == dispatch.event_id
    assert result.correlation_id == dispatch.correlation_id
    assert result.operation_id == dispatch.operation_id


async def test_any_tool_consumer_can_return_the_same_result_protocol(tmp_path: Path) -> None:
    effects = []

    async def should_not_run(arguments: RenderArguments):
        effects.append(arguments)
        return {"artifact_id": "unexpected"}

    async def consume(envelope, call_next):
        event = envelope.event
        if isinstance(event, ToolCallDispatchedEvent):
            await runtime.submit_tool_result(
                **KEY,
                tool_call_id=event.tool_call_id,
                request_id=event.request.request_id,
                result={"artifact_id": "pdf"},
            )
        await call_next(envelope)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(render_call(), model_result(content="Done")),
        extensions=(
            Extension(
                id="rendering",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="render_document",
                            description="Render",
                            arguments_type=RenderArguments,
                            function=should_not_run,
                        )
                    ),
                ),
                event_commit=(consume,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert effects == []
    assert "execution" not in ToolDefinition.model_fields
    history = await runtime.history(**KEY)
    (result,) = [e.event for e in history if isinstance(e.event, ToolCallFinishedEvent)]
    assert "actor_id" not in type(result).model_fields
    assert result.result == {"artifact_id": "pdf"}


async def test_unknown_tool_result_requires_reconciliation_not_reexecution(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider(render_call(), model_result(content="Done"))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="rendering",
                version="1",
                tools=(
                    BoundTool(
                        definition=RenderDocument.definition,
                        arguments_type=RenderArguments,
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    await runtime.run(**KEY)
    dispatch = (await runtime.restore(**KEY)).active_operation.dispatch
    await runtime.submit_tool_result(
        **KEY,
        tool_call_id="render",
        request_id=dispatch.request.request_id,
        outcome="unknown",
        result="Connection lost after sending work",
    )
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    assert session.active_operation.blocked
    assert len(session.pending_tool_calls()) == 1
    from dura_agent.runtime.model_context import project_model_events

    assert not any(
        isinstance(event, ToolCallFinishedEvent) for event in project_model_events(session)
    )
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).history == session.history
    await runtime.resolve_operation(
        **KEY,
        operation_id="render",
        outcome="succeeded",
        result={"artifact_id": "pdf"},
    )
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert provider.requests[-1].events[-1].result == {"artifact_id": "pdf"}


async def test_runtime_rejects_inline_tool_results(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(render_call(), model_result(content="Stopped")),
    )
    original = runtime._operation_handler

    async def bypass(context):
        operation = context.call.operation
        if operation.kind == "tool":
            return ToolCallFinishedEvent(
                session_id=context.call.session_id,
                tool_call_id=operation.operation_id,
                outcome="succeeded",
                result="inline",
            )
        return await original(context)

    runtime._operation_handler = replace(original, execute=bypass)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    with pytest.raises(ValueError, match="must dispatch a call"):
        await runtime.run(**KEY)
    operation = (await runtime.restore(**KEY)).operations["render"]
    assert operation.dispatch is None
    assert operation.outcome == "failed"
    assert "must dispatch a call" in operation.tool_result.result
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    results = [
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    ]
    assert results == [operation.tool_result]


async def test_function_result_is_committed_before_after_interceptors(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    effects = []

    async def render(arguments):
        effects.append(arguments.document_id)
        return {"artifact_id": "pdf"}

    class Settlement:
        id, version, binding, phases = "settlement", "1", {}, ("after",)

        async def intercept(self, context):
            history = await store.read_history(**KEY)
            assert not any(isinstance(item.event, ToolCallFinishedEvent) for item in history)
            result = await store.read_response(**KEY, request_id=context.result.request_id)
            assert result == context.result
            raise RuntimeError("settlement unavailable")

    provider = Provider(render_call(), model_result(content="Done"))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="rendering",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="render_document",
                            description="Render",
                            arguments_type=RenderArguments,
                            function=render,
                        )
                    ),
                ),
                tool_call=CallContributions(interceptors=(Settlement(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Render")
    with pytest.raises(RuntimeError, match="settlement unavailable"):
        await runtime.run(**KEY)
    state = (await runtime.restore(**KEY)).active_operation
    assert state.blocked
    assert state.tool_result is None
    saved = await store.read_response(**KEY, request_id=state.dispatch.request.request_id)
    assert state.failure.details == {"pending_result_id": saved.event_id}
    with pytest.raises(ValueError, match="cannot replace"):
        await runtime.resolve_operation(
            **KEY,
            operation_id="render",
            outcome="succeeded",
            result={"artifact_id": "altered"},
        )
    await runtime.resolve_operation(
        **KEY,
        operation_id="render",
        outcome="succeeded",
        result=saved.result,
    )
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert effects == ["document"]
    assert (
        sum(isinstance(e.event, ToolCallFinishedEvent) for e in await runtime.history(**KEY)) == 1
    )
