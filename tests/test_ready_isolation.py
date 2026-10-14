import asyncio
from pathlib import Path
from typing import ClassVar

import pytest
from test_event_runtime import Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import InterceptionFailedEvent, OperationStartedEvent
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext
from dura_agent.core.model import ModelResponse
from dura_agent.core.session.models import RunState, SessionRunFailure, SessionRunSuccess
from dura_agent.extensions import Extension
from dura_agent.extensions.contracts import CallContributions


class BrokenPolicy:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "policy"
    version = "1"

    @property
    def binding(self):
        return {}

    async def intercept(self, context: InterceptorContext) -> Continue:
        if context.session_id == "bad":
            raise RuntimeError("policy unavailable")
        return Continue()


async def setup_runtime(tmp_path: Path, policy=None):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider(ModelResponse(content="Healthy"))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="policy",
                version="1",
                model_call=CallContributions(interceptors=(policy or BrokenPolicy(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="bad", content="Bad")
    await runtime.submit_message(session_id="good", content="Good")
    return store, runtime, provider


@pytest.mark.parametrize("limit", [1, 2])
async def test_broken_interceptor_cannot_starve_healthy_session(tmp_path: Path, limit: int) -> None:
    store, runtime, provider = await setup_runtime(tmp_path)
    results = await runtime.run_ready(limit=limit)
    if limit == 1:
        results += await runtime.run_ready(limit=limit)
    assert len(results) == 2
    failure, success = results
    assert isinstance(failure, SessionRunFailure)
    assert failure.session_id == "bad"
    assert failure.error_type == "RuntimeError"
    assert failure.error == "policy unavailable"
    assert isinstance(success, SessionRunSuccess)
    assert success.session_id == "good" and success.outcome.state == RunState.COMPLETED
    assert len(provider.requests) == 1
    assert await store.ready_sessions() == []
    assert await runtime.run_ready(limit=1) == []
    assert (await runtime.run(session_id="bad")).state == RunState.BLOCKED
    history = await runtime.history(session_id="bad")
    failures = [item.event for item in history if isinstance(item.event, InterceptionFailedEvent)]
    assert len(failures) == 1 and failures[0].error == "RuntimeError: policy unavailable"
    assert not any(isinstance(item.event, OperationStartedEvent) for item in history)

    operation_id = failures[0].operation_id
    assert operation_id is not None
    with pytest.raises(ValueError, match="only be reconciled as failed"):
        await runtime.resolve_operation(
            session_id="bad",
            operation_id=operation_id,
            actor_id="operator",
            reason="Abandon failed policy",
            outcome="succeeded",
            result="Must not bypass policy",
        )
    await runtime.resolve_operation(
        session_id="bad",
        operation_id=operation_id,
        actor_id="operator",
        reason="Abandon failed policy",
        outcome="failed",
        result="Operation not executed: policy unavailable",
    )
    assert (await runtime.run(session_id="bad")).state == RunState.IDLE
    assert len(provider.requests) == 1


async def test_run_ready_propagates_cancellation_without_blocking_interceptor(
    tmp_path: Path,
) -> None:
    class CancelPolicy(BrokenPolicy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context: InterceptorContext) -> Continue:
            raise asyncio.CancelledError

    _, runtime, provider = await setup_runtime(tmp_path, CancelPolicy())
    with pytest.raises(asyncio.CancelledError):
        await runtime.run_ready()
    assert not provider.requests
    history = await runtime.history(session_id="bad")
    assert not any(isinstance(item.event, InterceptionFailedEvent) for item in history)


async def test_run_ready_reports_execution_failure_and_continues(tmp_path: Path) -> None:
    class PassingPolicy(BrokenPolicy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context: InterceptorContext) -> Continue:
            return Continue()

    _, runtime, provider = await setup_runtime(tmp_path, PassingPolicy())
    provider.responses = iter(())
    results = await runtime.run_ready()
    assert len(results) == 2
    assert all(isinstance(item, SessionRunFailure) for item in results)
    assert len(provider.requests) == 2
    assert await runtime.run_ready() == []
