import asyncio
from pathlib import Path
from typing import ClassVar

import pytest
from execution_helpers import model_result
from test_event_runtime import Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext
from dura_agent.core.session.events import ModelCallFinishedEvent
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
    provider = Provider(model_result(content="Healthy"))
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
async def test_broken_interceptor_cannot_starve_healthy_session(
    tmp_path: Path, limit: int, caplog: pytest.LogCaptureFixture
) -> None:
    store, runtime, provider = await setup_runtime(tmp_path)
    assert await runtime.run_ready(limit=limit) is None
    if limit == 1:
        await runtime.run_ready(limit=limit)
    (failure,) = [record for record in caplog.records if record.name == "dura_agent.runtime.engine"]
    assert failure.getMessage() == "ready session failed: bad"
    assert failure.exc_info is not None
    assert failure.exc_info[0] is RuntimeError
    assert str(failure.exc_info[1]) == "policy unavailable"
    healthy = await runtime.restore(session_id="good")
    assert healthy.next_operation() is None
    assert isinstance(healthy.last_event, ModelCallFinishedEvent)
    assert healthy.last_event.content == "Healthy"
    assert len(provider.requests) == 1
    assert await store.ready_sessions() == []
    history = await runtime.history(session_id="bad")
    assert await runtime.run_ready(limit=1) is None
    assert await runtime.run(session_id="bad") is None
    assert await runtime.history(session_id="bad") == history
    failures = [item.event for item in history if isinstance(item.event, ModelCallFinishedEvent)]
    assert len(failures) == 1 and failures[0].error == "RuntimeError: policy unavailable"
    assert failures[0].content is None and failures[0].outcome == "failed"

    operation_id = failures[0].operation_id
    assert operation_id is not None
    with pytest.raises(ValueError, match="not blocked"):
        await runtime.resolve_operation(
            session_id="bad",
            operation_id=operation_id,
            outcome="succeeded",
            result="Must not bypass policy",
        )
    await runtime.run(session_id="bad")
    assert await runtime.history(session_id="bad") == history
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
    assert not any(isinstance(item.event, ModelCallFinishedEvent) for item in history)


async def test_run_ready_reports_execution_failure_and_continues(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class PassingPolicy(BrokenPolicy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context: InterceptorContext) -> Continue:
            return Continue()

    _, runtime, provider = await setup_runtime(tmp_path, PassingPolicy())
    provider.responses = iter(())
    await runtime.run_ready()
    failures = [record for record in caplog.records if record.name == "dura_agent.runtime.engine"]
    assert [record.getMessage() for record in failures] == [
        "ready session failed: bad",
        "ready session failed: good",
    ]
    assert all(record.exc_info is not None for record in failures)
    for session_id in ("bad", "good"):
        session = await runtime.restore(session_id=session_id)
        assert isinstance(session.last_event, ModelCallFinishedEvent)
        assert session.last_event.outcome == "failed"
    assert len(provider.requests) == 2
    await runtime.run_ready()
    assert len(provider.requests) == 2


@pytest.mark.parametrize("boundary", ["read_session_start", "restore", "acquire_run"])
async def test_run_ready_logs_infrastructure_failure_without_a_synthetic_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, boundary: str
) -> None:
    store, runtime, provider = await setup_runtime(tmp_path)
    history = await runtime.history(session_id="bad")
    target = runtime if boundary == "restore" else store
    original = getattr(target, boundary)

    async def fail_one_session(*, session_id, **kwargs):
        if session_id == "bad":
            raise OSError("storage unavailable")
        return await original(session_id=session_id, **kwargs)

    monkeypatch.setattr(target, boundary, fail_one_session)
    assert await runtime.run_ready() is None
    assert await runtime.history(session_id="bad") == history
    healthy = await runtime.restore(session_id="good")
    assert healthy.next_operation() is None
    assert isinstance(healthy.last_event, ModelCallFinishedEvent)
    assert healthy.last_event.content == "Healthy"
    assert len(provider.requests) == 1
    (failure,) = [record for record in caplog.records if record.name == "dura_agent.runtime.engine"]
    assert failure.getMessage() == "ready session failed: bad"
    assert failure.exc_info is not None and failure.exc_info[0] is OSError
    assert str(failure.exc_info[1]) == "storage unavailable"


async def test_run_ready_propagates_discovery_failure(tmp_path: Path, monkeypatch) -> None:
    store, runtime, provider = await setup_runtime(tmp_path)

    async def unavailable(**kwargs):
        raise OSError("discovery unavailable")

    monkeypatch.setattr(store, "ready_sessions", unavailable)
    with pytest.raises(OSError, match="discovery unavailable"):
        await runtime.run_ready()
    assert not provider.requests
