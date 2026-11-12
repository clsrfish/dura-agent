from contextlib import suppress

import pytest

from duraagent.harness.domain import Session, SessionCreatedEvent, SessionRepository, UserInputEvent
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider

pytestmark = pytest.mark.acceptance


@pytest.mark.requirement("ARC-001", "RUN-008", "SES-004", "SES-003")
@pytest.mark.architecture("Session repository")
@pytest.mark.diagram("architecture/layers.component:repository")
async def test_repository_preserves_aggregate_identity_and_detached_replay(make_store):
    """Given a repository, when reopened, then creation is unique and history rebuilds its owner."""
    store = make_store()
    await store.initialize()
    repository: SessionRepository = store
    assert await repository.read_history(session_id="missing") == ()
    creation = SessionCreatedEvent(session_id="session", metadata={"title": "Original"})
    assert await repository.create_session(event=creation) is True
    with suppress(TypeError):
        creation.metadata["title"] = "Changed input"

    reopened: SessionRepository = make_store()
    replacement = SessionCreatedEvent(session_id="session", metadata={"title": "Replacement"})
    assert await reopened.create_session(event=replacement) is False
    history = await reopened.read_history(session_id="session")
    assert len(history) == 1 and history[0].index == 0
    original = history[0].event
    assert isinstance(original, SessionCreatedEvent)
    assert original.event_id == creation.event_id and original.metadata == {"title": "Original"}
    with suppress(TypeError):
        original.metadata["title"] = "Changed observation"

    retained = await repository.read_history(session_id="session")
    session = Session.replay(entry.event for entry in retained)
    assert session.session_id == "session" and session.metadata == {"title": "Original"}
    assert retained == await reopened.read_history(session_id="session")
    assert session.calls == {}


@pytest.mark.requirement("ARC-001", "RUN-001", "SES-004")
@pytest.mark.architecture("Session repository")
@pytest.mark.diagram("architecture/layers.component:repository")
async def test_repository_reads_committed_history_without_admitting_or_executing_work(make_runtime):
    """Given queued input and a lease, when reading history, then only committed events show."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    runtime, store = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work", event_id="input")
    repository: SessionRepository = store
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        history = await repository.read_history(session_id="session")
        assert len(history) == 2 and isinstance(history[0].event, SessionCreatedEvent)
        assert isinstance(history[1].event, UserInputEvent) and history[1].event.event_id == "input"
        assert provider.requests == []
        assert [event.event_id for event in await store.pending_inputs(session_id="session")] == [
            "input"
        ]
        assert not await store.acquire_run(session_id="session", owner="other", lease_seconds=60)
    finally:
        await store.release_run(session_id="session", owner="held")

    await runtime.run(session_id="session")
    committed = await repository.read_history(session_id="session")
    assert [entry.index for entry in committed] == list(range(len(committed)))
    assert any(
        isinstance(entry.event, UserInputEvent) and entry.event.event_id == "input"
        for entry in committed
    )
    restored = Session.replay(entry.event for entry in committed)
    assert sum(entry.event.event_id == "input" for entry in committed) == 1
    assert restored.history == (await runtime.restore(session_id="session")).history
    assert restored.active_call is None and len(provider.requests) == 1
