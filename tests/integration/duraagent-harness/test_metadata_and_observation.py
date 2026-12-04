"""Integration contract tests for durable Session metadata updates and Runtime observation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelToolCall,
    SessionChoices,
    SessionMetadataUpdatedEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ToolContext,
    ToolDefinition,
)
from duraagent.harness.runtime import (
    ModelResponse,
    RuntimeNotification,
    SessionNotFoundError,
    create_runtime,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider

pytestmark = pytest.mark.contract


def _response(
    content: str = "done", *, tool_calls: tuple[ModelToolCall, ...] = ()
) -> ModelResponse:
    return ModelResponse(
        session_id="template",
        call_id="template",
        content=content,
        tool_calls=tool_calls,
    )


async def _eventually(read, predicate):
    async with asyncio.timeout(10):
        while True:
            value = await read()
            if predicate(value):
                return value
            await asyncio.sleep(0.01)


@pytest.mark.requirement("SES-007", "EXT-006")
async def test_update_session_metadata_is_durable_idempotent_and_does_not_wake_execution(
    make_runtime, storage_clock
):
    """Given a Session, when metadata is updated, then persist durably without waking execution."""
    observed_events = []

    async def observe_commit(entry, call_next):
        observed_events.append(entry.event)
        return await call_next(entry)

    observer_ext = Extension(
        id="test.observer",
        version="1",
        event_commit=(observe_commit,),
        bind_to_session=False,
    )
    provider = MockModelProvider([])
    runtime, store = await make_runtime(provider, extensions=(observer_ext,))

    with pytest.raises(SessionNotFoundError):
        await runtime.update_session_metadata("missing", {"k": "v"})

    await runtime.create_session(session_id="s1", metadata={"a": 1, "b": "old"})
    storage_clock.current = storage_clock.current + timedelta(seconds=5)

    updated = await runtime.update_session_metadata(
        "s1",
        {"b": "new", "c": {"nested": True}},
        event_id="meta-1",
    )
    assert updated.metadata == {"a": 1, "b": "new", "c": {"nested": True}}
    assert await store.pending_inputs(session_id="s1") == ()
    assert await store.pending_sessions() == ()

    # Idempotent replay with the same event_id and payload
    replayed = await runtime.update_session_metadata(
        "s1",
        {"b": "new", "c": {"nested": True}},
        event_id="meta-1",
    )
    assert replayed.version == updated.version
    assert replayed.metadata == updated.metadata

    # Conflicting payload for an existing event_id is rejected
    with pytest.raises(ValueError):
        await runtime.update_session_metadata("s1", {"b": "conflict"}, event_id="meta-1")

    # Key deletion via None
    removed = await runtime.update_session_metadata("s1", {"a": None})
    assert removed.metadata == {"b": "new", "c": {"nested": True}}

    # Persists across a fresh Runtime instance
    restarted = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
    )
    restored = await restarted.inspect(session_id="s1")
    assert restored.metadata == {"b": "new", "c": {"nested": True}}
    assert sum(isinstance(e, SessionMetadataUpdatedEvent) for e in restored.history) == 2
    assert sum(isinstance(e, SessionMetadataUpdatedEvent) for e in observed_events) == 2


@pytest.mark.requirement("SES-007")
async def test_session_mode_is_validated_at_creation_and_immutable_afterward(make_runtime):
    """Given a Session, mode is validated at creation and cannot change via metadata updates."""
    runtime, _ = await make_runtime(MockModelProvider([]))

    for bad_mode in (None, "", "headless", 123, True):
        with pytest.raises(ValueError, match="Session mode"):
            await runtime.create_session(session_id="bad-create", metadata={"mode": bad_mode})

    # Implicit default mode is "foreground".
    await runtime.create_session(session_id="implicit-fg", metadata={"title": "Default"})
    assert (
        await runtime.update_session_metadata("implicit-fg", {"title": "Renamed"})
    ).metadata == {"title": "Renamed"}
    assert (
        await runtime.update_session_metadata("implicit-fg", {"mode": "foreground"})
    ).metadata == {"title": "Renamed", "mode": "foreground"}
    with pytest.raises(ValueError, match="immutable"):
        await runtime.update_session_metadata("implicit-fg", {"mode": "background"})

    # Explicit "background" mode is immutable and cannot be cleared or flipped.
    await runtime.create_session(session_id="explicit-bg", metadata={"mode": "background"})
    assert (
        await runtime.update_session_metadata(
            "explicit-bg", {"mode": "background", "title": "Worker"}
        )
    ).metadata == {"mode": "background", "title": "Worker"}
    with pytest.raises(ValueError, match="immutable"):
        await runtime.update_session_metadata("explicit-bg", {"mode": "foreground"})
    for bad_mode in (None, "", "other", 42, False):
        with pytest.raises(ValueError, match="Session mode"):
            await runtime.update_session_metadata("explicit-bg", {"mode": bad_mode})
    assert (await runtime.inspect(session_id="explicit-bg")).metadata == {
        "mode": "background",
        "title": "Worker",
    }


@pytest.mark.requirement("SES-007", "RUN-015")
async def test_concurrent_metadata_update_and_tool_runtime_handle_during_active_run(make_runtime):
    """Given an active tool execution, when metadata is updated concurrently, then both succeed."""
    started = asyncio.Event()
    proceed = asyncio.Event()
    observed_summaries = []

    @dataclass(frozen=True)
    class NoArgs:
        pass

    async def blocking_tool(_args: NoArgs, context: ToolContext):
        assert context.runtime is not None
        started.set()
        await proceed.wait()
        await context.runtime.update_session_metadata(
            context.session_id,
            {"from_tool": True},
        )
        observed_summaries.append(
            await context.runtime.summarize_session(session_id=context.session_id)
        )
        return {"ok": True}

    tool_ext = Extension(
        id="test.blocking",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="block"),
                arguments_type=NoArgs,
                handler=blocking_tool,
            ),
        ),
    )
    provider = MockModelProvider(
        [
            _response(
                "",
                tool_calls=(ModelToolCall(tool_call_id="tc1", name="block", arguments={}),),
            ),
            _response("finished"),
        ]
    )
    runtime, _store = await make_runtime(provider, extensions=(tool_ext,))
    await runtime.create_session(session_id="s1", metadata={"initial": 1})
    await runtime.start(idle_retention=60)
    try:
        await runtime.submit_message(session_id="s1", content="run tool")
        await asyncio.wait_for(started.wait(), timeout=5)

        running_summary = await runtime.summarize_session(session_id="s1")
        assert running_summary.execution_state == "running"
        assert running_summary.activation_state == "active"

        await runtime.update_session_metadata("s1", {"concurrent": "yes"})
        proceed.set()

        await _eventually(
            lambda: runtime.summarize_session(session_id="s1"),
            lambda summary: summary.execution_state == "idle",
        )
        final_session = await runtime.inspect(session_id="s1")
        assert final_session.metadata == {"initial": 1, "concurrent": "yes", "from_tool": True}
        assert len(observed_summaries) == 1
        assert observed_summaries[0].execution_state == "running"
        assert observed_summaries[0].metadata["from_tool"] is True
    finally:
        await runtime.close()


@pytest.mark.requirement("RUN-015", "RUN-009")
async def test_session_summaries_and_live_runtime_notifications(
    make_runtime, external_tool, storage_clock
):
    """Given multiple Sessions, when states evolve, then summaries and notifications stay exact."""
    provider = MockModelProvider(
        [
            _response(
                "",
                tool_calls=(ModelToolCall(tool_call_id="ext-1", name="external", arguments={}),),
            ),
            _response("completed"),
        ]
    )
    runtime, store = await make_runtime(provider, extensions=(external_tool,))

    notifications: list[RuntimeNotification] = []

    def failing_subscriber(_notification: RuntimeNotification) -> None:
        raise RuntimeError("broken observer must not break runtime")

    unsub_bad = runtime.subscribe_runtime(failing_subscriber)
    unsub_ok = runtime.subscribe_runtime(notifications.append)

    try:
        with pytest.raises(SessionNotFoundError):
            await runtime.summarize_session(session_id="nope")

        t0 = storage_clock.current
        await runtime.create_session(session_id="b-session", metadata={"role": "worker"})
        storage_clock.current = t0 + timedelta(seconds=10)
        await runtime.create_session(session_id="a-session", metadata={"role": "idle"})
        storage_clock.current = t0 + timedelta(seconds=20)
        await runtime.update_session_metadata("b-session", {"stage": "ready"})

        await runtime.start(idle_retention=60)
        try:
            await runtime.submit_message(session_id="b-session", content="trigger external")

            # Wait until b-session pauses on the external tool call
            waiting_summary = await _eventually(
                lambda: runtime.summarize_session(session_id="b-session"),
                lambda s: s.execution_state == "waiting" and s.waiting_call_count == 1,
            )
            assert waiting_summary.model == MOCK_MODEL.name
            assert waiting_summary.metadata == {"role": "worker", "stage": "ready"}
            assert waiting_summary.created_at == t0
            assert waiting_summary.updated_at >= t0 + timedelta(seconds=20)

            # list_session_summaries returns all sessions in ascending order via one snapshot read
            summaries = await runtime.list_session_summaries()
            assert [s.session_id for s in summaries] == ["a-session", "b-session"]
            assert summaries[0].execution_state == "idle"
            assert summaries[0].waiting_call_count == 0
            assert summaries[1].execution_state == "waiting"
            assert summaries[1].waiting_call_count == 1

            # Complete the external tool call and wait for idle
            session_b = await runtime.inspect(session_id="b-session")
            ext_call_id = next(
                call_id for call_id, call in session_b.calls.items() if not call.finished
            )
            await runtime.submit_tool_result(
                session_id="b-session",
                call_id=ext_call_id,
                result={"approved": True},
            )
            done_summary = await _eventually(
                lambda: runtime.summarize_session(session_id="b-session"),
                lambda s: s.execution_state == "idle" and s.waiting_call_count == 0,
            )
            assert done_summary.pending_input_count == 0
        finally:
            await runtime.close()
    finally:
        unsub_bad()
        unsub_ok()

    # Verify notification kinds and that notifications were never persisted to history
    kinds = [(n.kind, n.session_id) for n in notifications]
    assert ("session_created", "b-session") in kinds
    assert ("session_created", "a-session") in kinds
    assert ("session_metadata_updated", "b-session") in kinds
    b_states = [
        n.summary.execution_state
        for n in notifications
        if n.kind == "session_state_changed" and n.session_id == "b-session"
    ]
    assert "running" in b_states
    assert "waiting" in b_states
    assert b_states[-1] == "idle"

    snapshot = await store.read_snapshot(session_id="b-session")
    assert all(type(entry.event).__name__ != "RuntimeNotification" for entry in snapshot.history)


@pytest.mark.requirement("RUN-015")
async def test_session_summary_wake_source_and_attention_attribution(make_runtime, external_tool):
    """Given user, external, subagent, and waiting states, summary attributes wake and attention."""
    provider = MockModelProvider(
        [
            _response("from user"),
            _response(
                "",
                tool_calls=(ModelToolCall(tool_call_id="ext-1", name="external", arguments={}),),
            ),
            _response("from external"),
            _response("from subagent"),
            _response(
                "",
                tool_calls=(ModelToolCall(tool_call_id="ext-2", name="external", arguments={}),),
            ),
            _response("done within single operation"),
        ]
    )
    runtime, _store = await make_runtime(provider, extensions=(external_tool,))
    await runtime.create_session(session_id="s1")

    initial = await runtime.summarize_session(session_id="s1")
    assert initial.last_wake_source is None
    assert initial.needs_attention is False

    await runtime.start(idle_retention=60)
    try:
        # 1. User wake-up
        await runtime.submit_message(session_id="s1", content="hello")
        after_user = await _eventually(
            lambda: runtime.summarize_session(session_id="s1"),
            lambda s: s.execution_state == "idle" and s.last_wake_source == "user",
        )
        assert after_user.needs_attention is False

        # 2. External event wake-up pausing on external tool -> needs_attention=True
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s1",
                source="email",
                name="received",
                value={"id": 1},
            )
        )
        waiting = await _eventually(
            lambda: runtime.summarize_session(session_id="s1"),
            lambda s: s.execution_state == "waiting" and s.waiting_call_count == 1,
        )
        assert waiting.last_wake_source == "external:email/received"
        assert waiting.needs_attention is True

        # Submitting receipt clears needs_attention and settles to idle
        session = await runtime.inspect(session_id="s1")
        ext_call_id = next(cid for cid, call in session.calls.items() if not call.finished)
        await runtime.submit_tool_result(session_id="s1", call_id=ext_call_id, result={"ok": True})
        after_ext = await _eventually(
            lambda: runtime.summarize_session(session_id="s1"),
            lambda s: s.execution_state == "idle" and s.waiting_call_count == 0,
        )
        assert after_ext.last_wake_source == "external:email/received"
        assert after_ext.needs_attention is False

        # 3. Subagent event wake-up -> last_wake_source == "subagent"
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s1",
                source="builtin.subagents",
                name="subagent.completed",
                value={"child_session_id": "child-1", "status": "completed"},
            )
        )
        after_subagent = await _eventually(
            lambda: runtime.summarize_session(session_id="s1"),
            lambda s: s.execution_state == "idle" and s.last_wake_source == "subagent",
        )
        assert after_subagent.needs_attention is False

        # 4. Turn limit pause -> needs_attention=True even after metadata update
        await runtime.create_session(
            session_id="s-limit",
            config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        )
        await runtime.submit_message(session_id="s-limit", content="hit limit")
        paused = await _eventually(
            lambda: runtime.summarize_session(session_id="s-limit"),
            lambda s: s.execution_state == "waiting" and s.needs_attention,
        )
        assert paused.last_wake_source == "user"
        await runtime.update_session_metadata("s-limit", {"note": "still paused"})
        still_paused = await runtime.summarize_session(session_id="s-limit")
        assert still_paused.needs_attention is True

        # 5. Finishing cleanly at max_operations_per_run=1 stays idle (needs_attention=False)
        await runtime.create_session(
            session_id="s-exact-limit",
            config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        )
        await runtime.submit_message(session_id="s-exact-limit", content="finish in one op")
        exact_done = await _eventually(
            lambda: runtime.summarize_session(session_id="s-exact-limit"),
            lambda s: s.execution_state == "idle" and s.last_wake_source == "user",
        )
        assert exact_done.needs_attention is False
    finally:
        await runtime.close()


@pytest.mark.requirement("SES-007", "RUN-015")
async def test_session_lifecycle_rename_archive_search_and_auto_title_hook(make_runtime):
    """Given Runtime lifecycle methods and title_generator hook, persist and filter cleanly."""

    async def custom_title(_session, event: UserInputEvent) -> str | None:
        return f"Hook: {event.content[:16]}"

    title_ext = Extension(
        id="test.title_gen",
        version="1",
        title_generator=custom_title,
        bind_to_session=False,
    )
    provider = MockModelProvider([])
    runtime, store = await make_runtime(provider, extensions=(title_ext,))

    await runtime.create_session(session_id="alpha")
    await runtime.create_session(session_id="beta", metadata={"title": "Manual Title"})

    # Auto-title invokes extension hook on untitled session and skips already-titled sessions
    alpha_admission = await runtime.submit_message(
        session_id="alpha", content="Investigate billing lag"
    )
    assert isinstance(alpha_admission.item, UserInputEvent)
    await runtime.maybe_auto_title(session_id="alpha", event=alpha_admission.item)
    assert (await runtime.inspect(session_id="alpha")).metadata["title"] == "Hook: Investigate bill"

    beta_admission = await runtime.submit_message(session_id="beta", content="Should not overwrite")
    assert isinstance(beta_admission.item, UserInputEvent)
    await runtime.maybe_auto_title(session_id="beta", event=beta_admission.item)
    assert (await runtime.inspect(session_id="beta")).metadata["title"] == "Manual Title"

    # Explicit rename updates metadata without losing history
    renamed = await runtime.rename_session(session_id="alpha", title="Billing Investigation")
    assert renamed.metadata["title"] == "Billing Investigation"

    # Archive excludes from include_archived=False while remaining durably stored
    archived = await runtime.archive_session(session_id="alpha")
    assert archived.metadata["archived"] is True
    assert isinstance(archived.metadata["archived_at"], str)

    active_only = await runtime.list_session_summaries(include_archived=False)
    assert [s.session_id for s in active_only] == ["beta"]

    with_archived = await runtime.list_session_summaries(include_archived=True)
    assert [s.session_id for s in with_archived] == ["alpha", "beta"]

    # Query filters by title and session ID
    by_title = await runtime.list_session_summaries(include_archived=True, query="billing")
    assert [s.session_id for s in by_title] == ["alpha"]
    by_id = await runtime.list_session_summaries(include_archived=False, query="BET")
    assert [s.session_id for s in by_id] == ["beta"]

    # Unarchive restores to active list and persists across Runtime restart
    restored_session = await runtime.unarchive_session(session_id="alpha")
    assert "archived" not in restored_session.metadata
    assert "archived_at" not in restored_session.metadata

    restarted = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
    )
    after_restart = await restarted.list_session_summaries(include_archived=False)
    assert [s.session_id for s in after_restart] == ["alpha", "beta"]
    assert after_restart[0].metadata["title"] == "Billing Investigation"

