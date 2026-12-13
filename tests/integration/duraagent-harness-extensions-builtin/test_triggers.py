"""Durable Trigger extension persistence, deduplication, and Session wake-up.

Covers SQLite restart recovery, webhook verification, and idempotent scheduling.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from duraagent.harness.domain import ExternalInputEvent, ModelResultEvent, SessionChoices
from duraagent.harness.extensions.builtin.triggers import (
    SqliteTriggerStore,
    TriggerEngine,
    TriggersConfig,
    WebhookSignatureError,
    compute_webhook_signature,
    triggers,
)
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.spec import spec


def _reply(text: str) -> ModelResponse:
    return ModelResponse(session_id="mock", call_id="mock", content=text)


class _MutableClock:
    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


@spec(
    given="persisted cron and interval triggers",
    when="the process and Runtime restart",
    then="reload triggers and wake target Sessions with ExternalInputEvent(source='scheduler')",
)
async def test_cron_and_interval_triggers_survive_restart_and_wake_session(tmp_path):
    clock = _MutableClock(datetime(2026, 6, 1, 9, 0, tzinfo=UTC))
    triggers_db = tmp_path / "triggers.db"

    # --- Process 1: create Session and register cron + interval triggers ---
    store1 = SqliteStore(location=tmp_path / "runtime", now=clock)
    await store1.initialize()
    provider1 = MockModelProvider([_reply("Scheduled ack 1"), _reply("Scheduled ack 2")])
    engine1 = TriggerEngine(
        store=SqliteTriggerStore(triggers_db),
        namespace="workspace-alpha",
        now=clock,
        poll_interval_seconds=3600.0,
    )
    runtime1 = create_runtime(
        store=store1,
        tool_executions=store1,
        extensions=(
            provider1.extension(),
            triggers(
                TriggersConfig(db_path=str(triggers_db), namespace="workspace-alpha"),
                engine=engine1,
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime1:
        await runtime1.create_session(session_id="sched-session")
        cron_tr = engine1.register_trigger(
            session_id="sched-session",
            kind="cron",
            name="five-min-check",
            cron="*/5 * * * *",
            event_name="cron_tick",
            payload={"check": "inbox"},
        )
        interval_tr = engine1.register_trigger(
            session_id="sched-session",
            kind="interval",
            name="heartbeat",
            interval_seconds=60.0,
            event_name="interval_tick",
            payload={"kind": "ping"},
        )
        assert cron_tr["next_fire_at"] == "2026-06-01T09:05:00+00:00"
        assert interval_tr["next_fire_at"] == "2026-06-01T09:01:00+00:00"

    # --- Process 2 (simulated restart): advance clock to 09:05:05 and start fresh Runtime ---
    clock.advance(minutes=5, seconds=5)
    store2 = SqliteStore(location=tmp_path / "runtime", now=clock)
    await store2.initialize()
    provider2 = MockModelProvider([_reply("Handled recovered schedule")])
    engine2 = TriggerEngine(
        store=SqliteTriggerStore(triggers_db),
        namespace="workspace-alpha",
        now=clock,
        poll_interval_seconds=3600.0,
    )
    runtime2 = create_runtime(
        store=store2,
        tool_executions=store2,
        extensions=(
            provider2.extension(),
            triggers(
                TriggersConfig(db_path=str(triggers_db), namespace="workspace-alpha"),
                engine=engine2,
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime2:
        # Both persisted triggers are visible after restart.
        recovered = engine2.list_triggers()
        recovered_names: set[str] = set()
        for item in recovered:
            name = item["name"]
            assert isinstance(name, str)
            recovered_names.add(name)
        assert recovered_names == {"five-min-check", "heartbeat"}

        deliveries = await engine2.tick()
        assert len(deliveries) == 2
        assert all(d.created and not d.deduplicated and d.source == "scheduler" for d in deliveries)

        # Wait for the Session to consume both ExternalInputEvents and complete its turn.
        await runtime2.run(session_id="sched-session")
        session = await runtime2.inspect(session_id="sched-session")
        ext_events = [e for e in session.history if isinstance(e, ExternalInputEvent)]
        assert len(ext_events) == 2
        assert {e.source for e in ext_events} == {"scheduler"}
        assert {e.name for e in ext_events} == {"cron_tick", "interval_tick"}
        assert any(isinstance(e, ModelResultEvent) for e in session.history)


@spec(
    given="duplicate scheduled or webhook trigger deliveries sharing an idempotency key",
    when="delivered",
    then="deduplicate them without double-waking the target Session",
)
async def test_duplicate_trigger_deliveries_are_deduplicated_without_double_waking(tmp_path):
    clock = _MutableClock(datetime(2026, 6, 1, 12, 0, tzinfo=UTC))
    store = SqliteStore(location=tmp_path / "runtime", now=clock)
    await store.initialize()
    provider = MockModelProvider([_reply("Webhook handled once")])
    engine = TriggerEngine(
        store=SqliteTriggerStore(tmp_path / "triggers.db"),
        namespace="ns-dedup",
        now=clock,
        poll_interval_seconds=3600.0,
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            triggers(
                TriggersConfig(db_path=str(tmp_path / "triggers.db"), namespace="ns-dedup"),
                engine=engine,
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime:
        await runtime.create_session(session_id="hook-session")
        secret = "whsec_integration_secret_456"
        created = engine.register_trigger(
            session_id="hook-session",
            kind="webhook",
            name="github-push",
            event_name="push",
            webhook_secret=secret,
        )
        trigger_id = str(created["trigger_id"])
        raw_body = b'{"ref":"refs/heads/main","commits":2}'
        sig = compute_webhook_signature(secret, raw_body)

        # Invalid signature is rejected before touching the Session.
        with pytest.raises(WebhookSignatureError):
            await engine.deliver_webhook(
                trigger_id=trigger_id,
                raw_body=raw_body,
                headers={"X-DuraAgent-Signature": "sha256=deadbeef"},
            )

        # First valid delivery succeeds; duplicate with same X-Idempotency-Key deduplicates.
        first = await engine.deliver_webhook(
            trigger_id=trigger_id,
            raw_body=raw_body,
            headers={"X-DuraAgent-Signature": sig, "X-Idempotency-Key": "delivery-001"},
        )
        second = await engine.deliver_webhook(
            trigger_id=trigger_id,
            raw_body=raw_body,
            headers={"X-DuraAgent-Signature": sig, "X-Idempotency-Key": "delivery-001"},
        )
        assert first["created"] is True
        assert first["deduplicated"] is False
        assert second["created"] is False
        assert second["deduplicated"] is True
        assert second["event_id"] == first["event_id"]

        await runtime.run(session_id="hook-session")
        session = await runtime.inspect(session_id="hook-session")
        ext_events = [e for e in session.history if isinstance(e, ExternalInputEvent)]
        assert len(ext_events) == 1
        assert ext_events[0].source == "webhook"
        assert ext_events[0].name == "push"
        assert isinstance(ext_events[0].value, dict)
        assert ext_events[0].value["payload"] == {"ref": "refs/heads/main", "commits": 2}
