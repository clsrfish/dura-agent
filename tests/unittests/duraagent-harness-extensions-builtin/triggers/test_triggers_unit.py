"""Unit tests for cron parsing, missed-fire policies, webhook signatures, and isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from duraagent.harness.extensions.builtin.triggers import (
    CronSchedule,
    SqliteTriggerStore,
    TriggerAlreadyExistsError,
    TriggerDefinition,
    TriggerFireRecord,
    TriggerNotFoundError,
    compute_due_slots,
    compute_webhook_signature,
    verify_webhook_signature,
)
from tests._support.spec import spec


def _utc(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


class TestCronSchedule:
    @spec(
        given="a weekday 15-minute cron",
        when="computing next fire",
        then="skip evenings/weekends",
    )
    def test_next_fire_every_15_minutes_and_step_ranges(self):
        sched = CronSchedule.parse("*/15 9-17 * * 1-5")
        # 2026-06-01 is a Monday.
        assert sched.next_fire_after(_utc(2026, 6, 1, 9, 0)) == _utc(2026, 6, 1, 9, 15)
        assert sched.next_fire_after(_utc(2026, 6, 1, 17, 45)) == _utc(2026, 6, 2, 9, 0)
        # Friday 17:45 skips weekend to Monday 09:00.
        assert sched.next_fire_after(_utc(2026, 6, 5, 17, 45)) == _utc(2026, 6, 8, 9, 0)

    @spec(
        given="named cron fields and DOM/DOW",
        when="computing next fire",
        then="apply OR rules",
    )
    def test_named_months_weekdays_and_dom_dow_or_semantics(self):
        # Standard cron: when both DOM and DOW are restricted, either matches.
        sched = CronSchedule.parse("0 8 15 jun mon")
        # 2026-06-01 is Monday (matches DOW) before 2026-06-15 (matches DOM).
        assert sched.next_fire_after(_utc(2026, 6, 1, 0, 0)) == _utc(2026, 6, 1, 8, 0)
        # Sunday can be 0 or 7 or sun.
        sun = CronSchedule.parse("30 10 * * 7")
        assert sun.next_fire_after(_utc(2026, 6, 6, 12, 0)) == _utc(2026, 6, 7, 10, 30)

    @spec(
        given="timezone and Feb 29 crons",
        when="computing next fire",
        then="align UTC/leap day",
    )
    def test_timezone_and_leap_day(self):
        # 09:00 Asia/Shanghai (UTC+8) == 01:00 UTC.
        shanghai = CronSchedule.parse("0 9 * * *", timezone="Asia/Shanghai")
        assert shanghai.next_fire_after(_utc(2026, 6, 1, 0, 30)) == _utc(2026, 6, 1, 1, 0)

        leap = CronSchedule.parse("0 0 29 2 *")
        assert leap.next_fire_after(_utc(2026, 1, 1, 0, 0)) == _utc(2028, 2, 29, 0, 0)

    @spec(
        given="invalid cron or timezone",
        when="parsing CronSchedule",
        then="raise ValueError",
    )
    @pytest.mark.parametrize(
        ("expr", "tz"),
        [
            ("", "UTC"),
            ("* * * *", "UTC"),
            ("60 * * * *", "UTC"),
            ("* * * * */0", "UTC"),
            ("10-5 * * * *", "UTC"),
            ("* * * * *", "Invalid/Timezone"),
        ],
    )
    def test_invalid_cron_or_timezone_rejected(self, expr: str, tz: str):
        with pytest.raises(ValueError):
            CronSchedule.parse(expr, timezone=tz)


class TestMisfirePolicies:
    def _interval_trigger(self, policy: str, next_fire_at: datetime) -> TriggerDefinition:
        now = _utc(2026, 6, 1, 0, 0)
        return TriggerDefinition(
            trigger_id="t1",
            namespace="ns1",
            session_id="s1",
            kind="interval",
            name="heartbeat",
            status="active",
            event_name="heartbeat",
            interval_seconds=60.0,
            misfire_policy=policy,  # type: ignore[arg-type]
            next_fire_at=next_fire_at,
            created_at=now,
            updated_at=now,
        )

    @spec(
        given="overdue interval triggers",
        when="computing due slots",
        then="honor misfire policy",
    )
    def test_interval_skip_fire_once_and_catch_up(self):
        due = _utc(2026, 6, 1, 10, 0)
        now = _utc(2026, 6, 1, 10, 4, 30)  # 4.5 minutes late -> 5 due slots (10:00..10:04)

        slots_skip, nxt_skip, status_skip = compute_due_slots(
            self._interval_trigger("skip", due), now=now, misfire_grace_seconds=60.0
        )
        assert slots_skip == ()
        assert nxt_skip == _utc(2026, 6, 1, 10, 5)
        assert status_skip == "active"

        slots_once, nxt_once, _ = compute_due_slots(
            self._interval_trigger("fire_once", due), now=now, misfire_grace_seconds=60.0
        )
        assert slots_once == (_utc(2026, 6, 1, 10, 4),)
        assert nxt_once == _utc(2026, 6, 1, 10, 5)

        slots_catch, nxt_catch, _ = compute_due_slots(
            self._interval_trigger("catch_up", due),
            now=now,
            max_catch_up_fires=3,
            misfire_grace_seconds=60.0,
        )
        assert slots_catch == (
            _utc(2026, 6, 1, 10, 0),
            _utc(2026, 6, 1, 10, 1),
            _utc(2026, 6, 1, 10, 2),
        )
        assert nxt_catch == _utc(2026, 6, 1, 10, 5)

    @spec(
        given="a due one-shot trigger",
        when="computing due slots",
        then="emit once and complete",
    )
    def test_once_trigger_completes_after_due(self):
        due = _utc(2026, 6, 1, 10, 0)
        trigger = TriggerDefinition(
            trigger_id="once1",
            namespace="ns1",
            session_id="s1",
            kind="once",
            name="reminder",
            status="active",
            event_name="reminder",
            run_at=due,
            next_fire_at=due,
            created_at=due - timedelta(minutes=5),
            updated_at=due - timedelta(minutes=5),
        )
        slots, nxt, status = compute_due_slots(trigger, now=due + timedelta(seconds=5))
        assert slots == (due,)
        assert nxt is None
        assert status == "completed"


class TestWebhookSignatures:
    @spec(
        given="HMAC-SHA256 webhook signatures",
        when="verified",
        then="accept valid and reject bad",
    )
    def test_hmac_sha256_verification_and_rejection(self):
        body = b'{"event":"deploy","env":"prod"}'
        secret = "whsec_super_secret_key_123"
        sig = compute_webhook_signature(secret, body)
        assert sig.startswith("sha256=")

        # Prefixed and bare hex, case-insensitive header name.
        assert verify_webhook_signature(
            secret=secret, payload=body, headers={"x-duraagent-signature": sig}
        )
        assert verify_webhook_signature(
            secret=secret,
            payload=body,
            headers={"X-Hub-Signature-256": sig.removeprefix("sha256=")},
            signature_header="X-Hub-Signature-256",
        )

        # Wrong secret, tampered body, missing header all fail.
        assert not verify_webhook_signature(
            secret="wrong-secret", payload=body, headers={"X-DuraAgent-Signature": sig}
        )
        assert not verify_webhook_signature(
            secret=secret, payload=body + b" ", headers={"X-DuraAgent-Signature": sig}
        )
        assert not verify_webhook_signature(secret=secret, payload=body, headers={})


class TestNamespaceIsolation:
    @spec(
        given="identical IDs in two namespaces",
        when="managing triggers",
        then="isolate them",
    )
    def test_two_namespaces_cannot_read_modify_or_collide_on_triggers_or_fires(self):
        store = SqliteTriggerStore(":memory:")
        store.initialize()
        try:
            now = _utc(2026, 6, 1, 12, 0)
            t_a = TriggerDefinition(
                trigger_id="shared-id",
                namespace="tenant-a",
                session_id="s-a",
                kind="interval",
                name="a-job",
                status="active",
                event_name="tick",
                interval_seconds=30.0,
                next_fire_at=now,
                created_at=now,
                updated_at=now,
            )
            t_b = TriggerDefinition(
                trigger_id="shared-id",
                namespace="tenant-b",
                session_id="s-b",
                kind="interval",
                name="b-job",
                status="active",
                event_name="tick",
                interval_seconds=60.0,
                next_fire_at=now,
                created_at=now,
                updated_at=now,
            )
            store.create_trigger(t_a)
            store.create_trigger(t_b)
            with pytest.raises(TriggerAlreadyExistsError):
                store.create_trigger(t_a)

            assert [t.session_id for t in store.list_triggers(namespace="tenant-a")] == ["s-a"]
            assert [t.session_id for t in store.list_triggers(namespace="tenant-b")] == ["s-b"]
            assert store.list_triggers(namespace="tenant-c") == ()
            with pytest.raises(TriggerNotFoundError):
                store.get_trigger(namespace="tenant-c", trigger_id="shared-id")

            # Deleting in tenant-a does not affect tenant-b.
            assert store.delete_trigger(namespace="tenant-a", trigger_id="shared-id") is True
            remaining = store.get_trigger(namespace="tenant-b", trigger_id="shared-id")
            assert remaining.session_id == "s-b"

            # Same idempotency key in two different namespaces is isolated.
            fire_a = TriggerFireRecord(
                fire_id="f-a",
                trigger_id="shared-id",
                namespace="tenant-a",
                session_id="s-a",
                idempotency_key="same-key",
                event_id="evt-a",
                source="scheduler",
                event_name="tick",
                fired_at=now,
            )
            fire_b = TriggerFireRecord(
                fire_id="f-b",
                trigger_id="shared-id",
                namespace="tenant-b",
                session_id="s-b",
                idempotency_key="same-key",
                event_id="evt-b",
                source="scheduler",
                event_name="tick",
                fired_at=now,
            )
            claimed_a, _ = store.try_claim_fire(fire_a)
            claimed_b, _ = store.try_claim_fire(fire_b)
            claimed_a_dup, existing_a = store.try_claim_fire(fire_a)
            assert claimed_a is True
            assert claimed_b is True
            assert claimed_a_dup is False
            assert existing_a.event_id == "evt-a"
        finally:
            store.close()
