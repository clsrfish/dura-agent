"""Standard 5-field cron expression parsing and timezone-aware next-fire calculation."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_MONTH_NAMES: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_DOW_NAMES: dict[str, int] = {
    "sun": 0,
    "mon": 1,
    "tue": 2,
    "wed": 3,
    "thu": 4,
    "fri": 5,
    "sat": 6,
}

_MAX_SEARCH_YEARS = 8


def _parse_atom(token: str, *, minimum: int, maximum: int, names: dict[str, int] | None) -> int:
    lowered = token.lower()
    if names is not None and lowered in names:
        return names[lowered]
    if not token.isdigit():
        raise ValueError(f"Invalid cron token: {token!r}")
    value = int(token)
    if value < minimum or value > maximum:
        raise ValueError(f"Cron value {value} out of range [{minimum}, {maximum}]")
    return value


def _parse_field(
    raw: str,
    *,
    minimum: int,
    maximum: int,
    names: dict[str, int] | None = None,
    wrap_seven_to_zero: bool = False,
) -> tuple[frozenset[int], bool]:
    if not raw or not raw.strip():
        raise ValueError("Cron field must be non-empty")
    is_wildcard = raw == "*"
    values: set[int] = set()
    for part in raw.split(","):
        if not part:
            raise ValueError(f"Empty item in cron field: {raw!r}")
        base, sep, step_text = part.partition("/")
        if sep:
            if not step_text.isdigit() or int(step_text) <= 0:
                raise ValueError(f"Invalid cron step in {part!r}")
            step = int(step_text)
        else:
            step = 1

        if base == "*":
            start, end = minimum, maximum
        elif "-" in base:
            left, _, right = base.partition("-")
            if not left or not right or "-" in right:
                raise ValueError(f"Invalid cron range in {part!r}")
            start = _parse_atom(left, minimum=minimum, maximum=maximum, names=names)
            end = _parse_atom(right, minimum=minimum, maximum=maximum, names=names)
            if wrap_seven_to_zero and end == 7:
                end = 7
            if start > end:
                raise ValueError(f"Cron range start {start} exceeds end {end} in {part!r}")
        else:
            start = _parse_atom(base, minimum=minimum, maximum=maximum, names=names)
            end = maximum if sep else start

        for candidate in range(start, end + 1, step):
            values.add(0 if (wrap_seven_to_zero and candidate == 7) else candidate)

    if not values:
        raise ValueError(f"Cron field matched no values: {raw!r}")
    return frozenset(values), is_wildcard


def _cron_weekday(dt: datetime) -> int:
    # Python weekday(): Monday=0..Sunday=6 -> Cron: Sunday=0..Saturday=6
    return (dt.weekday() + 1) % 7


@dataclass(frozen=True)
class CronSchedule:
    """Parsed 5-field cron schedule (minute hour day-of-month month day-of-week)."""

    expression: str
    timezone: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_wildcard: bool
    dow_wildcard: bool

    @classmethod
    def parse(cls, expression: str, *, timezone: str = "UTC") -> CronSchedule:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Cron expression must be a nonblank string")
        if not isinstance(timezone, str) or not timezone.strip():
            raise ValueError("Timezone must be a nonblank string")
        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as error:
            raise ValueError(f"Unknown timezone: {timezone!r}") from error

        fields = expression.strip().split()
        if len(fields) != 5:
            raise ValueError(
                "Cron expression must have exactly 5 fields (minute hour dom month dow), "
                f"got {len(fields)}"
            )
        minutes, _ = _parse_field(fields[0], minimum=0, maximum=59)
        hours, _ = _parse_field(fields[1], minimum=0, maximum=23)
        dom, dom_wildcard = _parse_field(fields[2], minimum=1, maximum=31)
        months, _ = _parse_field(fields[3], minimum=1, maximum=12, names=_MONTH_NAMES)
        dow, dow_wildcard = _parse_field(
            fields[4],
            minimum=0,
            maximum=7,
            names=_DOW_NAMES,
            wrap_seven_to_zero=True,
        )
        return cls(
            expression=" ".join(fields),
            timezone=timezone,
            minutes=minutes,
            hours=hours,
            days_of_month=dom,
            months=months,
            days_of_week=dow,
            dom_wildcard=dom_wildcard,
            dow_wildcard=dow_wildcard,
        )

    def _day_matches(self, candidate: datetime) -> bool:
        dom_ok = candidate.day in self.days_of_month
        dow_ok = _cron_weekday(candidate) in self.days_of_week
        if self.dom_wildcard and self.dow_wildcard:
            return True
        if self.dom_wildcard:
            return dow_ok
        if self.dow_wildcard:
            return dom_ok
        return dom_ok or dow_ok

    def next_fire_after(self, after: datetime) -> datetime:
        """Return the earliest UTC datetime strictly after ``after`` matching this schedule."""
        if after.tzinfo is None or after.utcoffset() is None:
            raise ValueError("Reference datetime must be timezone-aware")
        tz = ZoneInfo(self.timezone)
        after_utc = after.astimezone(UTC)
        local_start = after_utc.astimezone(tz)
        # Start searching at the next whole minute strictly after `after`.
        candidate = local_start.replace(second=0, microsecond=0) + timedelta(minutes=1)
        max_year = candidate.year + _MAX_SEARCH_YEARS

        sorted_months = sorted(self.months)
        sorted_hours = sorted(self.hours)
        sorted_minutes = sorted(self.minutes)

        while candidate.year <= max_year:
            if candidate.month not in self.months:
                next_months = [m for m in sorted_months if m > candidate.month]
                if next_months:
                    candidate = candidate.replace(
                        month=next_months[0], day=1, hour=0, minute=0, fold=0
                    )
                else:
                    candidate = candidate.replace(
                        year=candidate.year + 1,
                        month=sorted_months[0],
                        day=1,
                        hour=0,
                        minute=0,
                        fold=0,
                    )
                continue

            if not self._day_matches(candidate):
                days_in_month = calendar.monthrange(candidate.year, candidate.month)[1]
                if candidate.day < days_in_month:
                    candidate = candidate.replace(day=candidate.day + 1, hour=0, minute=0, fold=0)
                else:
                    if candidate.month == 12:
                        candidate = candidate.replace(
                            year=candidate.year + 1, month=1, day=1, hour=0, minute=0, fold=0
                        )
                    else:
                        candidate = candidate.replace(
                            month=candidate.month + 1, day=1, hour=0, minute=0, fold=0
                        )
                continue

            if candidate.hour not in self.hours:
                next_hours = [h for h in sorted_hours if h > candidate.hour]
                if next_hours:
                    candidate = candidate.replace(hour=next_hours[0], minute=0, fold=0)
                else:
                    next_day = candidate.replace(hour=0, minute=0, fold=0) + timedelta(days=1)
                    candidate = next_day.replace(hour=0, minute=0, fold=0)
                continue

            if candidate.minute not in self.minutes:
                next_minutes = [m for m in sorted_minutes if m > candidate.minute]
                if next_minutes:
                    candidate = candidate.replace(minute=next_minutes[0], fold=0)
                else:
                    next_hour = candidate.replace(minute=0, fold=0) + timedelta(hours=1)
                    candidate = next_hour.replace(minute=0, fold=0)
                continue

            # Guard against nonexistent DST spring-forward wall times and ensure > after_utc.
            candidate_utc = candidate.astimezone(UTC)
            roundtrip = candidate_utc.astimezone(tz)
            if (
                roundtrip.year == candidate.year
                and roundtrip.month == candidate.month
                and roundtrip.day == candidate.day
                and roundtrip.hour == candidate.hour
                and roundtrip.minute == candidate.minute
                and candidate_utc > after_utc
            ):
                return candidate_utc

            candidate = candidate + timedelta(minutes=1)

        raise ValueError(
            f"Cron expression {self.expression!r} has no fire time within {_MAX_SEARCH_YEARS} years"
        )
