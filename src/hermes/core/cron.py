"""Scheduled jobs: durable records, receipts, and the schedule grammar (M7).

`cronjob_manage` (tools layer) writes jobs; `agent/scheduler.py` fires them; `session/sqlite.py`
persists them. The vocabulary lives in `core/` for the same reason `ProcessReceipt` does: the tool
layer may not import `session/` (AGENTS.md Rule 3).

Two schedule forms, both stored as text:

* `every:<n><s|m|h|d>` — a fixed interval from the previous fire.
* a standard five-field cron expression — `minute hour day-of-month month day-of-week`, with `*`,
  lists, ranges, and `/step`. Sunday is 0 (7 is accepted as Sunday).

A bad expression is an expected user error, so parsing returns `Result`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from hermes.core.result import Err, Ok, Result

__all__ = [
    "CronFireResult",
    "CronJob",
    "CronProblem",
    "CronReceipt",
    "CronSchedule",
    "CronStore",
]

INTERVAL_RE = re.compile(r"^every:(\d+)([smhd])$")
ALIASES = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
}
MAX_LOOKAHEAD = timedelta(days=366 * 4)
UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


@dataclass(frozen=True, slots=True)
class CronJob:
    """One durable schedule. `session_id` is the session that created it."""

    job_id: str
    session_id: str
    name: str
    schedule: str
    prompt: str
    created_at: datetime
    next_run_at: datetime
    enabled: bool = True
    last_run_at: datetime | None = None
    last_receipt_id: str | None = None


@dataclass(frozen=True, slots=True)
class CronReceipt:
    """One fire attempt, recorded before the job runs and finished afterwards."""

    receipt_id: str
    job_id: str
    session_id: str
    fired_at: datetime
    finished_at: datetime | None = None
    child_session_id: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CronFireResult:
    """What the fire callback reports back to the scheduler."""

    child_session_id: str | None = None
    error: str | None = None


class CronStore(Protocol):
    async def save_job(self, job: CronJob) -> None: ...
    async def get_job(self, job_id: str) -> CronJob | None: ...
    async def list_jobs(self, *, session_id: str | None = None) -> tuple[CronJob, ...]: ...
    async def delete_job(self, job_id: str) -> bool: ...
    async def due_jobs(self, now: datetime) -> tuple[CronJob, ...]: ...
    async def record_receipt(self, receipt: CronReceipt) -> None: ...
    async def finish_receipt(
        self,
        receipt_id: str,
        *,
        finished_at: datetime,
        child_session_id: str | None,
        error: str | None,
    ) -> None: ...
    async def list_receipts(self, job_id: str, *, limit: int = 10) -> tuple[CronReceipt, ...]: ...


@dataclass(frozen=True, slots=True)
class CronProblem:
    message: str


@dataclass(frozen=True, slots=True)
class CronSchedule:
    expression: str
    minutes: frozenset[int] = frozenset()
    hours: frozenset[int] = frozenset()
    days: frozenset[int] = frozenset()
    months: frozenset[int] = frozenset()
    weekdays: frozenset[int] = frozenset()
    interval: timedelta | None = None

    @classmethod
    def parse(cls, expression: str) -> Result[CronSchedule, CronProblem]:
        text = expression.strip()
        if not text:
            return Err(CronProblem("schedule must not be empty"))
        interval = INTERVAL_RE.match(text)
        if interval is not None:
            amount = int(interval.group(1))
            if amount <= 0:
                return Err(CronProblem("interval must be greater than zero"))
            return Ok(
                cls(
                    expression=text,
                    interval=timedelta(**{UNITS[interval.group(2)]: amount}),
                )
            )

        text = ALIASES.get(text, text)
        fields = text.split()
        if len(fields) != 5:
            return Err(
                CronProblem(
                    "schedule must be 'every:<n><s|m|h|d>' or five cron fields "
                    "(minute hour day-of-month month day-of-week)"
                )
            )
        minutes = _field(fields[0], 0, 59, "minute")
        if isinstance(minutes, Err):
            return minutes
        hours = _field(fields[1], 0, 23, "hour")
        if isinstance(hours, Err):
            return hours
        days = _field(fields[2], 1, 31, "day-of-month")
        if isinstance(days, Err):
            return days
        months = _field(fields[3], 1, 12, "month")
        if isinstance(months, Err):
            return months
        weekdays = _field(fields[4], 0, 7, "day-of-week")
        if isinstance(weekdays, Err):
            return weekdays
        return Ok(
            cls(
                expression=text,
                minutes=minutes.value,
                hours=hours.value,
                days=days.value,
                months=months.value,
                weekdays=frozenset(0 if day == 7 else day for day in weekdays.value),
            )
        )

    def next_after(self, after: datetime) -> datetime | None:
        """The first matching minute strictly after `after`, or `None` within four years."""
        if self.interval is not None:
            return after + self.interval
        candidate = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        limit = candidate + MAX_LOOKAHEAD
        while candidate < limit:
            if self._matches(candidate):
                return candidate
            candidate += timedelta(minutes=1)
        return None

    def _matches(self, moment: datetime) -> bool:
        if moment.month not in self.months:
            return False
        if moment.hour not in self.hours or moment.minute not in self.minutes:
            return False
        day_matches = moment.day in self.days
        weekday_matches = ((moment.weekday() + 1) % 7) in self.weekdays
        if self.days != frozenset(range(1, 32)) and self.weekdays != frozenset(range(0, 7)):
            return day_matches or weekday_matches
        return day_matches and weekday_matches


def _field(text: str, low: int, high: int, name: str) -> Result[frozenset[int], CronProblem]:
    values: set[int] = set()
    for part in text.split(","):
        item = part.strip()
        if not item:
            return Err(CronProblem(f"{name} has an empty list item"))
        base, step = item, 1
        if "/" in item:
            base, raw_step = item.split("/", 1)
            if not raw_step.isdigit() or int(raw_step) <= 0:
                return Err(CronProblem(f"{name} step must be a positive integer"))
            step = int(raw_step)
        if base == "*":
            start, end = low, high
        elif "-" in base:
            raw_start, raw_end = base.split("-", 1)
            if not raw_start.isdigit() or not raw_end.isdigit():
                return Err(CronProblem(f"{name} range must be two integers"))
            start, end = int(raw_start), int(raw_end)
        elif base.isdigit():
            start = end = int(base)
        else:
            return Err(CronProblem(f"{name} must be '*', a number, a range, or a list"))
        if not (low <= start <= high and low <= end <= high):
            return Err(CronProblem(f"{name} must be between {low} and {high}"))
        if start > end:
            return Err(CronProblem(f"{name} range start must not exceed its end"))
        values.update(range(start, end + 1, step))
    return Ok(frozenset(values))
