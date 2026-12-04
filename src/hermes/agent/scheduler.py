"""Single-process scheduler for `cronjob_manage` (M7).

One loop, one process, one database. A tick asks the store for due jobs, records a receipt *before*
calling the fire callback, then records the outcome and advances `next_run_at`. Recording first is
what makes a crash explainable: a receipt with no `finished_at` is a job that started and did not
return.

The scheduler knows nothing about sessions or models. `main.py` supplies the fire callback, which
runs the job's prompt in a fresh child session; a unit test supplies a fake, so the scheduling
arithmetic is checkable without a model (AGENTS.md Rule 8).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime

from hermes.core import ids
from hermes.core.clock import Clock
from hermes.core.cron import CronFireResult, CronJob, CronReceipt, CronSchedule, CronStore
from hermes.core.logging import Logger
from hermes.core.result import Ok

FireJob = Callable[[CronJob], Awaitable[CronFireResult]]

DEFAULT_POLL_INTERVAL_S = 30.0


class Scheduler:
    def __init__(
        self,
        *,
        store: CronStore,
        fire: FireJob,
        clock: Clock,
        logger: Logger,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    ) -> None:
        self._store = store
        self._fire = fire
        self._clock = clock
        self._logger = logger
        self._interval = poll_interval_s

    async def tick(self) -> tuple[CronReceipt, ...]:
        """Fire every job that is due at `clock.now()`, oldest deadline first."""
        due = await self._store.due_jobs(self._clock.now())
        receipts: list[CronReceipt] = []
        for job in due:
            receipts.append(await self._fire_one(job))
        return tuple(receipts)

    async def run(self) -> None:
        """Poll forever. Cancellation is the normal shutdown path."""
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad job must not stop the scheduler
                self._logger.error("cron.tick_failed", error=_describe(exc))
            await self._clock.sleep(self._interval)

    async def _fire_one(self, job: CronJob) -> CronReceipt:
        fired_at = self._clock.now()
        receipt = CronReceipt(
            receipt_id=ids.new_receipt_id(),
            job_id=job.job_id,
            session_id=job.session_id,
            fired_at=fired_at,
        )
        await self._store.record_receipt(receipt)

        try:
            result = await self._fire(job)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # converted to a durable receipt field, never swallowed
            result = CronFireResult(error=_describe(exc))

        finished_at = self._clock.now()
        await self._store.finish_receipt(
            receipt.receipt_id,
            finished_at=finished_at,
            child_session_id=result.child_session_id,
            error=result.error,
        )

        advanced = self._advance(job, fired_at, receipt.receipt_id)
        await self._store.save_job(advanced)
        self._logger.info(
            "cron.fired",
            job_id=job.job_id,
            receipt_id=receipt.receipt_id,
            ok=result.error is None,
            next_run_at=advanced.next_run_at.isoformat(),
        )
        return replace(
            receipt,
            finished_at=finished_at,
            child_session_id=result.child_session_id,
            error=result.error,
        )

    def _advance(self, job: CronJob, fired_at: datetime, receipt_id: str) -> CronJob:
        parsed = CronSchedule.parse(job.schedule)
        if not isinstance(parsed, Ok):
            # A job validated at creation cannot reach this branch; if the database was edited by
            # hand, disable it rather than firing it forever with no next deadline.
            self._logger.error("cron.bad_schedule", job_id=job.job_id, error=parsed.error.message)
            return replace(
                job, enabled=False, last_run_at=fired_at, last_receipt_id=receipt_id
            )
        next_run = parsed.value.next_after(fired_at)
        if next_run is None:
            self._logger.error("cron.no_next_run", job_id=job.job_id, schedule=job.schedule)
            return replace(
                job, enabled=False, last_run_at=fired_at, last_receipt_id=receipt_id
            )
        return replace(
            job,
            next_run_at=next_run,
            last_run_at=fired_at,
            last_receipt_id=receipt_id,
        )


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
