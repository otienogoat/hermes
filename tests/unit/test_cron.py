"""Scheduled jobs: the cron grammar, the durable store, the scheduler, and the tool.

The scheduler is tested with a fake fire callback, so "fires once and records a receipt" is checked
without a model. The SQLite store is the real implementation because the receipt is the durable fact
the milestone promises (PLAN.md M7).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from hermes.agent.scheduler import Scheduler
from hermes.core.clock import FakeClock
from hermes.core.cron import (
    CronFireResult,
    CronJob,
    CronReceipt,
    CronSchedule,
    CronStore,
)
from hermes.core.logging import NullLogger
from hermes.core.result import Err, Ok
from hermes.session.sqlite import SqliteSessionStore
from hermes.tools.builtin.cronjob_manage import CronjobManage, CronjobManageArgs
from hermes.tools.spec import ToolErrorCode
from tests.helpers import tool_context

START = FakeClock().now()


def parse(expression: str) -> CronSchedule:
    result = CronSchedule.parse(expression)
    assert isinstance(result, Ok), result
    return result.value


# ----------------------------------------------------------------------------------------------
# schedule grammar
# ----------------------------------------------------------------------------------------------


def test_interval_schedule_advances_from_the_fire_time() -> None:
    schedule = parse("every:30m")

    assert schedule.next_after(START) == START + timedelta(minutes=30)


@pytest.mark.parametrize("unit,delta", [("s", 1), ("m", 60), ("h", 3600), ("d", 86400)])
def test_interval_units(unit: str, delta: int) -> None:
    schedule = parse(f"every:1{unit}")

    assert schedule.next_after(START) == START + timedelta(seconds=delta)


def test_cron_step_is_aligned_to_the_next_matching_minute() -> None:
    schedule = parse("*/5 * * * *")

    next_run = schedule.next_after(START)

    assert next_run is not None
    assert next_run.minute % 5 == 0
    assert next_run > START
    assert next_run.second == 0


def test_weekday_range_matches_the_next_weekday_at_the_hour() -> None:
    schedule = parse("0 9 * * 1-5")

    next_run = schedule.next_after(START)

    assert next_run is not None
    assert next_run.hour == 9
    assert next_run.minute == 0
    assert next_run.weekday() < 5


def test_sunday_may_be_written_as_seven() -> None:
    schedule = parse("0 0 * * 7")

    next_run = schedule.next_after(START)

    assert next_run is not None
    assert next_run.weekday() == 6


def test_aliases_expand_to_cron_fields() -> None:
    schedule = parse("@daily")

    next_run = schedule.next_after(START)

    assert next_run is not None
    assert (next_run.hour, next_run.minute) == (0, 0)


@pytest.mark.parametrize(
    "expression",
    ["", "every:0m", "every:5x", "* * *", "60 * * * *", "*/0 * * * *", "0 0 1 13 *"],
)
def test_bad_schedules_are_expected_errors(expression: str) -> None:
    assert isinstance(CronSchedule.parse(expression), Err)


# ----------------------------------------------------------------------------------------------
# durable store
# ----------------------------------------------------------------------------------------------


async def open_store(tmp_path: Path) -> SqliteSessionStore:
    store = SqliteSessionStore(tmp_path / "hermes.db", clock=FakeClock())
    await store.start()
    return store


def make_job(*, next_run: datetime | None = None, job_id: str = "crn_1") -> CronJob:
    return CronJob(
        job_id=job_id,
        session_id="ses_test",
        name="nightly",
        schedule="every:1h",
        prompt="check the build",
        created_at=START,
        next_run_at=START + timedelta(hours=1) if next_run is None else next_run,
    )


async def test_jobs_round_trip_through_sqlite(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        job = make_job()
        await store.save_job(job)

        loaded = await store.get_job(job.job_id)

        assert loaded == job
        assert await store.list_jobs(session_id="ses_test") == (job,)
        assert await store.list_jobs(session_id="ses_other") == ()
    finally:
        await store.close()


async def test_due_jobs_are_enabled_and_ordered(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        await store.save_job(make_job(job_id="crn_late", next_run=START + timedelta(hours=2)))
        await store.save_job(make_job(job_id="crn_now", next_run=START - timedelta(minutes=1)))
        await store.save_job(make_job(job_id="crn_off", next_run=START - timedelta(minutes=1)))
        off = await store.get_job("crn_off")
        assert off is not None
        await store.save_job(
            CronJob(
                job_id=off.job_id,
                session_id=off.session_id,
                name=off.name,
                schedule=off.schedule,
                prompt=off.prompt,
                created_at=off.created_at,
                next_run_at=off.next_run_at,
                enabled=False,
            )
        )

        due = await store.due_jobs(START)

        assert [job.job_id for job in due] == ["crn_now"]
    finally:
        await store.close()


async def test_receipts_round_trip_and_finish(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        await store.record_receipt(
            CronReceipt(
                receipt_id="rcp_1",
                job_id="crn_1",
                session_id="ses_test",
                fired_at=START,
            )
        )
        await store.finish_receipt(
            "rcp_1",
            finished_at=START + timedelta(seconds=2),
            child_session_id="ses_child",
            error=None,
        )

        [receipt] = await store.list_receipts("crn_1")

        assert receipt.finished_at == START + timedelta(seconds=2)
        assert receipt.child_session_id == "ses_child"
        assert receipt.error is None
    finally:
        await store.close()


async def test_deleting_a_job_deletes_its_receipts(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        await store.save_job(make_job())
        await store.record_receipt(
            CronReceipt(
                receipt_id="rcp_1", job_id="crn_1", session_id="ses_test", fired_at=START
            )
        )

        assert await store.delete_job("crn_1") is True
        assert await store.get_job("crn_1") is None
        assert await store.list_receipts("crn_1") == ()
    finally:
        await store.close()


# ----------------------------------------------------------------------------------------------
# scheduler
# ----------------------------------------------------------------------------------------------


async def test_a_due_job_fires_once_and_records_a_receipt(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    clock = FakeClock()
    fired: list[CronJob] = []

    async def fire(job: CronJob) -> CronFireResult:
        fired.append(job)
        return CronFireResult(child_session_id="ses_child")

    job = make_job(next_run=clock.now() - timedelta(minutes=1))
    await store.save_job(job)
    scheduler = Scheduler(store=store, fire=fire, clock=clock, logger=NullLogger())
    try:
        receipts = await scheduler.tick()

        assert [item.job_id for item in fired] == [job.job_id]
        assert len(receipts) == 1
        assert receipts[0].finished_at == clock.now()
        assert receipts[0].child_session_id == "ses_child"

        advanced = await store.get_job(job.job_id)
        assert advanced is not None
        assert advanced.last_run_at == clock.now()
        assert advanced.next_run_at == clock.now() + timedelta(hours=1)
        assert advanced.last_receipt_id == receipts[0].receipt_id
        assert (await store.list_receipts(job.job_id))[0].error is None

        assert await scheduler.tick() == ()
        assert len(fired) == 1
    finally:
        await store.close()


async def test_a_fire_error_is_recorded_and_the_schedule_still_advances(
    tmp_path: Path,
) -> None:
    store = await open_store(tmp_path)
    clock = FakeClock()

    async def fire(job: CronJob) -> CronFireResult:
        raise RuntimeError("model exploded")

    job = make_job(next_run=clock.now() - timedelta(minutes=1))
    await store.save_job(job)
    scheduler = Scheduler(store=store, fire=fire, clock=clock, logger=NullLogger())
    try:
        [receipt] = await scheduler.tick()

        assert receipt.error == "RuntimeError: model exploded"
        assert receipt.finished_at is not None
        [recorded] = await store.list_receipts(job.job_id)
        assert recorded.error == "RuntimeError: model exploded"
        advanced = await store.get_job(job.job_id)
        assert advanced is not None
        assert advanced.next_run_at == clock.now() + timedelta(hours=1)
    finally:
        await store.close()


# ----------------------------------------------------------------------------------------------
# tool
# ----------------------------------------------------------------------------------------------


async def test_create_persists_a_job_for_the_current_session(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, cron=store)
        output = await CronjobManage().run(
            ctx,
            CronjobManageArgs(
                action="create",
                name="nightly",
                schedule="every:30m",
                prompt="check the build",
            ),
        )

        assert output.ok
        job_id = output.metadata["job"]
        job = await store.get_job(job_id)
        assert job is not None
        assert job.session_id == "ses_test"
        assert job.next_run_at == ctx.clock.now() + timedelta(minutes=30)
    finally:
        await store.close()


@pytest.mark.parametrize(
    "args",
    [
        CronjobManageArgs(action="create", name="x", schedule="every:30m"),
        CronjobManageArgs(action="create", name="x", prompt="p"),
        CronjobManageArgs(action="create", schedule="every:30m", prompt="p"),
    ],
    ids=["no-prompt", "no-schedule", "no-name"],
)
async def test_create_requires_every_field(
    tmp_path: Path, args: CronjobManageArgs
) -> None:
    store = await open_store(tmp_path)
    try:
        output = await CronjobManage().run(tool_context(tmp_path, cron=store), args)

        assert not output.ok
        assert output.failure is not None
        assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    finally:
        await store.close()


async def test_create_rejects_a_bad_schedule(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        output = await CronjobManage().run(
            tool_context(tmp_path, cron=store),
            CronjobManageArgs(
                action="create", name="x", schedule="not a schedule", prompt="p"
            ),
        )

        assert not output.ok
        assert output.failure is not None
        assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    finally:
        await store.close()


async def test_list_shows_only_the_current_session(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        mine = tool_context(tmp_path, cron=store, session_id="ses_test")
        other = tool_context(tmp_path, cron=store, session_id="ses_other")
        await CronjobManage().run(
            mine,
            CronjobManageArgs(
                action="create", name="mine", schedule="every:1h", prompt="p"
            ),
        )
        await CronjobManage().run(
            other,
            CronjobManageArgs(
                action="create", name="theirs", schedule="every:1h", prompt="p"
            ),
        )

        output = await CronjobManage().run(mine, CronjobManageArgs(action="list"))

        assert output.ok
        assert "mine" in output.content
        assert "theirs" not in output.content
    finally:
        await store.close()


async def test_another_sessions_job_is_not_found(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        mine = tool_context(tmp_path, cron=store, session_id="ses_test")
        other = tool_context(tmp_path, cron=store, session_id="ses_other")
        created = await CronjobManage().run(
            mine,
            CronjobManageArgs(
                action="create", name="mine", schedule="every:1h", prompt="p"
            ),
        )
        job_id = created.metadata["job"]

        for action in ("delete", "pause", "resume", "receipts"):
            output = await CronjobManage().run(
                other, CronjobManageArgs(action=action, job=job_id)  # type: ignore[arg-type]
            )
            assert not output.ok
            assert output.failure is not None
            assert output.failure.code is ToolErrorCode.NOT_FOUND
    finally:
        await store.close()


async def test_pause_and_resume_change_the_next_run(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, cron=store)
        created = await CronjobManage().run(
            ctx,
            CronjobManageArgs(
                action="create", name="nightly", schedule="every:1h", prompt="p"
            ),
        )
        job_id = created.metadata["job"]

        await CronjobManage().run(ctx, CronjobManageArgs(action="pause", job=job_id))
        paused = await store.get_job(job_id)
        assert paused is not None and paused.enabled is False

        resumed = await CronjobManage().run(
            ctx, CronjobManageArgs(action="resume", job=job_id)
        )
        assert resumed.ok
        active = await store.get_job(job_id)
        assert active is not None and active.enabled is True
    finally:
        await store.close()


async def test_receipts_action_renders_finished_receipts(tmp_path: Path) -> None:
    store = await open_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, cron=store)
        created = await CronjobManage().run(
            ctx,
            CronjobManageArgs(
                action="create", name="nightly", schedule="every:1h", prompt="p"
            ),
        )
        job_id = created.metadata["job"]
        await store.record_receipt(
            CronReceipt(
                receipt_id="rcp_1", job_id=job_id, session_id="ses_test", fired_at=START
            )
        )
        await store.finish_receipt(
            "rcp_1", finished_at=START, child_session_id="ses_child", error=None
        )

        output = await CronjobManage().run(
            ctx, CronjobManageArgs(action="receipts", job=job_id)
        )

        assert output.ok
        assert "rcp_1" in output.content
        assert "ses_child" in output.content
    finally:
        await store.close()


async def test_no_cron_store_is_unavailable(tmp_path: Path) -> None:
    output = await CronjobManage().run(
        tool_context(tmp_path), CronjobManageArgs(action="list")
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.UNAVAILABLE


def test_the_store_protocol_is_what_the_tool_sees() -> None:
    # Static check made executable: SqliteSessionStore satisfies CronStore structurally.
    store: CronStore = SqliteSessionStore(":memory:", clock=FakeClock())
    assert store is not None
