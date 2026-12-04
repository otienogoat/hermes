"""M7 acceptance: a scheduled job fires through the composition root and records a receipt.

The unit tests pin the schedule grammar and the scheduler's arithmetic with a fake callback. This
test uses the real `build_harness`, the real SQLite store, the real `fire_cron_job`, and the real
`cronjob_manage` tool, with only the model scripted: create a job, let the scheduler tick, and check
that one child session exists, is parented to the creator, and has a finished receipt pointing at
it.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from hermes.agent.scheduler import Scheduler
from hermes.core.clock import FakeClock
from hermes.core.cron import CronJob
from hermes.core.messages import Role
from hermes.llm.fake import FakeTransport, TurnScript
from hermes.main import build_harness, fire_cron_job
from hermes.session.store import SessionMeta
from hermes.tools.builtin.cronjob_manage import CronjobManage, CronjobManageArgs
from tests.helpers import config_for, expect_ok, tool_context


async def test_a_scheduled_job_runs_in_a_child_session_with_a_receipt(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path)
    clock = FakeClock()
    transport = FakeTransport([TurnScript(text="done")])
    harness = expect_ok(
        await build_harness(
            config, cwd=tmp_path, profile_name="fake", clock=clock, transport=transport
        )
    )
    try:
        parent = SessionMeta(
            session_id="ses_parent",
            model=harness.profile.model,
            cwd=str(tmp_path),
            created_at=clock.now(),
        )
        await harness.store.create(parent)
        created = await CronjobManage().run(
            tool_context(tmp_path, cron=harness.store, session_id=parent.session_id),
            CronjobManageArgs(
                action="create",
                name="nightly",
                schedule="every:1h",
                prompt="check the build",
            ),
        )
        assert created.ok, created.content
        job = await harness.store.get_job(created.metadata["job"])
        assert job is not None
        # Force the first fire now: create schedules the next matching time, which is an hour away.
        due = CronJob(
            job_id=job.job_id,
            session_id=job.session_id,
            name=job.name,
            schedule=job.schedule,
            prompt=job.prompt,
            created_at=job.created_at,
            next_run_at=clock.now() - timedelta(minutes=1),
        )
        await harness.store.save_job(due)

        scheduler = Scheduler(
            store=harness.store,
            fire=lambda fired: fire_cron_job(harness, fired),
            clock=clock,
            logger=harness.logger,
        )
        receipts = await scheduler.tick()

        assert len(receipts) == 1
        receipt = receipts[0]
        assert receipt.job_id == job.job_id
        assert receipt.error is None
        assert receipt.finished_at is not None
        assert receipt.child_session_id is not None

        child = await harness.store.get(receipt.child_session_id)
        assert child is not None
        assert child.parent_session_id == parent.session_id
        messages = await harness.store.messages(child.session_id)
        assert any(
            message.role is Role.USER and "check the build" in message.text()
            for message in messages
        ), "the fired prompt was not recorded in the child session"

        # The receipt is durable and the deadline advanced, so a second tick does nothing.
        [recorded] = await harness.store.list_receipts(job.job_id)
        assert recorded.receipt_id == receipt.receipt_id
        assert await harness.store.due_jobs(clock.now()) == ()
        assert await scheduler.tick() == ()
    finally:
        await harness.close()
