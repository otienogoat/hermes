"""`cronjob_manage`: durable schedules that a single-process scheduler fires (M7).

The tool writes a `CronJob`; it never sleeps or runs the prompt itself. `agent/scheduler.py`
owns the loop and `main.py` supplies the fire callback, so a tool call returns immediately and a
crash in one fired job cannot take the schedule down.

Schedules are `every:<n><s|m|h|d>` or a five-field cron expression (PLAN.md §6.1 row 16). A bad
expression is an `invalid_arguments` failure, not an exception. Jobs are scoped to the session that
created them: another session's job is reported as `not_found`, never listed or deleted.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from hermes.core import ids
from hermes.core.cron import CronJob, CronReceipt, CronSchedule
from hermes.core.result import Err
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    Availability,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)

if TYPE_CHECKING:
    from hermes.tools.catalog import PrerequisiteProbe

CronAction = Literal["create", "list", "delete", "pause", "resume", "receipts"]


class CronjobManageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: CronAction = Field(
        description="create, list, delete, pause, resume, or read receipts for a job.",
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        description="Short label. Required when action=create.",
    )
    schedule: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description=(
            "Required when action=create. 'every:30m' or five cron fields such as "
            "'0 9 * * 1-5' (minute hour day-of-month month day-of-week)."
        ),
    )
    prompt: str | None = Field(
        default=None,
        min_length=1,
        max_length=8000,
        description="Message to run when the job fires. Required when action=create.",
    )
    job: str | None = Field(
        default=None,
        min_length=1,
        description="Job id returned by create. Required for delete/pause/resume/receipts.",
    )


@register
class CronjobManage(Tool):
    spec = ToolSpec(
        name="cronjob_manage",
        summary="Create, list, pause, resume, or delete durable scheduled prompts.",
        description=(
            "Manages jobs that a background scheduler fires while `hermes serve` is running. A job "
            "runs its prompt in a fresh child session and records a receipt before and after. "
            "Schedules are 'every:<n><s|m|h|d>' or five cron fields. Creating a job does not run "
            "it immediately; the first fire is the next matching time. Jobs are visible only to "
            "the session that created them."
        ),
        parameters=CronjobManageArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="name",
        timeout_s=30.0,
        max_output_bytes=32 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"schedule", "cron"}),
    )

    def availability(self, probe: PrerequisiteProbe) -> Availability:
        # Jobs live in the session database, which every install has; the scheduler only needs to
        # be running for them to fire. The store is authoritative at run time.
        return Availability(ok=True)

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, CronjobManageArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected CronjobManageArgs")
            )
        store = ctx.cron
        if store is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.UNAVAILABLE,
                    "the cron store is not available in this session",
                    hint="run through `hermes serve` so the scheduler and store are wired",
                )
            )

        if args.action == "create":
            return await _create(ctx, args)
        if args.action == "list":
            return await _list(ctx)
        if args.job is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"action={args.action} requires a job id",
                )
            )
        job = await store.get_job(args.job)
        if job is None or job.session_id != ctx.session_id:
            return _not_found(args.job)
        if args.action == "delete":
            await store.delete_job(job.job_id)
            return ToolOutput.success(f"deleted: {job.job_id}\nname: {job.name}")
        if args.action == "pause":
            await store.save_job(replace(job, enabled=False))
            return ToolOutput.success(f"paused: {job.job_id}\nname: {job.name}")
        if args.action == "resume":
            return await _resume(ctx, job)
        return await _receipts(ctx, job)


async def _create(ctx: ToolContext, args: CronjobManageArgs) -> ToolOutput:
    missing = [
        field
        for field, value in (
            ("name", args.name),
            ("schedule", args.schedule),
            ("prompt", args.prompt),
        )
        if value is None
    ]
    if missing:
        return ToolOutput.failed(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"action=create requires {', '.join(missing)}",
            )
        )
    assert args.name is not None and args.schedule is not None and args.prompt is not None

    parsed = CronSchedule.parse(args.schedule)
    if isinstance(parsed, Err):
        return ToolOutput.failed(
            ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, parsed.error.message)
        )
    now = ctx.clock.now()
    next_run = parsed.value.next_after(now)
    if next_run is None:
        return ToolOutput.failed(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"schedule never fires within four years: {args.schedule}",
            )
        )

    job = CronJob(
        job_id=ids.new_cron_id(),
        session_id=ctx.session_id,
        name=args.name,
        schedule=args.schedule,
        prompt=args.prompt,
        created_at=now,
        next_run_at=next_run,
    )
    assert ctx.cron is not None
    await ctx.cron.save_job(job)
    return ToolOutput.success(
        f"job: {job.job_id}\nname: {job.name}\nschedule: {job.schedule}\n"
        f"next_run_at: {job.next_run_at.isoformat()}",
        metadata={"job": job.job_id, "next_run_at": job.next_run_at.isoformat()},
    )


async def _list(ctx: ToolContext) -> ToolOutput:
    assert ctx.cron is not None
    jobs = await ctx.cron.list_jobs(session_id=ctx.session_id)
    if not jobs:
        return ToolOutput.success("(no scheduled jobs)")
    lines = [
        f"{job.job_id} | {job.name} | {job.schedule} | next {job.next_run_at.isoformat()} | "
        f"{'enabled' if job.enabled else 'paused'}"
        for job in jobs
    ]
    return ToolOutput.success("\n".join(lines), metadata={"count": str(len(jobs))})


async def _resume(ctx: ToolContext, job: CronJob) -> ToolOutput:
    parsed = CronSchedule.parse(job.schedule)
    if isinstance(parsed, Err):
        return ToolOutput.failed(
            ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, parsed.error.message)
        )
    next_run = parsed.value.next_after(ctx.clock.now())
    if next_run is None:
        return ToolOutput.failed(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"schedule never fires within four years: {job.schedule}",
            )
        )
    assert ctx.cron is not None
    await ctx.cron.save_job(replace(job, enabled=True, next_run_at=next_run))
    return ToolOutput.success(
        f"resumed: {job.job_id}\nname: {job.name}\nnext_run_at: {next_run.isoformat()}"
    )


async def _receipts(ctx: ToolContext, job: CronJob) -> ToolOutput:
    assert ctx.cron is not None
    receipts = await ctx.cron.list_receipts(job.job_id)
    if not receipts:
        return ToolOutput.success(f"(no receipts for {job.job_id})")
    return ToolOutput.success("\n".join(_receipt_line(item) for item in receipts))


def _receipt_line(receipt: CronReceipt) -> str:
    status = "error" if receipt.error else "ok"
    child = receipt.child_session_id or "-"
    finished = receipt.finished_at.isoformat() if receipt.finished_at is not None else "unfinished"
    return (
        f"{receipt.receipt_id} | fired {receipt.fired_at.isoformat()} | finished {finished} | "
        f"{status} | child {child}"
    )


def _not_found(job_id: str) -> ToolOutput:
    return ToolOutput.failed(
        ToolFailure(
            ToolErrorCode.NOT_FOUND,
            f"unknown job: {job_id}",
            hint="use action=list to see this session's job ids",
        )
    )
