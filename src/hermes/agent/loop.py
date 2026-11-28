"""The agent loop.

One async generator: budget check → build → stream → finalize → persist → execute tools → repeat.
Failures are events; the only exceptions that leave `run()` are programmer errors (illegal
transition, bad wiring). Invariants E1-E4 from PLAN.md §3.5 live here: one exit point per tool
call, and exactly one terminal event for every `TOOL_CALL_READY`.

The streaming block is inline rather than factored into a helper because `yield` cannot cross a
function boundary: an async generator that delegates must either be iterated by its caller or lose
the ability to stream.
"""

from __future__ import annotations

import asyncio
import difflib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from hermes.agent.approval import ApprovalOutcome, ApprovalPolicy
from hermes.agent.stop import Budget, StopReason, UsageTotals, should_stop
from hermes.agent.turn_state import LoopPhase, PhaseMachine
from hermes.config.models import AgentConfig, LLMProfile, ToolConfig
from hermes.context.manager import ContextManager
from hermes.core import ids
from hermes.core.clock import Clock
from hermes.core.events import (
    AgentEvent,
    ApprovalRequested,
    ContextOverflow,
    EventPayload,
    FinishReason,
    Interrupted,
    ReasoningDelta,
    SessionEnded,
    SessionResumed,
    SessionStarted,
    TextCompleted,
    TextDelta,
    ToolCallReady,
    ToolDenied,
    ToolFailed,
    ToolStarted,
    TurnFinished,
    TurnStarted,
    Usage,
)
from hermes.core.events import (
    Error as ErrorPayload,
)
from hermes.core.events import (
    ToolResult as ToolResultPayload,
)
from hermes.core.logging import Logger
from hermes.core.messages import Message, TextBlock, ToolCallBlock, ToolResultBlock
from hermes.core.recall import SessionRecall
from hermes.core.receipts import ReceiptStore
from hermes.core.text import one_line, truncate_bytes
from hermes.llm.parse import ParsedCall, StreamAccumulator
from hermes.llm.retry import RetryPolicy, retry_stream
from hermes.llm.transport import Transport
from hermes.llm.types import ChatRequest
from hermes.memory.store import MemoryStore
from hermes.session.store import EventLog, SessionMeta, SessionStore
from hermes.tools.base import ToolContext
from hermes.tools.catalog import ToolCatalog
from hermes.tools.presets import ToolPreset
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.spec import ApprovalKind, ToolErrorCode, ToolFailure, ToolOutput
from hermes.tools.terminal.base import TerminalBackend

ApprovalHandler = Callable[[ApprovalRequested], Awaitable[ApprovalOutcome]]
ClarifyHandler = Callable[[str, tuple[str, ...]], Awaitable[str | None]]

EMPTY_TOOL_CONTENT = "(no output)"


@dataclass(frozen=True, slots=True)
class ToolExecution:
    payload: ToolResultPayload | ToolFailed
    content: str
    ok: bool


class AgentLoop:
    def __init__(
        self,
        *,
        transport: Transport,
        profile: LLMProfile,
        catalog: ToolCatalog,
        context: ContextManager,
        resolver: ToolsetResolver,
        sessions: SessionStore,
        events: EventLog,
        approval: ApprovalPolicy,
        budget: Budget,
        clock: Clock,
        logger: Logger,
        config: AgentConfig,
        tool_config: ToolConfig,
        sandbox: RootedPathPolicy,
        retry_policy: RetryPolicy,
        context_window: int,
        surface_name: str = "cli",
        config_hash: str = "",
        approval_handler: ApprovalHandler | None = None,
        clarify_handler: ClarifyHandler | None = None,
        receipts: ReceiptStore | None = None,
        memory: MemoryStore | None = None,
        memory_dir: Path | None = None,
        recall: SessionRecall | None = None,
    ) -> None:
        self._transport = transport
        self._profile = profile
        self._catalog = catalog
        self._context = context
        self._resolver = resolver
        self._sessions = sessions
        self._events = events
        self._approval = approval
        self._budget = budget
        self._clock = clock
        self._logger = logger
        self._config = config
        self._tool_config = tool_config
        self._sandbox = sandbox
        self._retry = retry_policy
        self._context_window = context_window
        self._surface_name = surface_name
        self._config_hash = config_hash
        self._approval_handler = approval_handler
        self._clarify_handler = clarify_handler
        self._receipts = receipts
        self._memory = memory
        self._memory_dir = memory_dir
        self._recall = recall
        self._states: dict[str, dict[str, object]] = {}
        self._interrupted: dict[str, str] = {}

    # ------------------------------------------------------------------ commands

    async def send(self, session_id: str, text: str) -> None:
        await self._ensure_session(session_id)
        await self._sessions.append_message(session_id, Message.user(text))

    def interrupt(self, session_id: str, *, by: Literal["user", "signal"] = "user") -> None:
        """Request cancellation before the next phase boundary.

        The reason travels with the request, not with the caller, so `INTERRUPTED(by=...)` is
        accurate whether the user typed `/stop` or pressed Ctrl+C (PLAN.md §5.7).
        """
        self._interrupted[session_id] = by

    async def close(self) -> None:
        """Release per-session tool resources, chiefly background process trees.

        `process_manage` keeps its backend in `ToolContext.state`; closing it here is what makes
        `start` safe to expose to a model. Idempotent, so a CLI `finally` may call it twice.
        """
        for state in self._states.values():
            for value in tuple(state.values()):
                if isinstance(value, TerminalBackend):
                    await value.close()
        self._states.clear()

    # ------------------------------------------------------------------ the loop

    async def run(self, session_id: str) -> AsyncIterator[AgentEvent]:
        machine = PhaseMachine()
        started_at = self._clock.monotonic()
        state = self._states.setdefault(session_id, {})
        await self._ensure_session(session_id)

        history = await self._sessions.messages(session_id)
        last_seq = await self._events.last_seq(session_id)
        if last_seq > 0:
            yield await self._emit(
                session_id,
                None,
                SessionResumed(messages=len(history), last_seq=last_seq),
            )
        else:
            yield await self._emit(
                session_id,
                None,
                SessionStarted.create(
                    model=self._profile.model,
                    surface=self._surface_name,
                    cwd=str(self._sandbox.root),
                    config_hash=self._config_hash,
                ),
            )

        used = UsageTotals()
        machine.to(LoopPhase.BUILDING)

        while True:
            interrupted = session_id in self._interrupted
            if interrupted:
                by = self._interrupted.pop(session_id)
                yield await self._emit(
                    session_id, None, Interrupted(by=by, phase=machine.phase.value)
                )
                yield await self._finish(
                    session_id, None, StopReason.USER_INTERRUPT, used, started_at
                )
                machine.to(LoopPhase.FINISHED)
                return

            used = used.with_elapsed(self._clock.monotonic() - started_at)
            budget_stop = should_stop(self._budget, used)
            if budget_stop is not None:
                yield await self._finish(session_id, None, budget_stop, used, started_at)
                machine.to(LoopPhase.FINISHED)
                return

            used = used.with_iteration()
            turn_id = ids.new_turn_id()
            resolution = self._resolver.resolve(
                preset=ToolPreset(self._config.preset),
                profile=self._profile,
                context_tokens=self._context_window,
            )
            build = self._context.build(
                messages=history,
                iteration=used.iterations,
                tools=self._resolver.schemas(resolution),
                todos=self._todos(state),
            )
            if build.estimate_tokens > int(self._context_window * self._config.refuse_at):
                yield await self._emit(
                    session_id,
                    turn_id,
                    ContextOverflow(
                        budget_tokens=self._context_window,
                        requested_tokens=build.estimate_tokens,
                        action="refuse",
                    ),
                )
                yield await self._finish(
                    session_id, turn_id, StopReason.CONTEXT_OVERFLOW, used, started_at
                )
                machine.to(LoopPhase.FAILED)
                return
            if build.estimate_tokens > int(self._context_window * self._config.compact_at):
                yield await self._emit(
                    session_id,
                    turn_id,
                    ContextOverflow(
                        budget_tokens=self._context_window,
                        requested_tokens=build.estimate_tokens,
                        action="compact",
                    ),
                )

            yield await self._emit(
                session_id,
                turn_id,
                TurnStarted.create(
                    iteration=used.iterations,
                    message_count=len(build.messages),
                    tool_count=len(build.tools),
                    prompt_tokens_estimate=build.estimate_tokens,
                ),
            )
            machine.to(LoopPhase.STREAMING)

            request = ChatRequest(
                model=self._profile.model,
                messages=build.messages,
                tools=build.tools,
                tool_choice="auto" if build.tools else "none",
                temperature=self._profile.temperature,
                top_p=self._profile.top_p,
                max_output_tokens=self._profile.max_output_tokens,
                seed=self._profile.seed,
                stream=True,
            )
            accumulator = StreamAccumulator()
            text_index = 0
            reasoning_index = 0
            async for stream_event in retry_stream(
                self._transport,
                request,
                policy=self._retry,
                clock=self._clock,
                on_retry=self._note_retry,
            ):
                accumulator.consume(stream_event)
                kind = stream_event.kind.value
                if kind == "text" and stream_event.text:
                    yield await self._emit(
                        session_id,
                        turn_id,
                        TextDelta.create(text=stream_event.text, index=text_index),
                    )
                    text_index += 1
                elif kind == "reasoning" and stream_event.text:
                    yield await self._emit(
                        session_id,
                        turn_id,
                        ReasoningDelta(text=stream_event.text, index=reasoning_index),
                    )
                    reasoning_index += 1

            turn = accumulator.finish()
            if turn.error is not None:
                yield await self._emit(
                    session_id,
                    turn_id,
                    ErrorPayload(
                        code=turn.error.code,
                        message=str(turn.error),
                        retryable=turn.error.retryable,
                        detail=turn.error.request_id,
                    ),
                )
                yield await self._finish(
                    session_id, turn_id, StopReason.PROVIDER_ERROR, used, started_at
                )
                machine.to(LoopPhase.FAILED)
                return

            if turn.text:
                yield await self._emit(session_id, turn_id, TextCompleted(text=turn.text))
            for call in turn.calls:
                yield await self._emit(
                    session_id,
                    turn_id,
                    ToolCallReady.create(
                        call_id=call.call_id,
                        name=call.name,
                        raw_arguments=call.raw_arguments,
                        parse_error=call.parse_error,
                        arguments=call.arguments,
                    ),
                )
            if turn.usage is not None:
                yield await self._emit(
                    session_id,
                    turn_id,
                    Usage(
                        prompt_tokens=turn.usage.prompt_tokens,
                        completion_tokens=turn.usage.completion_tokens,
                        cached_tokens=turn.usage.cached_tokens,
                        cost_usd=turn.usage.cost_usd,
                        source=turn.usage.source,
                    ),
                )
                used = used.with_usage(
                    prompt=turn.usage.prompt_tokens, completion=turn.usage.completion_tokens
                )
            yield await self._emit(
                session_id,
                turn_id,
                TurnFinished(
                    finish_reason=turn.finish_reason,
                    output_tokens=turn.usage.completion_tokens if turn.usage else 0,
                ),
            )

            blocks: list[TextBlock | ToolCallBlock] = []
            if turn.text:
                blocks.append(TextBlock(text=turn.text))
            for call in turn.calls:
                blocks.append(
                    ToolCallBlock(
                        call_id=call.call_id,
                        name=call.name,
                        arguments=call.arguments,
                        raw_arguments=call.raw_arguments,
                    )
                )
            if blocks:
                await self._sessions.append_message(session_id, Message.assistant(blocks))

            if not turn.calls:
                reason = _terminal_reason(turn.finish_reason, turn.text)
                yield await self._finish(session_id, turn_id, reason, used, started_at)
                machine.to(LoopPhase.FINISHED)
                return

            machine.to(LoopPhase.TOOL_PENDING)
            ran_any = False
            for call in turn.calls:
                allowed, approval_events = await self._approve(session_id, turn_id, call)
                for approval_event in approval_events:
                    yield approval_event
                if not allowed:
                    continue
                if not ran_any:
                    machine.to(LoopPhase.TOOL_RUNNING)
                    ran_any = True
                started = await self._emit(
                    session_id,
                    turn_id,
                    ToolStarted.create(
                        call_id=call.call_id,
                        name=call.name,
                        arguments_preview=one_line(str(dict(call.arguments))),
                    ),
                )
                yield started
                execution = await self._execute(session_id, turn_id, call)
                used = used.with_output(len(execution.content))
                yield await self._emit(session_id, turn_id, execution.payload)
                await self._sessions.append_message(
                    session_id,
                    Message.tool_result(
                        ToolResultBlock(
                            call_id=call.call_id,
                            name=call.name,
                            content=execution.content or EMPTY_TOOL_CONTENT,
                            ok=execution.ok,
                        )
                    ),
                )

            history = await self._sessions.messages(session_id)
            machine.to(LoopPhase.BUILDING)

    # ------------------------------------------------------------------ approval

    async def _approve(
        self, session_id: str, turn_id: str, call: ParsedCall
    ) -> tuple[bool, tuple[AgentEvent, ...]]:
        """Decide and record; the events are returned so the caller can yield them."""
        entry = self._catalog.get(call.name)
        kind = entry.spec.approval if entry is not None else ApprovalKind.NEVER
        subject = _approval_subject(
            entry.spec.subject if entry is not None else None, call.arguments
        )
        decision = self._approval.resolve(name=call.name, kind=kind, subject=subject)
        events: tuple[AgentEvent, ...] = ()
        if decision == "allow":
            return True, ()
        if decision == "ask":
            payload = ApprovalRequested(
                call_id=call.call_id,
                name=call.name,
                reason="the tool can modify the system",
                preview=one_line(subject if subject is not None else str(dict(call.arguments))),
                options=("approve", "approve_always", "deny"),
            )
            requested = await self._emit(session_id, turn_id, payload)
            outcome = (
                ApprovalOutcome.DENIED
                if self._approval_handler is None
                else await self._approval_handler(payload)
            )
            if outcome is ApprovalOutcome.APPROVED_ALWAYS:
                self._approval = self._approval.allow_always(name=call.name)
            if outcome.allowed:
                return True, (requested,)
            reason = outcome.value
            events = (requested,)
        else:
            reason = "policy"
            events = ()

        denied = await self._emit(
            session_id, turn_id, ToolDenied(call_id=call.call_id, name=call.name, reason=reason)
        )
        await self._sessions.append_message(
            session_id,
            Message.tool_result(
                ToolResultBlock(
                    call_id=call.call_id,
                    name=call.name,
                    content=f"DENIED ({reason}): {call.name} did not run.",
                    ok=False,
                )
            ),
        )
        return False, (*events, denied)

    # ------------------------------------------------------------------ execution

    async def _execute(
        self, session_id: str, turn_id: str, call: ParsedCall
    ) -> ToolExecution:
        if call.parse_error is not None:
            return self._failed(call, ToolErrorCode.INVALID_ARGUMENTS, call.parse_error)

        entry = self._catalog.get(call.name)
        if entry is None:
            suggestions = difflib.get_close_matches(call.name, sorted(self._catalog.names()), n=5)
            hint = f"did you mean: {', '.join(suggestions)}" if suggestions else None
            return self._failed(
                call, ToolErrorCode.UNKNOWN_TOOL, f"unknown tool {call.name!r}", hint
            )
        if not entry.availability.ok:
            return self._failed(
                call,
                ToolErrorCode.UNAVAILABLE,
                entry.availability.reason or "tool is unavailable",
                entry.availability.hint,
            )
        try:
            args = entry.spec.parameters.model_validate(dict(call.arguments))
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            return self._failed(
                call,
                ToolErrorCode.INVALID_ARGUMENTS,
                f"{location}: {first.get('msg', 'invalid arguments')}",
            )

        ctx = ToolContext(
            cwd=self._sandbox.root,
            sandbox=self._sandbox,
            session_id=session_id,
            turn_id=turn_id,
            call_id=call.call_id,
            logger=self._logger,
            clock=self._clock,
            config=self._tool_config,
            state=self._states.setdefault(session_id, {}),
            clarify=self._clarify_handler,
            receipts=self._receipts,
            memory=self._memory,
            memory_dir=self._memory_dir,
            recall=self._recall,
        )
        started = self._clock.monotonic()
        try:
            async with asyncio.timeout(entry.spec.timeout_s):
                result: ToolOutput = await entry.tool.run(ctx, args)
        except TimeoutError:
            return self._failed(
                call,
                ToolErrorCode.TIMEOUT,
                f"{call.name} exceeded its {entry.spec.timeout_s:g}s limit",
            )
        except Exception as exc:
            self._logger.error("tool.crashed", tool=call.name, error=type(exc).__name__)
            return self._failed(call, ToolErrorCode.TOOL_CRASHED, f"{type(exc).__name__}: {exc}")
        duration_ms = int((self._clock.monotonic() - started) * 1000)

        if result.ok:
            content, truncated = truncate_bytes(result.content, entry.spec.max_output_bytes)
            return ToolExecution(
                payload=ToolResultPayload(
                    call_id=call.call_id,
                    name=call.name,
                    ok=True,
                    content=content,
                    truncated=truncated or result.truncated,
                    duration_ms=duration_ms,
                    artifacts=result.artifacts,
                ),
                content=content,
                ok=True,
            )
        failure = result.failure or ToolFailure(
            ToolErrorCode.TOOL_CRASHED, "tool failed without a reason"
        )
        return ToolExecution(
            payload=ToolFailed(
                call_id=call.call_id,
                name=call.name,
                error_code=failure.code.value,
                message=failure.message,
                retryable=failure.retryable,
            ),
            content=failure.render(),
            ok=False,
        )

    def _failed(
        self, call: ParsedCall, code: ToolErrorCode, message: str, hint: str | None = None
    ) -> ToolExecution:
        content = f"{code.value}: {message}" + (f" ({hint})" if hint else "")
        return ToolExecution(
            payload=ToolFailed(
                call_id=call.call_id,
                name=call.name,
                error_code=code.value,
                message=message,
                retryable=False,
            ),
            content=content,
            ok=False,
        )

    # ------------------------------------------------------------------ helpers

    def _note_retry(self, attempt: int, error: object, delay: float) -> None:
        self._logger.warning(
            "llm.retry",
            attempt=attempt,
            code=getattr(error, "code", "unknown"),
            delay_s=round(delay, 2),
        )

    def _todos(self, state: Mapping[str, object]) -> tuple[str, ...]:
        stored = state.get("todos", [])
        if not isinstance(stored, list):
            return ()
        rendered: list[str] = []
        for item in stored:
            if not isinstance(item, dict):
                continue
            mark = "x" if item.get("done") is True else " "
            rendered.append(f"[{mark}] {item.get('text', '')}")
        return tuple(rendered)

    async def _ensure_session(self, session_id: str) -> None:
        if await self._sessions.exists(session_id):
            return
        await self._sessions.create(
            SessionMeta(
                session_id=session_id,
                model=self._profile.model,
                cwd=str(self._sandbox.root),
                created_at=self._clock.now(),
            )
        )

    async def _emit(
        self, session_id: str, turn_id: str | None, payload: EventPayload
    ) -> AgentEvent:
        seq = await self._events.next_seq(session_id)
        event = AgentEvent.create(
            session_id=session_id,
            turn_id=turn_id,
            seq=seq,
            ts=self._clock.now(),
            payload=payload,
        )
        await self._events.append(event)
        return event

    async def _finish(
        self,
        session_id: str,
        turn_id: str | None,
        reason: StopReason,
        used: UsageTotals,
        started_at: float,
    ) -> AgentEvent:
        duration_ms = int((self._clock.monotonic() - started_at) * 1000)
        return await self._emit(
            session_id,
            turn_id,
            SessionEnded(
                reason=reason.value,
                iterations=used.iterations,
                duration_ms=duration_ms,
                total_tokens=used.tokens,
            ),
        )


def _terminal_reason(finish: FinishReason, text: str) -> StopReason:
    if finish is FinishReason.LENGTH:
        return StopReason.TRUNCATED
    if finish is FinishReason.CONTENT_FILTER:
        return StopReason.PROVIDER_ERROR
    if not text.strip():
        return StopReason.EMPTY_RESPONSE
    return StopReason.COMPLETED


def _approval_subject(field: str | None, arguments: Mapping[str, object]) -> str | None:
    """The argument a policy rule matches on, e.g. `terminal`'s `command` (PLAN.md §5.6)."""
    if field is None:
        return None
    value = arguments.get(field)
    return value if isinstance(value, str) else None
