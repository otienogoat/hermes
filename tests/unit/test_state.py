"""Loop phases: the transition table is exhaustive, and an illegal move is a programmer error."""

from __future__ import annotations

import pytest

from hermes.agent.turn_state import ALLOWED, TERMINAL, LoopPhase, PhaseMachine
from hermes.core.errors import IllegalTransition


def test_all_phases_are_in_the_table() -> None:
    assert set(ALLOWED) == set(LoopPhase)


def test_terminal_phases_have_no_exits() -> None:
    assert {LoopPhase.FINISHED, LoopPhase.FAILED, LoopPhase.ABORTED} == TERMINAL
    for phase in TERMINAL:
        assert ALLOWED[phase] == frozenset()


def test_every_non_terminal_phase_can_be_aborted() -> None:
    for phase, targets in ALLOWED.items():
        if phase is LoopPhase.IDLE or phase in TERMINAL:
            continue
        assert LoopPhase.ABORTED in targets, phase


def test_machine_starts_idle() -> None:
    assert PhaseMachine().phase is LoopPhase.IDLE


def test_legal_path_completes() -> None:
    machine = PhaseMachine()
    for phase in (
        LoopPhase.BUILDING,
        LoopPhase.STREAMING,
        LoopPhase.TOOL_PENDING,
        LoopPhase.TOOL_RUNNING,
        LoopPhase.BUILDING,
        LoopPhase.STREAMING,
        LoopPhase.FINISHED,
    ):
        machine.to(phase)
    assert machine.is_terminal


def test_denied_tool_returns_to_building() -> None:
    machine = PhaseMachine()
    machine.to(LoopPhase.BUILDING)
    machine.to(LoopPhase.STREAMING)
    machine.to(LoopPhase.TOOL_PENDING)
    machine.to(LoopPhase.BUILDING)
    assert machine.phase is LoopPhase.BUILDING


def test_budget_exhausted_before_the_first_turn_finishes() -> None:
    machine = PhaseMachine()
    machine.to(LoopPhase.BUILDING)
    machine.to(LoopPhase.FINISHED)
    assert machine.is_terminal


def test_illegal_transition_raises() -> None:
    machine = PhaseMachine()
    with pytest.raises(IllegalTransition):
        machine.to(LoopPhase.STREAMING)
    assert machine.phase is LoopPhase.IDLE


def test_terminal_phase_is_final() -> None:
    machine = PhaseMachine()
    machine.to(LoopPhase.BUILDING)
    machine.to(LoopPhase.FINISHED)
    with pytest.raises(IllegalTransition):
        machine.to(LoopPhase.BUILDING)
