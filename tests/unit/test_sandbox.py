"""Path sandbox: Mistake 5, including the Windows long-path refusal."""

from __future__ import annotations

from pathlib import Path

from hermes.tools.sandbox import (
    HARD_PATH_LIMIT,
    RootedPathPolicy,
    default_policy,
    policy_problems,
)


def test_relative_path_inside_root_is_allowed(tmp_path: Path) -> None:
    policy = default_policy(tmp_path)
    result = policy.check(Path("src/app.py"), mode="read")
    assert result.is_ok
    assert result.value == (tmp_path / "src/app.py").resolve()


def test_absolute_path_inside_root_is_allowed(tmp_path: Path) -> None:
    policy = default_policy(tmp_path)
    target = tmp_path / "notes.txt"
    assert policy.check(target, mode="write").is_ok


def test_parent_traversal_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    result = default_policy(root).check(Path("../secrets.txt"), mode="read")
    assert result.is_err
    assert result.error.code.value == "path_denied"


def test_absolute_outside_path_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "elsewhere.txt"
    result = default_policy(root).check(outside, mode="write")
    assert result.is_err


def test_read_may_be_broadened_to_named_roots(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    policy = RootedPathPolicy(root, allow_outside_read=(shared,))
    assert policy.check(shared / "a.txt", mode="read").is_ok
    assert policy.check(shared / "a.txt", mode="write").is_err


def test_long_path_is_refused_with_a_readable_error(tmp_path: Path) -> None:
    policy = default_policy(tmp_path)
    long_name = "a" * (HARD_PATH_LIMIT + 10)
    result = policy.check(Path(long_name), mode="read")
    assert result.is_err
    assert result.error.code.value == "path_too_long"
    assert "long paths" in (result.error.hint or "").lower()


def test_missing_root_is_reported_as_a_config_problem(tmp_path: Path) -> None:
    policy = default_policy(tmp_path / "absent")
    problems = policy_problems(policy, writable=True)
    assert [problem.code for problem in problems] == ["cwd_missing"]


def test_existing_directory_has_no_problems(tmp_path: Path) -> None:
    assert policy_problems(default_policy(tmp_path), writable=True) == []


def test_mode_defaults_to_read_in_tool_context(tmp_path: Path) -> None:
    from hermes.config.models import ToolConfig
    from hermes.core.clock import FakeClock
    from hermes.core.logging import NullLogger
    from hermes.tools.base import ToolContext

    root = tmp_path / "project"
    root.mkdir()
    ctx = ToolContext(
        cwd=root,
        sandbox=default_policy(root),
        session_id="ses_1",
        turn_id="trn_1",
        call_id="cal_1",
        logger=NullLogger(),
        clock=FakeClock(),
        config=ToolConfig(),
    )
    assert ctx.resolve_path("README.md").is_ok
    assert ctx.resolve_path("../escape.txt").is_err
