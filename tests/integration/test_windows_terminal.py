"""Windows terminal acceptance: the 16 cases from PLAN.md §11.5.

These exercise the *backend* (`tools/terminal/local.py`), not the `terminal` tool, which lands in
M2. Every platform fact from the audit is asserted here so a regression is a failing test rather
than a misdiagnosed quoting bug: the temp `.ps1` wrapper, `-NoProfile -File`, `$LASTEXITCODE`, UTF-8
child output, ANSI stripping, `taskkill /T`, and no leaked temp files.

Cases 7 and 16 carry the `flaky` quarantine label with a documented tolerance;
`pytest-rerunfailures` is deliberately not installed, so a failure here is investigated, not masked.
Case 16 is also `slow` because it spawns 100 processes.

Cases 12 and 14 straddle the M1/M2 line: `search_files` and `apply_patch` land in M2. Case 12
asserts the capability probe and the Python fallback's hit shape now, comparing against `rg` when it
is installed. Case 14 asserts that a CRLF file survives a PowerShell read/write round-trip; the
"minimal diff" half is asserted in M2 when `apply_patch` exists (PLAN.md §11.5).
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest

from hermes.config.loader import environment
from hermes.core.clock import SystemClock
from hermes.core.logging import NullLogger
from hermes.tools.sandbox import HARD_PATH_LIMIT, RootedPathPolicy
from hermes.tools.terminal.base import DEFAULT_MAX_OUTPUT_BYTES, UnknownTerminalSession
from hermes.tools.terminal.local import LocalTerminalBackend

pytestmark = [
    pytest.mark.windows,
    pytest.mark.timeout(300),
    pytest.mark.skipif(
        not shutil.which("powershell") and not Path(
            r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
        ).exists(),
        reason="PowerShell 5.1 is required for the terminal acceptance suite",
    ),
]

SYSTEM_SHELL = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")


def shell_path() -> Path:
    found = shutil.which("powershell")
    return Path(found) if found else SYSTEM_SHELL


def make_backend(root: Path, *, temp_dir: Path | None = None) -> LocalTerminalBackend:
    return LocalTerminalBackend(
        shell=shell_path(),
        sandbox=RootedPathPolicy(root),
        clock=SystemClock(),
        logger=NullLogger(),
        temp_dir=temp_dir,
    )


@pytest.fixture
async def project(tmp_path: Path) -> AsyncIterator[tuple[LocalTerminalBackend, Path]]:
    root = tmp_path / "project"
    root.mkdir()
    backend = make_backend(root)
    try:
        yield backend, root
    finally:
        await backend.close()


class RecordingLogger:
    """A `Logger` that remembers warnings, for the 240-character soft limit."""

    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, object]]] = []

    def debug(self, event: str, **fields: object) -> None:
        del event, fields

    def info(self, event: str, **fields: object) -> None:
        del event, fields

    def warning(self, event: str, **fields: object) -> None:
        self.warnings.append((event, fields))

    def error(self, event: str, **fields: object) -> None:
        del event, fields


# ----------------------------------------------------------------------------------------------
# 1-6: the wrapper's correctness
# ----------------------------------------------------------------------------------------------


async def test_1_hello(project: tuple[LocalTerminalBackend, Path]) -> None:
    backend, root = project
    result = await backend.run("Write-Output hello", cwd=root)
    assert result.exit_code == 0
    assert result.stdout.strip() == "hello"
    assert not result.timed_out
    assert result.stderr == ""


async def test_2_exit_3_is_a_result_not_an_exception(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    result = await backend.run("exit 3", cwd=root)
    assert result.exit_code == 3
    assert not result.timed_out
    assert not result.ok


async def test_3_native_exit_code_propagates_through_last_exit_code(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    result = await backend.run("cmd /c exit 5", cwd=root)
    assert result.exit_code == 5


async def test_4_utf8_output_is_decoded_without_error(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    result = await backend.run('Write-Output "h\u00e9llo \u2713"', cwd=root)
    assert result.exit_code == 0
    assert "h\u00e9llo \u2713" in result.stdout


async def test_5_spaced_cwd_and_arguments_are_not_split(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    spaced = root / "dir with space"
    spaced.mkdir()
    result = await backend.run('Write-Output "a b"', cwd=spaced)
    assert result.exit_code == 0
    assert result.stdout.strip() == "a b"


async def test_6_get_location_in_unicode_and_spaced_dir(tmp_path: Path) -> None:
    named = tmp_path / "unicod\u00e9 dir"
    named.mkdir()
    backend = make_backend(named)
    try:
        result = await backend.run("(Get-Location).Path", cwd=named)
    finally:
        await backend.close()
    assert result.exit_code == 0
    assert Path(result.stdout.strip()) == named.resolve()


# ----------------------------------------------------------------------------------------------
# 7-9: timeouts, background sessions, truncation
# ----------------------------------------------------------------------------------------------


@pytest.mark.flaky
async def test_7_timeout_kills_the_tree_without_orphans(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project

    # Phase A: the timeout contract. A cold PowerShell start can take a second, so nothing here
    # depends on the wrapper having spawned anything yet.
    timed = await backend.run("Start-Sleep 30", cwd=root, timeout_s=1.0)
    assert timed.timed_out is True
    assert timed.duration_ms < 7000  # +1.0 s tolerance, plus the 5 s kill grace

    # Phase B: the tree kill. The grandchild proves it is alive by writing `started.txt` before it
    # sleeps, so the kill cannot race the spawn — which is exactly how the first version of this
    # test could pass while leaking, or fail while behaving correctly.
    started = root / "started.txt"
    orphan = root / "orphan.txt"
    session = await backend.start(
        "Start-Process -FilePath cmd.exe "
        "-ArgumentList '/c echo started> started.txt & ping -n 4 127.0.0.1 >nul "
        "& echo orphan> orphan.txt' "
        "-WindowStyle Hidden; Start-Sleep 30",
        cwd=root,
    )
    for _ in range(100):
        if started.exists():
            break
        await asyncio.sleep(0.1)
    assert started.exists(), "the grandchild never started, so the tree kill was not exercised"

    await backend.kill(session)
    await asyncio.sleep(4.0)
    assert not orphan.exists(), "child survived taskkill; an orphan wrote the marker"


async def test_8_background_poll_wait_log_kill(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    session = await backend.start("Start-Sleep 2; Write-Output done", cwd=root)
    early = await backend.poll(session)
    assert early is None or early.exit_code == 0

    finished = await backend.wait(session, timeout_s=20)
    assert finished.exit_code == 0
    assert finished.session_id == session
    assert "done" in finished.stdout

    captured = await backend.log(session)
    assert "done" in captured

    killed = await backend.kill(session)
    assert killed.session_id == session
    with pytest.raises(UnknownTerminalSession):
        await backend.poll(session)


async def test_9_one_megabyte_output_is_truncated(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    result = await backend.run("Write-Output ('x' * 1000000)", cwd=root)
    assert result.exit_code == 0
    assert result.truncated is True
    assert result.output_bytes >= 1_000_000
    assert len(result.stdout.encode("utf-8")) <= DEFAULT_MAX_OUTPUT_BYTES


# ----------------------------------------------------------------------------------------------
# 10-11: sandbox and ANSI stripping
# ----------------------------------------------------------------------------------------------


async def test_10_path_escape_is_refused_before_spawn(
    tmp_path: Path, project: tuple[LocalTerminalBackend, Path]
) -> None:
    backend, root = project
    policy = RootedPathPolicy(root)
    refusal = policy.check(Path("..\\..\\Windows\\win.ini"), mode="exec")
    assert refusal.is_err
    assert refusal.error.code.value == "path_denied"

    escaped = tmp_path / "escaped.txt"
    result = await backend.run("Set-Content -LiteralPath escaped.txt -Value x", cwd=tmp_path)
    assert result.exit_code == 126
    assert "escapes the project root" in result.stderr
    assert not escaped.exists(), "a rejected cwd still spawned a process"


async def test_11_ansi_escapes_are_stripped(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    result = await backend.run(
        '$e=[char]27; Write-Output "$e[31mred$e[0m"', cwd=root
    )
    assert result.exit_code == 0
    assert "\x1b[" not in result.stdout
    assert "red" in result.stdout


# ----------------------------------------------------------------------------------------------
# 12-15: capability, long paths, CRLF, profiles
# ----------------------------------------------------------------------------------------------


def python_search(root: Path, needle: str) -> set[str]:
    """The documented hit shape `path:line:text`, independent of `rg`."""
    hits: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if needle in line:
                hits.add(f"{path.relative_to(root).as_posix()}:{number}:{line}")
    return hits


async def test_12_rg_capability_and_python_fallback_agree(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    (root / "a.txt").write_text("alpha\nneedle here\nbeta\n", encoding="utf-8")
    (root / "b.txt").write_text("nothing to see\n", encoding="utf-8")

    expected = {"a.txt:2:needle here"}
    assert python_search(root, "needle") == expected

    rg = shutil.which("rg")
    if rg is None:
        # Capability gate: the fallback is authoritative, and `hermes doctor` reports the gap.
        assert python_search(root, "needle") == expected
        return

    result = await backend.run(
        f"& '{rg}' --line-number --no-heading --color never needle .", cwd=root
    )
    assert result.exit_code == 0
    found: set[str] = set()
    for line in result.stdout.splitlines():
        relative, number, text = line.split(":", maxsplit=2)
        if relative.startswith(".\\") or relative.startswith("./"):
            relative = relative[2:]
        found.add(f"{relative.replace(chr(92), '/')}:{number}:{text}")
    assert found == expected


def test_13_soft_limit_warns_and_hard_limit_refuses(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    policy = RootedPathPolicy(root)
    prefix = str(policy.root)

    allowed_length = 250
    if len(prefix) + 2 > allowed_length:
        pytest.skip("temporary root is too long to build a 250-character path")
    allowed = Path("a" * (allowed_length - len(prefix) - 1))
    logger = RecordingLogger()
    checked = policy.check(allowed, mode="read", logger=logger)
    assert checked.is_ok
    assert [event for event, _ in logger.warnings] == ["sandbox.path_near_limit"]

    refused_length = HARD_PATH_LIMIT + 2
    if len(prefix) + 2 > refused_length:
        pytest.skip("temporary root is too long to build a 262-character path")
    refused = Path("a" * (refused_length - len(prefix) - 1))
    too_long = policy.check(refused, mode="read")
    assert too_long.is_err
    assert too_long.error.code.value == "path_too_long"
    assert "long paths" in (too_long.error.hint or "").lower()


async def test_14_crlf_survives_a_read_write_round_trip(
    project: tuple[LocalTerminalBackend, Path],
) -> None:
    backend, root = project
    target = root / "crlf.txt"
    original = b"line one\r\nline two\r\nline three\r\n"
    target.write_bytes(original)

    command = (
        "$text = [System.IO.File]::ReadAllText('crlf.txt'); "
        "[System.IO.File]::WriteAllText('crlf.txt', $text, "
        "(New-Object System.Text.UTF8Encoding($false)))"
    )
    result = await backend.run(command, cwd=root)
    assert result.exit_code == 0
    assert target.read_bytes() == original, "CRLF line endings were normalised or a diff appeared"


async def test_15_no_profile_banner_and_argv_contract(
    tmp_path: Path, project: tuple[LocalTerminalBackend, Path]
) -> None:
    backend, root = project
    argv = LocalTerminalBackend.shell_arguments(Path("x.ps1"))
    assert argv[:5] == ("-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File")
    assert "-Command" not in argv

    home = tmp_path / "home"
    profile_dir = home / "Documents" / "WindowsPowerShell"
    profile_dir.mkdir(parents=True)
    (profile_dir / "Microsoft.PowerShell_profile.ps1").write_text(
        "Write-Output BANNER\n", encoding="utf-8-sig"
    )
    env: Mapping[str, str] = {**environment(), "USERPROFILE": str(home), "HOME": str(home)}

    result = await backend.run("Write-Output done", cwd=root, env=env)
    assert "done" in result.stdout
    assert "BANNER" not in result.stdout

    control = await asyncio.to_thread(_run_without_no_profile, root, env)
    assert "BANNER" in control, "the profile was not loadable, so the -NoProfile check is vacuous"


def _run_without_no_profile(root: Path, env: Mapping[str, str]) -> str:
    script = root / "profile-probe.ps1"
    script.write_text("Write-Output done\n", encoding="utf-8-sig")
    try:
        completed = subprocess.run(
            [
                str(shell_path()),
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
            ],
            cwd=str(root),
            env=dict(env),
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=False,
        )
    finally:
        script.unlink(missing_ok=True)
    return completed.stdout.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------------------------
# 16: no temp-file leak
# ----------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.flaky
async def test_16_one_hundred_runs_leak_no_wrapper_scripts(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    backend = make_backend(root, temp_dir=scripts)
    try:
        for index in range(100):
            result = await backend.run("Write-Output ok", cwd=root)
            assert result.exit_code == 0, index
            leftovers = list(scripts.glob("hermes-*.ps1"))
            assert leftovers == [], f"run {index} left {leftovers}"
    finally:
        await backend.close()
