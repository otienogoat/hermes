"""M2 acceptance (PLAN.md §0.5): edit a file and run a test command until it is green.

This is the milestone criterion expressed end to end with the real `terminal`, `apply_patch`, and
sandbox code, driven by a scripted transport. Nothing here is mocked except the model: the first
test run really fails, the patch really edits the file, and the second run really passes.

Approval is `allow` because the harness is non-interactive; the point is the unattended loop, not
the approval UI, which has its own tests.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from hermes.agent.approval import ApprovalPolicy
from hermes.core.events import SessionEnded, ToolFailed, ToolResult
from hermes.llm.fake import ScriptedCall, TurnScript
from tests.helpers import build_harness, wide_profile

pytestmark = [
    pytest.mark.windows,
    pytest.mark.timeout(120),
    pytest.mark.skipif(
        not shutil.which("powershell"),
        reason="PowerShell 5.1 is required for the M2 acceptance run",
    ),
]

CALC = """\
def add(a, b):
    return a - b
"""

TEST = """\
from calc import add

assert add(2, 3) == 5
"""


def run_command() -> str:
    # `-B` keeps the test deterministic: the patch below replaces `a - b` with `a + b`, which is the
    # same byte length, and CPython validates a `.pyc` by (mtime in whole seconds, size). Without
    # `-B` a second run inside the same second reuses the first run's bytecode and the file under
    # test is silently the old one. This is a platform hazard, not a property of the tool.
    return f"& '{sys.executable}' -B test_calc.py"


async def test_agent_patches_a_failing_file_and_runs_the_test_green(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(CALC, encoding="utf-8", newline="")
    (tmp_path / "test_calc.py").write_text(TEST, encoding="utf-8", newline="")

    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "terminal",
                    {"command": run_command(), "timeout_s": 60.0},
                    call_id="cal_run_before",
                ),
            )
        ),
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "apply_patch",
                    {
                        "edits": [
                            {
                                "path": "calc.py",
                                "old_text": "    return a - b\n",
                                "new_text": "    return a + b\n",
                            }
                        ]
                    },
                    call_id="cal_fix",
                ),
            )
        ),
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "terminal",
                    {"command": run_command(), "timeout_s": 60.0},
                    call_id="cal_run_after",
                ),
            )
        ),
        TurnScript(text="The test is green."),
    ]

    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(default="allow"),
        profile=wide_profile(),
    )
    events = await harness.send("Make test_calc.py pass.")

    failures = [event.payload for event in events if isinstance(event.payload, ToolFailed)]
    assert failures == [], f"a tool failed: {[failure.message for failure in failures]}"

    results = [event.payload for event in events if isinstance(event.payload, ToolResult)]
    by_call = {result.call_id: result for result in results}
    assert set(by_call) == {"cal_run_before", "cal_fix", "cal_run_after"}

    assert "exit_code: 1" in by_call["cal_run_before"].content
    assert by_call["cal_fix"].ok
    assert "exit_code: 0" in by_call["cal_run_after"].content

    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == CALC.replace(
        "a - b", "a + b"
    )
    ended = [event.payload for event in events if isinstance(event.payload, SessionEnded)]
    assert ended, "the unattended run produced no SESSION_ENDED event"
