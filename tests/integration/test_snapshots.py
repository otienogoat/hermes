"""Snapshot tests: prompts, tool schemas, shell invocation, and event sequences (PLAN.md §11.4).

A snapshot is a reviewed artefact, not a generated fixture. `pytest --snapshot-update` rewrites the
files and the diff is the review. The shell snapshot exists so that changing `powershell.exe -File`
to `-Command` is a visible diff rather than a quoting bug found in production.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hermes.agent.approval import ApprovalPolicy
from hermes.config.defaults import default_config
from hermes.context.prompt import PromptContext, SystemPromptBuilder
from hermes.core.events import AgentEvent
from hermes.llm.fake import ScriptedCall, TurnScript
from hermes.llm.tokens import HeuristicCounter
from hermes.tools.presets import ToolPreset
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.terminal.local import (
    SCRIPT_SUFFIX,
    TEMP_PREFIX,
    WRAPPER_FOOTER,
    WRAPPER_HEADER,
    LocalTerminalBackend,
)
from tests.helpers import build_harness, discover
from tests.snapshot_support import assert_json, assert_text

GENERATED_ID = re.compile(r"^(ses|trn|evt)_[0-9a-f]{23}$")
SNAPSHOT_CWD = Path("/hermes-snapshot")
PROMPT_PROFILES = {
    "tiny": 8_192,
    "small": 16_384,
    "medium": 32_768,
    "large": 262_144,
}
PROMPT_BUDGETS = {"stable": 1_200, "context": 800, "volatile": 300}


# ----------------------------------------------------------------------------------------------
# prompts
# ----------------------------------------------------------------------------------------------


def prompt_context(tools: tuple[str, ...] = ("read_file", "todo_list")) -> PromptContext:
    return PromptContext(
        cwd="C:/project",
        platform="windows",
        shell="powershell",
        today="2026-01-01",
        iteration=1,
        todos=("read the file", "run the tests"),
        available_tools=tools,
    )


def resolve_tools(name: str) -> tuple[tuple[str, ...], int, int]:
    """The profile's toolset, so the prompt snapshot covers the schema budget too (§10.1)."""
    window = PROMPT_PROFILES[name]
    profile = default_config().profile("fake").model_copy(update={"context_window": window})
    resolver = ToolsetResolver(discover(), HeuristicCounter())
    resolution = resolver.resolve(
        preset=ToolPreset("coding"), profile=profile, context_tokens=window
    )
    return resolution.names, resolution.schema_tokens, resolution.budget_tokens


@pytest.mark.parametrize("name", tuple(PROMPT_PROFILES), ids=lambda item: item)
def test_prompt_snapshot(request: pytest.FixtureRequest, name: str) -> None:
    builder = SystemPromptBuilder()
    counter = HeuristicCounter()
    names, schema_tokens, schema_budget = resolve_tools(name)
    ctx = prompt_context(names)
    stable = builder.stable()
    context = builder.context(ctx)
    volatile = builder.volatile(ctx)

    assert counter.count(stable) <= PROMPT_BUDGETS["stable"]
    assert counter.count(context) <= PROMPT_BUDGETS["context"]
    assert counter.count(volatile) <= PROMPT_BUDGETS["volatile"]
    assert schema_tokens <= schema_budget

    assert_json(
        request,
        f"prompts/{name}.json",
        {
            "window": PROMPT_PROFILES[name],
            "budgets": PROMPT_BUDGETS,
            "tools": {
                "names": list(names),
                "schema_tokens": schema_tokens,
                "schema_budget": schema_budget,
            },
            "tokens": {
                "stable": counter.count(stable),
                "context": counter.count(context),
                "volatile": counter.count(volatile),
            },
            "stable": stable,
            "context": context,
            "volatile": volatile,
        },
    )


# ----------------------------------------------------------------------------------------------
# tool schemas
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(discover().names()), ids=lambda item: item)
def test_tool_schema_snapshot(request: pytest.FixtureRequest, name: str) -> None:
    catalog = discover()
    schemas = catalog.specs([name], detail="full")
    assert len(schemas) == 1, f"{name} is unavailable to the fake probe"
    schema = schemas[0]

    parameters = dict(schema.parameters)
    assert parameters.get("type") == "object"
    assert parameters.get("additionalProperties") is False

    assert_json(request, f"tools/{name}.json", schema.to_dict())


# ----------------------------------------------------------------------------------------------
# shell invocation
# ----------------------------------------------------------------------------------------------


def test_shell_invocation_snapshot(request: pytest.FixtureRequest) -> None:
    script = Path("hermes-test.ps1")
    arguments = LocalTerminalBackend.shell_arguments(script)

    assert arguments[:5] == (
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    )
    assert "-Command" not in arguments
    assert WRAPPER_FOOTER.strip().endswith("exit $LASTEXITCODE")
    assert "OutputEncoding" in WRAPPER_HEADER
    assert "UTF8Encoding" in WRAPPER_HEADER

    assert_json(
        request,
        "shell_invocation.json",
        {
            "arguments": list(arguments),
            "temp_prefix": TEMP_PREFIX,
            "script_suffix": SCRIPT_SUFFIX,
            "wrapper": {
                "header_lines": WRAPPER_HEADER.strip().splitlines(),
                "footer_lines": WRAPPER_FOOTER.strip().splitlines(),
            },
        },
    )


# ----------------------------------------------------------------------------------------------
# event sequences
# ----------------------------------------------------------------------------------------------


def _normalize(value: object, cwd: str) -> object:
    if isinstance(value, dict):
        return {
            key: _normalize(item, cwd)
            for key, item in value.items()
            if key not in {"event_id", "session_id", "turn_id", "ts"}
        }
    if isinstance(value, list):
        return [_normalize(item, cwd) for item in value]
    if isinstance(value, str):
        text = value.replace(cwd, "<cwd>")
        if GENERATED_ID.match(text):
            return f"<{text.split('_')[0]}_id>"
        return text
    return value


def _event_lines(events: list[AgentEvent], cwd: Path) -> str:
    resolved = str(cwd.resolve())
    lines = [
        json.dumps(
            {
                "seq": event.seq,
                "type": event.type.value,
                "payload": _normalize(event.payload.to_dict(), resolved),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for event in events
    ]
    return "\n".join(lines) + "\n"


@pytest.mark.windows
async def test_event_sequence_snapshot_text_turn(request: pytest.FixtureRequest) -> None:
    harness = build_harness(SNAPSHOT_CWD, [TurnScript(text="hello there", chunk_size=4)])
    events = await harness.send("hi")
    assert_text(request, "events/text_turn.jsonl", _event_lines(events, SNAPSHOT_CWD))


@pytest.mark.windows
async def test_event_sequence_snapshot_tool_turn(request: pytest.FixtureRequest) -> None:
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "todo_list", {"action": "write", "items": ["a"]}, call_id="cal_1"
                ),
            )
        ),
        TurnScript(text="done"),
    ]
    harness = build_harness(SNAPSHOT_CWD, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("go")
    assert_text(request, "events/tool_turn.jsonl", _event_lines(events, SNAPSHOT_CWD))
