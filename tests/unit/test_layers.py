"""Architecture invariants, enforced by reading the source.

These are cheap tests with a high payoff: an upward import or a leaked model id is exactly the class
of drift that makes a layered design decay (AGENTS.md Rules 3, 8, 12; Mistakes 4 and 5).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "hermes"

# Higher ranks may import lower ranks, never the reverse.
RANK = {
    "core": 0,
    "config": 1,
    "llm": 2,
    "tools": 3,
    "context": 4,
    "session": 4,
    "agent": 5,
    "surfaces": 6,
}


def source_files() -> list[Path]:
    return sorted(path for path in SRC.rglob("*.py") if path.is_file())


def layer_of(path: Path) -> str:
    relative = path.relative_to(SRC)
    return relative.parts[0] if len(relative.parts) > 1 else "root"


def hermes_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names if alias.name.startswith("hermes"))
        elif isinstance(node, ast.ImportFrom) and node.module is not None and (
            node.module.startswith("hermes")
        ):
            modules.append(node.module)
    return modules


def imported_layer(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) < 2:
        return None
    return parts[1]


@pytest.mark.parametrize("path", source_files(), ids=lambda path: str(path.relative_to(SRC)))
def test_no_upward_imports(path: Path) -> None:
    own = layer_of(path)
    if own in {"root", "surfaces"}:
        # `main.py` is the composition root; a surface module may use `surfaces.base`.
        return
    for module in hermes_imports(path):
        other = imported_layer(module)
        assert other != "surfaces", f"{path.name} must not import the surface layer: {module}"
        if other is None or other not in RANK:
            continue
        assert RANK[other] <= RANK[own], (
            f"{path.relative_to(SRC)} (layer {own}) imports {module} (layer {other})"
        )


@pytest.mark.parametrize("path", source_files(), ids=lambda path: str(path.relative_to(SRC)))
def test_surfaces_do_not_import_business_layers(path: Path) -> None:
    if layer_of(path) != "surfaces":
        return
    forbidden = {"llm", "tools", "session", "context"}
    for module in hermes_imports(path):
        assert imported_layer(module) not in forbidden, (
            f"surfaces must render, not decide: {path.name} imports {module}"
        )


def test_no_model_literal_outside_config() -> None:
    for path in source_files():
        relative = path.relative_to(SRC)
        if relative.parts[0] == "config":
            continue
        text = path.read_text(encoding="utf-8")
        assert "north-mini-code" not in text, f"model id leaked into {relative}"
        assert "openrouter.ai/" not in text, f"base URL leaked into {relative}"


def test_environment_is_read_only_in_config() -> None:
    for path in source_files():
        relative = path.relative_to(SRC)
        if relative.parts[0] == "config":
            continue
        assert "os.environ" not in path.read_text(encoding="utf-8"), (
            f"{relative} reads the environment; inject it from config instead"
        )


def test_no_wall_clock_outside_core_clock() -> None:
    for path in source_files():
        if path.name == "clock.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "datetime.now(" not in text, f"{path.name} reads the wall clock"
        assert "date.today(" not in text, f"{path.name} reads the wall clock"


def test_no_print_outside_surfaces() -> None:
    """`print()` is banned; `main.py` is the CLI and writes through `rich`, not stdout."""
    for path in source_files():
        if layer_of(path) == "surfaces":
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])print\(", text), (
            f"{path.name} calls the builtin print"
        )


def test_no_time_sleep_outside_clock() -> None:
    for path in source_files():
        if path.name == "clock.py":
            continue
        assert "time.sleep(" not in path.read_text(encoding="utf-8"), f"{path.name} sleeps"
