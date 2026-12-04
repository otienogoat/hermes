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
    "memory": 2,  # protocol + projections; `tools/` may consume it, it may not see `session/`
    "tools": 3,
    "extensions": 3,  # beside tools: it imports tools.base and tools calls it to load plugins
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


def test_no_layer_below_llm_imports_llm() -> None:
    """PLAN.md §1.1: the shared vocabulary is in `core/`, so nothing needs a sideways `llm/` import.

    This is the check that keeps Fix A fixed: `core/messages.py` and `core/tokens.py` exist
    precisely so `config/`, `tools/`, `context/` and `session/` never import `llm/`. If a type moves
    back into `llm/`, this test names the offending module instead of letting the layer map rot.
    """
    for path in source_files():
        if layer_of(path) not in {"config", "tools", "context", "session"}:
            continue
        for module in hermes_imports(path):
            assert not module.startswith("hermes.llm"), (
                f"{path.relative_to(SRC)} imports {module}; import from core/ instead"
            )


def test_core_imports_nothing_above_it() -> None:
    """`core/` is L0: stdlib and pydantic only, never another `hermes` layer."""
    for path in source_files():
        if layer_of(path) != "core":
            continue
        for module in hermes_imports(path):
            assert module.startswith("hermes.core"), (
                f"{path.relative_to(SRC)} imports {module}; core/ must not depend on any layer"
            )


def test_context_does_not_import_tools() -> None:
    """Tool selection is orchestration: the loop resolves the toolset and injects the schemas.

    `ContextManager.build()` takes `Sequence[ToolSchema]`, so `context/` never reads the catalog
    (PLAN.md §1.1, §5.4). This is a stricter statement than the rank check, which would allow the
    sideways edge because both layers share a rank.
    """
    for path in source_files():
        if layer_of(path) != "context":
            continue
        for module in hermes_imports(path):
            assert not module.startswith("hermes.tools"), (
                f"{path.relative_to(SRC)} imports {module}; pass schemas in from agent/ instead"
            )


def test_no_direct_path_construction() -> None:
    """Mistake 5: a tool must reach the filesystem only through `ToolContext.resolve_path`.

    `tools/base.py` owns the single `Path(raw)` call; builtin tools receive an already-validated
    path. Scanning the AST (not the text) keeps the check honest about comments and strings.
    """
    builtins = SRC / "tools" / "builtin"
    forbidden = {"Path", "open"}
    for path in sorted(builtins.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden, (
                    f"{path.name}:{node.lineno} constructs a path directly; "
                    "use ctx.resolve_path() instead"
                )
            if isinstance(node, ast.Attribute) and node.attr == "path":
                owner = node.value
                if isinstance(owner, ast.Name) and owner.id == "os":
                    raise AssertionError(
                        f"{path.name}:{node.lineno} uses os.path; use ctx.resolve_path() instead"
                    )


def test_no_model_literal_outside_config() -> None:
    """Mistake 4: the model id lives in `LLMProfile.model` and nowhere else.

    A provider's *endpoint* is not a model id: `llm/openrouter.py` owns OpenRouter's base URL by
    design (PLAN.md §4.4), and a profile may override it. Only model identifiers are greppable
    facts that must not be duplicated.
    """
    for path in source_files():
        relative = path.relative_to(SRC)
        if relative.parts[0] == "config":
            continue
        text = path.read_text(encoding="utf-8")
        assert "north-mini-code" not in text, f"model id leaked into {relative}"
        if relative.as_posix() == "llm/openrouter.py":
            continue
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


def test_provider_sdk_is_confined_to_llm() -> None:
    """Rule 3: `agent/`, `tools/`, `context/` and `surfaces/` speak `core.messages`, never openai.

    The transport is the only module allowed to know the provider's object model, which is what
    makes swapping providers an edit in one directory instead of a hunt through the agent.
    """
    for path in source_files():
        if layer_of(path) == "llm":
            continue
        text = path.read_text(encoding="utf-8")
        assert "import openai" not in text and "from openai" not in text, (
            f"{path.relative_to(SRC)} imports the provider SDK; use core.messages instead"
        )


def test_no_mutable_default_arguments() -> None:
    """A list/dict/set default is shared across calls, the class-level bug in function form.

    `field(default_factory=...)` is the supported pattern and is not flagged: only a literal or a
    bare `list()` / `dict()` / `set()` call creates the shared object (AGENTS.md §2).
    """
    mutable_nodes = (ast.List, ast.Dict, ast.Set)
    mutable_calls = {"list", "dict", "set"}
    for path in source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            defaults = [*node.args.defaults, *node.args.kw_defaults]
            for default in defaults:
                if default is None:
                    continue
                if isinstance(default, mutable_nodes):
                    raise AssertionError(
                        f"{path.relative_to(SRC)}:{node.lineno} has a mutable default"
                    )
                if (
                    isinstance(default, ast.Call)
                    and isinstance(default.func, ast.Name)
                    and default.func.id in mutable_calls
                ):
                    raise AssertionError(
                        f"{path.relative_to(SRC)}:{node.lineno} builds a mutable default"
                    )
