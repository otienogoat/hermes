"""Policy selection for `execute_code`: the one place the tool asks "how?".

Selection is a `Result` for the same reason terminal selection is (AGENTS.md Rule 6): a missing
Docker client is an expected condition that becomes an `unavailable` tool failure naming the binary,
not a crash mid-turn. `which` is injectable so a unit test pins the decision without touching this
machine's `PATH`.

Defaults are Docker. `subprocess` is an explicit opt-in because its audit hook is defence in depth,
not a security boundary (PLAN.md Q6).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from hermes.config.models import CodeConfig, ToolConfig
from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.core.result import Err, Ok, Result
from hermes.tools.code.docker_policy import DockerPolicy
from hermes.tools.code.policy import CodePolicy
from hermes.tools.code.subprocess_policy import SubprocessPolicy
from hermes.tools.spec import ToolErrorCode, ToolFailure

Which = Callable[[str], str | None]


def build_code_policy(
    config: ToolConfig,
    *,
    clock: Clock,
    logger: Logger,
    which: Which = shutil.which,
) -> Result[CodePolicy, ToolFailure]:
    """Construct the configured policy, or explain which binary is missing."""
    selection = config.code
    if selection.backend == "subprocess":
        return Ok(SubprocessPolicy(clock=clock, logger=logger))
    return _docker(selection, clock=clock, logger=logger, which=which)


def code_label(config: ToolConfig) -> str:
    """A short, config-only description for metadata and `hermes doctor`."""
    selection = config.code
    if selection.backend == "subprocess":
        return "subprocess"
    return f"docker:{selection.docker_image}"


def _docker(
    selection: CodeConfig,
    *,
    clock: Clock,
    logger: Logger,
    which: Which,
) -> Result[CodePolicy, ToolFailure]:
    found = which("docker")
    if found is None:
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                "docker not found",
                hint=(
                    "install Docker Desktop, or set tools.code.backend: subprocess "
                    "(defence in depth, not a sandbox)"
                ),
            )
        )
    return Ok(
        DockerPolicy(
            image=selection.docker_image,
            clock=clock,
            logger=logger,
            executable=Path(found),
            tmp_size_mb=selection.tmp_size_mb,
        )
    )
