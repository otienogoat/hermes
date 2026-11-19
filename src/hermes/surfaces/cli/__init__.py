"""Command-line surface. Rendering and interaction only; wiring lives in `hermes/main.py`."""

from hermes.surfaces.cli.surface import CliSurface, event_line

__all__ = ["CliSurface", "event_line"]
