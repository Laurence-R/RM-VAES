"""Progress reporting shared by the export CLIs and the page servers."""

from __future__ import annotations

from collections.abc import Callable

ProgressCallback = Callable[[int, int, str], None]
"""``(done, total, message)`` callback the server uses to update its poll state."""

FAILURE_PREFIX = "無法開始"
"""Messages that start with this mark a run that stopped before writing."""


def report(on_progress: ProgressCallback | None, done: int, total: int, message: str) -> None:
    """Print a step and forward it to the page when a callback is attached.

    Args:
        on_progress: Optional ``(done, total, message)`` callback.
        done: Steps finished so far.
        total: Step count for this run.
        message: Short description of the current step.
    """
    print(message, flush=True)
    if on_progress is not None:
        on_progress(done, total, message)


def print_skip(problems: list[str], note: str) -> None:
    """Print why the export stopped, without writing a manifest.

    Args:
        problems: Reasons collected before inference.
        note: First line, saying what the page keeps showing.
    """
    print(note)
    for problem in problems:
        print(problem)
