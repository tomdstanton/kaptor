r"""`ContextVar`-scoped step timing and progress reporting ([`StepEvent`][kaptor.events.StepEvent]).

Provides a lightweight, zero-CLI-dependency event channel shared across domain modules
([`kaptor.db.manager`][kaptor.db.manager], [`kaptor.pipeline`][kaptor.pipeline], [`kaptor.tsv`][kaptor.tsv]) and
[`kaptor.cli`][kaptor.cli] so domain code reports step timings and progress ticks without
importing optional CLI packages.
"""

import time
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import field
from typing import Any, ClassVar, Self, final

from baclib.struct import Struct


@final
class _NoopProgress:
    r"""Zero-allocation inactive progress handle returned when no CLI progress factory is bound."""

    __slots__ = ()
    enabled: ClassVar[bool] = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def update(
        self,
        completed: int | None = None,
        *,
        advance: int = 0,
        total: int | None = None,
        description: str | None = None,
    ) -> None:
        del completed, advance, total, description


class StepEvent(Struct):
    r"""`ContextVar`-scoped timing record and progress-bar bridge emitted across pipeline steps.

    Attributes:
        step: Short name of the completed step (for example `"sieve"`, `"screen"`, `"type"`,
            or `"assemble"`).
        elapsed_s: Active wall-clock runtime of the step in seconds.
        metrics: Mapping of summary counts recorded for the step.
    """

    _ACTIVE: ClassVar[ContextVar[Callable[[StepEvent], None] | None]] = ContextVar(
        "kaptor_active_step_listener", default=None
    )
    _PROGRESS: ClassVar[ContextVar[Callable[[str, int | None, str, bool], AbstractContextManager[Any]] | None]] = (
        ContextVar("kaptor_active_progress_factory", default=None)
    )
    _STDIN_WAIT_S: ClassVar[ContextVar[float]] = ContextVar("kaptor_stdin_wait_s", default=0.0)
    _NOOP: ClassVar[_NoopProgress] = _NoopProgress()

    step: str
    elapsed_s: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        r"""Convert this timing record into a plain JSON-serializable dictionary."""
        return {
            "step": self.step,
            "elapsed_s": round(self.elapsed_s, 6),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def reset_stdin_wait(cls) -> None:
        r"""Reset accumulated `stdin` upstream pipe wait time for the current command."""
        cls._STDIN_WAIT_S.set(0.0)

    @classmethod
    def stdin_wait_s(cls) -> float:
        r"""Return cumulative upstream `stdin` read-wait seconds recorded in the current context."""
        return cls._STDIN_WAIT_S.get()

    @classmethod
    def record_stdin_wait(cls, seconds: float) -> None:
        r"""Add blocked `stdin` read duration (`seconds`) to the current context accumulator."""
        cls._STDIN_WAIT_S.set(cls._STDIN_WAIT_S.get() + seconds)

    @classmethod
    def active_elapsed_s(cls, t0: float, *, wait0: float = 0.0) -> float:
        r"""Return elapsed seconds since `t0` excluding time blocked reading upstream `stdin`."""
        waited = max(0.0, cls._STDIN_WAIT_S.get() - wait0)
        return round(max(0.0, time.perf_counter() - t0 - waited), 6)

    @classmethod
    @contextmanager
    def listen(
        cls,
        callback: Callable[[StepEvent], None] | None,
        *,
        progress: Callable[[str, int | None, str, bool], AbstractContextManager[Any]] | None = None,
    ) -> Generator[None]:
        r"""Bind `callback` and optional `progress` factory as active listeners within this `with` block."""
        tok_cb = cls._ACTIVE.set(callback)
        tok_pr = cls._PROGRESS.set(progress)
        try:
            yield
        finally:
            cls._PROGRESS.reset(tok_pr)
            cls._ACTIVE.reset(tok_cb)

    @classmethod
    def has_listener(cls) -> bool:
        r"""Return whether an active CLI step callback or progress factory is bound."""
        return cls._ACTIVE.get() is not None or cls._PROGRESS.get() is not None

    @classmethod
    def progress(
        cls,
        step: str,
        *,
        total: int | None = None,
        unit: str = "",
        streaming_stdin: bool = False,
    ) -> AbstractContextManager[Any]:
        r"""Open a transient progress scope when an interactive CLI progress factory is bound."""
        factory = cls._PROGRESS.get()
        return cls._NOOP if factory is None else factory(step, total, unit, streaming_stdin)

    @classmethod
    def emit(
        cls,
        step: str,
        t0: float,
        metrics: Mapping[str, Any],
        *,
        wait0: float | None = None,
    ) -> None:
        r"""Emit a [`StepEvent`][kaptor.events.StepEvent] timed from `t0` to the active listener, if any."""
        callback = cls._ACTIVE.get()
        if callback is not None:
            elapsed = time.perf_counter() - t0 if wait0 is None else cls.active_elapsed_s(t0, wait0=wait0)
            callback(cls(step=step, elapsed_s=elapsed, metrics=dict(metrics)))
