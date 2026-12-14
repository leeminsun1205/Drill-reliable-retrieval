"""Request-local wall clocks for interactive inference diagnostics."""

from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic


def elapsed_ms(started: float) -> float:
    return round((monotonic() - started) * 1000, 3)


class ChatTiming:
    def __init__(self) -> None:
        self.started = monotonic()
        self.stages: dict[str, float] = {}
        self.first_answer_delta_ms: float | None = None
        self.generation_first_delta_ms: float | None = None
        self.provider_first_delta_ms: float | None = None

    def record(self, stage: str, started: float) -> None:
        self.stages[stage] = elapsed_ms(started)

    @contextmanager
    def measure(self, stage: str) -> Iterator[float]:
        started = monotonic()
        try:
            yield started
        finally:
            self.record(stage, started)

    def mark_answer_delta(self, generation_started: float) -> None:
        if self.first_answer_delta_ms is None:
            self.first_answer_delta_ms = elapsed_ms(self.started)
            self.generation_first_delta_ms = elapsed_ms(generation_started)

    def mark_provider_delta(self, generation_started: float) -> None:
        self.provider_first_delta_ms = elapsed_ms(generation_started)

    def snapshot(self) -> dict:
        return {
            "total_ms": elapsed_ms(self.started),
            "first_answer_delta_ms": self.first_answer_delta_ms,
            "generation_first_delta_ms": self.generation_first_delta_ms,
            "provider_first_delta_ms": self.provider_first_delta_ms,
            "stages_ms": dict(self.stages),
        }
