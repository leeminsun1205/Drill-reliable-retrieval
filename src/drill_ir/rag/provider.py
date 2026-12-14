"""Text generation interface and an OpenAI-compatible streaming adapter."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import math
import os
from time import monotonic
from typing import Protocol

from .context import Message


class IncompleteGeneration(Exception):
    """The backend terminated without a complete answer."""


class GenerationProvider(Protocol):
    def stream(self, messages: Sequence[Message], *, max_output_tokens: int) -> Iterator[str]: ...


@dataclass(frozen=True, slots=True)
class OpenAICompatibleProvider:
    model: str
    api_key: str = field(repr=False)
    base_url: str = ""
    timeout_seconds: float = 45.0

    def __post_init__(self) -> None:
        if not self.model or not self.api_key:
            raise RuntimeError("Generation requires OPENAI_MODEL and OPENAI_API_KEY")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("DRILL_RAG_TIMEOUT_SECONDS must be positive and finite")

    @classmethod
    def from_env(cls) -> "OpenAICompatibleProvider":
        return cls(
            model=os.environ.get("OPENAI_MODEL", "").strip(),
            api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            timeout_seconds=float(os.environ.get("DRILL_RAG_TIMEOUT_SECONDS", "45")),
        )

    def stream(self, messages: Sequence[Message], *, max_output_tokens: int) -> Iterator[str]:
        from openai import OpenAI

        options = {"api_key": self.api_key, "timeout": self.timeout_seconds, "max_retries": 0}
        if self.base_url:
            options["base_url"] = self.base_url
        deadline = monotonic() + self.timeout_seconds
        completed = False
        with OpenAI(**options) as client:
            with client.chat.completions.create(
                model=self.model, messages=list(messages), max_tokens=max_output_tokens, stream=True,
            ) as stream:
                for event in stream:
                    if monotonic() >= deadline:
                        raise TimeoutError("Generation exceeded its deadline")
                    if not event.choices:
                        continue
                    choice = event.choices[0]
                    finish = getattr(choice, "finish_reason", None)
                    if finish is not None and finish != "stop":
                        raise IncompleteGeneration(f"Generation finished with {finish!r}")
                    if piece := choice.delta.content:
                        yield piece
                    completed |= finish == "stop"
        if not completed:
            raise IncompleteGeneration("Generation ended without a stop event")
