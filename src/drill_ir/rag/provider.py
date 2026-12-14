"""Generation contracts and LangChain's OpenAI-compatible chat adapter."""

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
class LangChainOpenAICompatibleProvider:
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
    def from_env(cls) -> "LangChainOpenAICompatibleProvider":
        return cls(
            model=os.environ.get("OPENAI_MODEL", "").strip(),
            api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            timeout_seconds=float(os.environ.get("DRILL_RAG_TIMEOUT_SECONDS", "45")),
        )

    def stream(self, messages: Sequence[Message], *, max_output_tokens: int) -> Iterator[str]:
        model = _chat_model(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            timeout_seconds=self.timeout_seconds,
        )
        deadline = monotonic() + self.timeout_seconds
        completed = False
        for chunk in model.stream(_to_langchain_messages(messages), max_tokens=max_output_tokens):
            if monotonic() >= deadline:
                raise TimeoutError("Generation exceeded its deadline")
            finish = chunk.response_metadata.get("finish_reason")
            if finish is not None and finish != "stop":
                raise IncompleteGeneration(f"Generation finished with {finish!r}")
            if piece := _text_content(chunk.content):
                yield piece
            completed |= finish == "stop"
        if not completed:
            raise IncompleteGeneration("Generation ended without a stop event")


# Keep the prior import name available to external callers during migration.
OpenAICompatibleProvider = LangChainOpenAICompatibleProvider


def invoke_chat_model(messages: Sequence[Message], *, timeout_seconds: float) -> str:
    """Invoke the configured LangChain chat model for non-streaming demo steps."""
    model_name = os.environ.get("OPENAI_MODEL", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not model_name or not api_key:
        raise RuntimeError("Chat model requires OPENAI_MODEL and OPENAI_API_KEY")
    model = _chat_model(
        model=model_name,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
        timeout_seconds=timeout_seconds,
    )
    response = model.invoke(_to_langchain_messages(messages))
    text = _text_content(response.content)
    if not text.strip():
        raise IncompleteGeneration("Generation returned empty content")
    return text


def _chat_model(*, model: str, api_key: str, base_url: str, timeout_seconds: float):
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as error:
        raise RuntimeError(
            "LangChain chat support is missing; install the project with the [demo] extra"
        ) from error
    options = {
        "model": model,
        "api_key": api_key,
        "timeout": timeout_seconds,
        "max_retries": 0,
    }
    if base_url:
        options["base_url"] = base_url
    return ChatOpenAI(**options)


def _to_langchain_messages(messages: Sequence[Message]):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    message_types = {
        "system": SystemMessage,
        "user": HumanMessage,
        "assistant": AIMessage,
    }
    converted = []
    for message in messages:
        role = message["role"]
        try:
            message_type = message_types[role]
        except KeyError as error:
            raise ValueError(f"Unsupported chat message role: {role}") from error
        converted.append(message_type(content=message["content"]))
    return converted


def _text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""
