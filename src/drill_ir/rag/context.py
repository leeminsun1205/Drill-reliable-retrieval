"""Bound the prompt and preserve offsets into the indexed article text."""

from collections.abc import Sequence
from dataclasses import dataclass
import json

from .evidence import Evidence, PackedEvidence

Message = dict[str, str]


@dataclass(frozen=True, slots=True)
class ContextBudget:
    context_tokens: int = 8192
    output_tokens: int = 768

    def __post_init__(self) -> None:
        if not 0 < self.output_tokens < self.context_tokens:
            raise ValueError("RAG token limits require 0 < output < context")


@dataclass(frozen=True, slots=True)
class PackedContext:
    messages: tuple[Message, ...]
    evidence: tuple[PackedEvidence, ...]
    dropped_aids: tuple[str, ...]
    estimated_input_tokens: int
    output_tokens: int


def estimate_input_tokens(messages: Sequence[Message]) -> int:
    """Budget using UTF-8 bytes and a reserve for chat-template overhead."""
    return 128 + sum(16 + len(m["role"]) + len(m["content"].encode("utf-8")) for m in messages)


def _prompt_source(span: PackedEvidence) -> dict:
    source = span.source
    return {
        "aid": source.aid,
        "law_id": source.law_id,
        "law_name": source.law_name,
        "article_number": source.article_number,
        "article_title": source.article_title or source.title,
        "is_draft": source.is_draft,
        "text": span.text,
    }


def pack_context(
    question: str,
    evidence: Sequence[Evidence],
    *, instructions: str,
    history: Sequence[Message] = (),
    standalone_question: str | None = None,
    budget: ContextBudget = ContextBudget(),
) -> PackedContext:
    max_input = budget.context_tokens - budget.output_tokens
    spans: list[PackedEvidence] = []
    dropped: list[str] = []
    history_used: list[Message] = []
    request = {"question": question}
    if standalone_question and standalone_question != question:
        request["standalone_question"] = standalone_question

    def messages(packed: Sequence[PackedEvidence]) -> tuple[Message, ...]:
        content = json.dumps({**request, "evidence": [_prompt_source(span) for span in packed]}, ensure_ascii=False)
        return ({"role": "system", "content": instructions}, *history_used, {"role": "user", "content": content})

    if estimate_input_tokens(messages(())) > max_input:
        return PackedContext((), (), tuple(dict.fromkeys(item.aid for item in evidence)), 0, budget.output_tokens)

    for source in evidence:
        if not source.aid or any(span.source.aid == source.aid for span in spans):
            continue
        start, end = source.chunk_start, source.chunk_end
        if start is None or end is None:
            start, end = 0, len(source.text)
        if not 0 <= start < end <= len(source.text) or not source.text[start:end].strip():
            dropped.append(source.aid)
            continue
        low, high = start, end
        while low < high:
            middle = (low + high + 1) // 2
            candidate = PackedEvidence(source, start, middle)
            if estimate_input_tokens(messages([*spans, candidate])) <= max_input:
                low = middle
            else:
                high = middle - 1
        if low > start and source.text[start:low].strip():
            spans.append(PackedEvidence(source, start, low))
        else:
            dropped.append(source.aid)

    # Keep the newest complete turns that fit after evidence selection.
    for end in range(len(history), 1, -2):
        pair = list(history[end - 2:end])
        if [message["role"] for message in pair] != ["user", "assistant"]:
            raise ValueError("Generation history must contain user/assistant pairs")
        history_used[:0] = pair
        if estimate_input_tokens(messages(spans)) > max_input:
            del history_used[:2]
            break
    packed = messages(spans)
    return PackedContext(packed, tuple(spans), tuple(dropped), estimate_input_tokens(packed), budget.output_tokens)
