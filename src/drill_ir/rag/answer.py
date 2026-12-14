"""Check answer quotes against the evidence actually provided to the model."""

from collections.abc import Callable
from dataclasses import dataclass
import re

from .context import PackedContext
from .provider import GenerationProvider, IncompleteGeneration

ABSTENTION = "Tôi chưa tìm được đủ căn cứ trong các đoạn văn bản đã truy xuất để trả lời câu hỏi này."
_MARKER = re.compile(r"\[aid\s*=[^\]\r\n]*(?:\]|(?=$|[\r\n]))", re.IGNORECASE)
_QUOTED = re.compile(r'(?:“([^“”]+)”|"([^\"]+)")\s*\Z')
_AID = re.compile(r"\[aid=([^\s\[\]]+)\]")


@dataclass(frozen=True, slots=True)
class Citation:
    aid: str
    quote: str
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    citations: tuple[Citation, ...] = ()
    reason: str | None = None


def verify_answer(text: str, context: PackedContext) -> Answer:
    by_aid = {span.source.aid: span for span in context.evidence}
    citations = []
    markers = list(_MARKER.finditer(text))
    if not markers:
        return Answer(ABSTENTION, reason="no_citation")
    prior_end = 0
    for marker in markers:
        aid_match = _AID.fullmatch(marker.group())
        quote_match = _QUOTED.search(text[prior_end:marker.start()])
        prior_end = marker.end()
        if aid_match is None or quote_match is None or text.startswith("(", marker.end()):
            return Answer(ABSTENTION, reason="invalid_citation_format")
        aid = aid_match[1]
        span = by_aid.get(aid)
        if span is None:
            return Answer(ABSTENTION, reason="aid_outside_context")
        quote = quote_match[1] or quote_match[2]
        index = span.text.find(quote) if any(char.isalnum() for char in quote) else -1
        if index < 0:
            return Answer(ABSTENTION, reason="quote_outside_context")
        citations.append(Citation(aid, quote, span.start + index, span.start + index + len(quote)))
    return Answer(text.strip(), tuple(citations))


def generate_answer(
    context: PackedContext, provider: GenerationProvider,
    *, on_first_delta: Callable[[], None] | None = None,
) -> Answer:
    if not context.evidence:
        return Answer(ABSTENTION, reason="no_context")
    parts = []
    try:
        for piece in provider.stream(context.messages, max_output_tokens=context.output_tokens):
            if piece:
                if not parts and on_first_delta is not None:
                    on_first_delta()
                parts.append(piece)
    except IncompleteGeneration:
        return Answer(ABSTENTION, reason="incomplete_generation")
    return verify_answer("".join(parts), context)
