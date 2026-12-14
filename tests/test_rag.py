import json

import pytest

from drill_ir.rag.answer import ABSTENTION, generate_answer, verify_answer
from drill_ir.rag.context import ContextBudget, pack_context
from drill_ir.rag.evidence import Evidence
from drill_ir.rag.provider import IncompleteGeneration


def test_pack_prioritizes_evidence_and_keeps_exact_offsets_within_budget():
    prefix = "Không liên quan. " * 100
    body = prefix + 'Phần được truy xuất. "' + "Tiếng Việt 😀 " * 100
    evidence = Evidence("9", body, article_number="14a", chunk_start=len(prefix), chunk_end=len(body))
    context = pack_context(
        "Câu hỏi", [evidence], instructions="Nguyên văn", standalone_question="Câu hỏi độc lập",
        history=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "x" * 500}],
        budget=ContextBudget(700, 80),
    )
    assert context.estimated_input_tokens + context.output_tokens <= 700
    span, = context.evidence
    assert span.start == len(prefix) and span.end < len(body)
    assert span.text == body[span.start:span.end]
    assert len(context.messages) == 2
    user_message = json.loads(context.messages[-1]["content"])
    assert user_message["standalone_question"] == "Câu hỏi độc lập"
    assert user_message["evidence"][0]["text"] == span.text


@pytest.mark.parametrize(("text", "reason"), [
    ("“Bằng chứng.” [aid=999]", "aid_outside_context"),
    ("“Ngoài đoạn.” [aid=9]", "quote_outside_context"),
    ("[aid=9]", "invalid_citation_format"),
    ("Không có cite.", "no_citation"),
    ("“Bằng chứng.” [aid=9] và [aid=9", "invalid_citation_format"),
    ("“Bằng chứng.” [aid=9](https://example.org/)", "invalid_citation_format"),
])
def test_verification_rejects_fabricated_or_out_of_span_citation(text, reason):
    evidence = Evidence("9", "Ngoài đoạn. Bằng chứng.", chunk_start=12, chunk_end=23)
    context = pack_context("Q", [evidence], instructions="S")
    answer = verify_answer(text, context)
    assert answer.text == ABSTENTION and answer.reason == reason and not answer.citations


def test_generation_can_verify_exact_citations_but_rejects_incomplete_output():
    class FakeProvider:
        def stream(self, messages, *, max_output_tokens):
            yield '“Bằng '
            yield 'chứng.” [aid=9]'

    class TruncatedProvider(FakeProvider):
        def stream(self, messages, *, max_output_tokens):
            yield from super().stream(messages, max_output_tokens=max_output_tokens)
            raise IncompleteGeneration()

    context = pack_context("Q", [Evidence("9", "Bằng chứng.")], instructions="S")
    answer = generate_answer(context, FakeProvider())
    citation, = answer.citations
    assert answer.reason is None
    assert (citation.aid, citation.quote, citation.char_start, citation.char_end) == ("9", "Bằng chứng.", 0, 11)
    assert generate_answer(context, TruncatedProvider()).reason == "incomplete_generation"
