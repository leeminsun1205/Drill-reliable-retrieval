from unittest.mock import Mock

import pytest

pytest.importorskip("langgraph")

from drill_ir.demo.backend import Evidence
from drill_ir.demo.interaction import Clarification
from drill_ir.demo.langgraph_workflow import build_demo_graph
from drill_ir.demo.memory import HistoryTurn
from drill_ir.demo.scope import DIRECT_REPLIES, Intent


def stream(graph, question, history=None):
    inputs = {"question": question, "history": history or []}
    return [event["data"] for event in graph.stream(inputs, stream_mode="custom", version="v2")]


def test_legal_followup_uses_resolved_query_and_preserves_ranked_evidence():
    original = "Còn ô tô?"
    resolved = "Vượt đèn đỏ bằng ô tô bị xử lý thế nào?"
    history = [HistoryTurn(question="Vượt đèn đỏ bằng xe máy?", answer="Câu trả lời trước.")]
    evidence = [
        Evidence(aid="7", text="Đoạn đứng đầu."),
        Evidence(aid="4", text="Đoạn đứng sau."),
    ]
    backend = Mock()
    backend.search.return_value = evidence
    answer = Mock(return_value=iter(["Phần một. ", "Phần hai."]))
    graph = build_demo_graph(
        backend=backend,
        scope_classifier=lambda q, h: Intent.LEGAL,
        question_resolver=lambda q, h: resolved,
        clarification_checker=lambda q, h: None,
        answer_stream=answer,
    )

    events = stream(graph, original, history)

    backend.search.assert_called_once_with(resolved)
    answer.assert_called_once_with(original, evidence, history)
    assert [event["type"] for event in events] == ["status", "evidence", "status", "delta", "delta", "done"]
    assert [item["aid"] for item in events[1]["evidence"]] == ["7", "4"]
    assert [event["text"] for event in events[3:5]] == ["Phần một. ", "Phần hai."]


@pytest.mark.parametrize("intent", list(DIRECT_REPLIES))
def test_direct_reply_skips_later_steps(intent):
    backend, resolver, clarify, answer = Mock(), Mock(), Mock(), Mock()
    graph = build_demo_graph(
        backend=backend,
        scope_classifier=lambda q, h: intent,
        question_resolver=resolver,
        clarification_checker=clarify,
        answer_stream=answer,
    )

    assert stream(graph, "Câu hỏi minh họa") == [
        {"type": "delta", "text": DIRECT_REPLIES[intent]},
        {"type": "done"},
    ]
    resolver.assert_not_called()
    clarify.assert_not_called()
    backend.search.assert_not_called()
    answer.assert_not_called()


def test_missing_legal_detail_stops_before_retrieval():
    backend, answer = Mock(), Mock()
    clarification = Clarification(
        question="Bạn đang hỏi về loại phương tiện nào?",
        options=["Vượt đèn đỏ bằng ô tô bị xử lý thế nào?"],
    )
    graph = build_demo_graph(
        backend=backend,
        scope_classifier=lambda q, h: Intent.LEGAL,
        question_resolver=lambda q, h: q,
        clarification_checker=lambda q, h: clarification,
        answer_stream=answer,
    )

    assert stream(graph, "Vượt đèn đỏ bị xử lý thế nào?") == [
        {"type": "delta", "text": clarification.question},
        {"type": "suggestions", "questions": clarification.options},
        {"type": "done", "kind": "clarification"},
    ]
    backend.search.assert_not_called()
    answer.assert_not_called()
