from unittest.mock import Mock

import pytest

pytest.importorskip("langgraph")

from drill_ir.demo.backend import Evidence
from drill_ir.demo.interaction import Clarification
from drill_ir.demo.langgraph_workflow import build_demo_graph
from drill_ir.demo.memory import HistoryTurn
from drill_ir.demo.scope import DIRECT_REPLIES, Intent
from drill_ir.demo.timing import ChatTiming


def stream(graph, question, history=None, *, intent=None):
    inputs = {"question": question, "history": history or [], "timing": ChatTiming()}
    if intent is not None:
        inputs["intent"] = intent
    return [
        chunk["data"]
        for chunk in graph.stream(inputs, stream_mode="custom", version="v2")
        if chunk["data"].get("type") != "_stage"
    ]


def test_legal_followup_uses_resolved_query_and_preserves_ranked_evidence():
    original = "Còn ô tô?"
    resolved = "Vượt đèn đỏ bằng ô tô bị xử lý thế nào?"
    history = [HistoryTurn(question="Vượt đèn đỏ bằng xe máy?", answer="Câu trả lời trước.")]
    evidence = [Evidence(aid="7", text="Đoạn đứng đầu."), Evidence(aid="4", text="Đoạn đứng sau.")]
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

    events = stream(graph, original, history, intent=Intent.LEGAL)

    backend.search.assert_called_once_with(resolved)
    answer.assert_called_once_with(original, evidence, history)
    assert [event["type"] for event in events] == [
        "status", "status", "status", "evidence", "status", "delta", "delta", "done",
    ]
    assert [item["aid"] for item in events[3]["evidence"]] == ["7", "4"]
    assert [event["text"] for event in events[5:7]] == ["Phần một. ", "Phần hai."]
    assert events[-1]["kind"] == "answer"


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

    events = stream(graph, "Câu hỏi minh họa", intent=intent)

    assert [event["type"] for event in events] == ["delta", "done"]
    assert events[0]["text"] == DIRECT_REPLIES[intent]
    assert events[1]["kind"] == "direct_reply"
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

    events = stream(graph, "Vượt đèn đỏ bị xử lý thế nào?", intent=Intent.LEGAL)

    assert [event["type"] for event in events] == ["status", "delta", "suggestions", "done"]
    assert events[1]["text"] == clarification.question
    assert events[-1]["kind"] == "clarification"
    backend.search.assert_not_called()
    answer.assert_not_called()


def test_grounded_answer_is_emitted_only_after_citation_check():
    class Backend:
        def search(self, question):
            assert question == "standalone question"
            return [Evidence(aid="11", text="Nội dung điều luật.")]

    class Provider:
        def stream(self, messages, *, max_output_tokens):
            yield "“Nội dung điều luật.” [aid=11]"

    graph = build_demo_graph(
        backend=Backend(),
        scope_classifier=lambda q, h: Intent.LEGAL,
        question_resolver=lambda q, h: "standalone question",
        clarification_checker=lambda q, h: None,
        provider_factory=Provider,
        suggestion_generator=lambda q, a, e: [],
    )
    events = stream(graph, "follow-up", intent=Intent.LEGAL)

    assert events[-1]["type"] == "done" and events[-1]["kind"] == "answer"
    assert events[-1]["citations"][0]["aid"] == "11"
    assert events[-2]["type"] == "suggestions"
    assert [event["text"] for event in events if event["type"] == "delta"] == [
        "“Nội dung điều luật.” [aid=11]",
    ]


def test_timed_retrieval_backend_receives_request_timing():
    timing = ChatTiming()

    class TimedBackend:
        def search(self, question):
            pytest.fail("Graph should use the backend's timing-aware method")

        def search_with_timings(self, question, received_timing):
            assert question == "Câu hỏi"
            assert received_timing is timing
            return [Evidence(aid="12", text="Căn cứ.")]

    graph = build_demo_graph(
        backend=TimedBackend(),
        scope_classifier=lambda q, h: Intent.LEGAL,
        question_resolver=lambda q, h: q,
        clarification_checker=lambda q, h: None,
        answer_stream=lambda q, e, h: iter(["Trả lời."]),
    )

    events = [
        chunk["data"] for chunk in graph.stream(
            {"question": "Câu hỏi", "history": [], "intent": Intent.LEGAL, "timing": timing},
            stream_mode="custom", version="v2",
        ) if chunk["data"].get("type") != "_stage"
    ]

    assert events[-1]["kind"] == "answer"
    assert "retrieval_pipeline" in events[-1]["timing"]["stages_ms"]
