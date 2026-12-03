"""Experimental single-turn demo workflow with an injected retrieval backend."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from drill_ir.demo.backend import Evidence, RetrievalBackend, normalize_evidence
from drill_ir.demo.interaction import Clarification
from drill_ir.demo.memory import HistoryTurn
from drill_ir.demo.scope import DIRECT_REPLIES, Intent


class ChatInput(TypedDict):
    question: str
    history: list[HistoryTurn]


class ChatState(ChatInput, total=False):
    intent: Intent
    search_question: str
    clarification: Clarification | None
    evidence: list[Evidence]


def build_demo_graph(
    *,
    backend: RetrievalBackend,
    scope_classifier: Callable[[str, Sequence[HistoryTurn]], Intent | str],
    question_resolver: Callable[[str, Sequence[HistoryTurn]], str],
    clarification_checker: Callable[[str, Sequence[HistoryTurn]], Clarification | None],
    answer_stream: Callable[[str, Sequence[Evidence], Sequence[HistoryTurn]], Iterable[str]],
) -> CompiledStateGraph:
    """Compile the demo turn with explicit routing and custom stream events."""

    def classify(state: ChatInput) -> dict:
        return {"intent": Intent(scope_classifier(state["question"], state["history"]))}

    def prepare(state: ChatState) -> dict:
        search_question = question_resolver(state["question"], state["history"])
        return {
            "search_question": search_question,
            "clarification": clarification_checker(search_question, state["history"]),
        }

    def reply(state: ChatState) -> dict:
        write = get_stream_writer()
        clarification = state.get("clarification")
        if clarification is not None:
            write({"type": "delta", "text": clarification.question})
            write({"type": "suggestions", "questions": clarification.options})
            write({"type": "done", "kind": "clarification"})
        else:
            write({"type": "delta", "text": DIRECT_REPLIES[state["intent"]]})
            write({"type": "done"})
        return {}

    def retrieve(state: ChatState) -> dict:
        write = get_stream_writer()
        write({"type": "status", "stage": "retrieval", "message": "Đang tìm điều luật…"})
        evidence = [normalize_evidence(item) for item in backend.search(state["search_question"])]
        write({"type": "evidence", "evidence": [asdict(item) for item in evidence]})
        return {"evidence": evidence}

    def answer(state: ChatState) -> dict:
        write = get_stream_writer()
        write({"type": "status", "stage": "answer", "message": "Đang soạn câu trả lời…"})
        for piece in answer_stream(state["question"], state["evidence"], state["history"]):
            write({"type": "delta", "text": piece})
        write({"type": "done", "kind": "answer"})
        return {}

    return (
        StateGraph(ChatState, input_schema=ChatInput)
        .add_node("classify", classify)
        .add_node("prepare", prepare)
        .add_node("reply", reply)
        .add_node("retrieve", retrieve)
        .add_node("answer", answer)
        .add_edge(START, "classify")
        .add_conditional_edges(
            "classify",
            lambda state: state["intent"] == Intent.LEGAL,
            {True: "prepare", False: "reply"},
        )
        .add_conditional_edges(
            "prepare",
            lambda state: state["clarification"] is None,
            {True: "retrieve", False: "reply"},
        )
        .add_edge("retrieve", "answer")
        .add_edge("answer", END)
        .add_edge("reply", END)
        .compile()
    )
