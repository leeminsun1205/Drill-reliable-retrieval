"""LangGraph orchestration for the existing legal QA stages."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
import logging
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from drill_ir.demo.answering import prepare_answer
from drill_ir.demo.backend import Evidence, RetrievalBackend, normalize_evidence
from drill_ir.demo.interaction import Clarification
from drill_ir.demo.memory import HistoryTurn
from drill_ir.demo.scope import DIRECT_REPLIES, Intent
from drill_ir.demo.timing import ChatTiming
from drill_ir.rag.context import ContextBudget, PackedContext
from drill_ir.rag.legal_qa import complete_legal_answer
from drill_ir.rag.provider import GenerationProvider

logger = logging.getLogger(__name__)


class ChatInput(TypedDict):
    question: str
    history: list[HistoryTurn]


class ChatState(ChatInput, total=False):
    intent: Intent
    timing: ChatTiming
    search_question: str
    clarification: Clarification | None
    evidence: list[Evidence]
    packed_context: PackedContext
    response_kind: str
    answer_text: str
    answer_details: dict
    suggestion_evidence: list[Evidence]


def build_demo_graph(
    *,
    backend: RetrievalBackend,
    scope_classifier: Callable[[str, Sequence[HistoryTurn]], Intent | str],
    question_resolver: Callable[[str, Sequence[HistoryTurn]], str],
    clarification_checker: Callable[[str, Sequence[HistoryTurn]], Clarification | None],
    answer_stream: Callable[[str, Sequence[Evidence], Sequence[HistoryTurn]], Iterable[str]] | None = None,
    provider_factory: Callable[[], GenerationProvider] | None = None,
    context_budget: ContextBudget | None = None,
    suggestion_generator: Callable[[str, str, Sequence[Evidence]], list[str]] | None = None,
) -> CompiledStateGraph:
    """Compile one chat workflow while leaving retrieval and RAG policy injectable.

    The API may supply a pre-classified intent to preserve its HTTP 503 scope
    failure contract. Direct graph callers can omit it and use the classifier
    node normally.
    """
    if answer_stream is None and provider_factory is None:
        raise ValueError("provider_factory is required for grounded answer generation")

    def emit(event_type: str, **data) -> None:
        get_stream_writer()({"type": event_type, **data})

    def stage(name: str) -> None:
        # Internal event consumed by the HTTP adapter, not exposed to the UI.
        emit("_stage", stage=name)

    def timing(state: ChatState) -> ChatTiming:
        return state.get("timing") or ChatTiming()

    def classify(state: ChatState) -> dict:
        resolved_timing = timing(state)
        intent = state.get("intent")
        if intent is None:
            with resolved_timing.measure("scope"):
                intent = Intent(scope_classifier(state["question"], state["history"]))
        return {"intent": Intent(intent), "timing": resolved_timing}

    def route_intent(state: ChatState) -> str:
        return "reply" if state["intent"] in DIRECT_REPLIES else "rewrite"

    def direct_reply(state: ChatState) -> dict:
        emit("delta", text=DIRECT_REPLIES[state["intent"]])
        return {"response_kind": "direct_reply"}

    def rewrite(state: ChatState) -> dict:
        resolved_timing = timing(state)
        stage("rewrite")
        if state["history"]:
            emit("status", message="Đang làm rõ câu hỏi theo hội thoại…")
        with resolved_timing.measure("rewrite"):
            search_question = question_resolver(state["question"], state["history"])
        emit("status", message="Đang kiểm tra tình huống…", stage="understanding")
        return {"search_question": search_question, "timing": resolved_timing}

    def clarify(state: ChatState) -> dict:
        resolved_timing = timing(state)
        stage("clarification")
        with resolved_timing.measure("clarification"):
            result = clarification_checker(state["search_question"], state["history"])
        if result is not None:
            emit("delta", text=result.question)
            emit("suggestions", questions=result.options)
        return {"clarification": result, "timing": resolved_timing}

    def route_clarification(state: ChatState) -> str:
        return "finish_clarification" if state["clarification"] is not None else "retrieve"

    def finish_clarification(state: ChatState) -> dict:
        return {"response_kind": "clarification"}

    def retrieve(state: ChatState) -> dict:
        resolved_timing = timing(state)
        stage("retrieval")
        emit("status", message="Đang tìm điều luật…", stage="retrieval")
        with resolved_timing.measure("retrieval_pipeline"):
            # Looking up on the class avoids treating dynamically-created Mock
            # attributes as an implemented optional backend capability.
            profiled_search = getattr(type(backend), "search_with_timings", None)
            found = (
                profiled_search(backend, state["search_question"], resolved_timing)
                if callable(profiled_search)
                else backend.search(state["search_question"])
            )
            evidence = [normalize_evidence(item) for item in found]
        return {"evidence": evidence, "timing": resolved_timing}

    def build_context(state: ChatState) -> dict:
        evidence = state["evidence"]
        if answer_stream is not None:
            emit("evidence", evidence=[asdict(item) for item in evidence])
            return {"suggestion_evidence": evidence}

        resolved_timing = timing(state)
        stage("context")
        with resolved_timing.measure("context"):
            packed = prepare_answer(
                state["question"], evidence, state["history"],
                standalone_question=state["search_question"], budget=context_budget,
            )
        emit(
            "evidence",
            evidence=[span.to_dict() for span in packed.evidence],
            estimated_input_tokens=packed.estimated_input_tokens,
            dropped_aids=packed.dropped_aids,
        )
        suggestion_evidence = [
            normalize_evidence({**asdict(span.source), "text": span.text})
            for span in packed.evidence
        ]
        return {
            "packed_context": packed,
            "suggestion_evidence": suggestion_evidence,
            "timing": resolved_timing,
        }

    def generate(state: ChatState) -> dict:
        resolved_timing = timing(state)
        stage("answer")
        emit("status", message="Đang soạn câu trả lời…", stage="answer")
        evidence = state["evidence"]
        response_kind = "answer" if evidence else "no_evidence"
        details: dict = {}
        answer_parts: list[str] = []
        with resolved_timing.measure("generation") as generation_started:
            if answer_stream is not None:
                for piece in answer_stream(state["question"], evidence, state["history"]):
                    if piece and evidence:
                        resolved_timing.mark_answer_delta(generation_started)
                    answer_parts.append(piece)
                    emit("delta", text=piece)
            else:
                answer = complete_legal_answer(
                    state["packed_context"], provider_factory,
                    on_first_delta=lambda: resolved_timing.mark_provider_delta(generation_started),
                )
                if answer.reason and response_kind == "answer":
                    response_kind = "insufficient_evidence"
                details = {"citations": [asdict(citation) for citation in answer.citations]}
                if answer.reason:
                    details["reason"] = answer.reason
                else:
                    resolved_timing.mark_answer_delta(generation_started)
                answer_parts.append(answer.text)
                emit("delta", text=answer.text)
        if response_kind != "answer":
            details.setdefault("citations", [])
        return {
            "response_kind": response_kind,
            "answer_text": "".join(answer_parts),
            "answer_details": details,
            "timing": resolved_timing,
        }

    def route_answer(state: ChatState) -> str:
        return "suggest" if state["response_kind"] == "answer" else "finish"

    def suggest(state: ChatState) -> dict:
        if suggestion_generator is None:
            return {}
        resolved_timing = timing(state)
        stage("suggestions")
        emit("status", message="Đang gợi ý câu hỏi liên quan…", stage="suggestions")
        try:
            with resolved_timing.measure("suggestions"):
                suggestions = suggestion_generator(
                    state["question"], state["answer_text"], state["suggestion_evidence"],
                )
            emit("suggestions", questions=suggestions)
        except Exception as error:
            emit("warning", message="Chưa tạo được câu hỏi gợi ý; bạn vẫn có thể hỏi tiếp.")
            logger.warning("Related question generation failed (%s)", type(error).__name__)
        return {"timing": resolved_timing}

    def finish(state: ChatState) -> dict:
        response_kind = state.get("response_kind", "answer")
        profile = timing(state).snapshot()
        emit(
            "done",
            kind=response_kind,
            elapsed_ms=round(profile["total_ms"]),
            timing=profile,
            **state.get("answer_details", {}),
        )
        return {}

    graph = StateGraph(ChatState, input_schema=ChatState)
    graph.add_node("classify", classify)
    graph.add_node("reply", direct_reply)
    graph.add_node("rewrite", rewrite)
    graph.add_node("clarify", clarify)
    graph.add_node("finish_clarification", finish_clarification)
    graph.add_node("retrieve", retrieve)
    graph.add_node("build_context", build_context)
    graph.add_node("generate", generate)
    graph.add_node("suggest", suggest)
    graph.add_node("finish", finish)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route_intent, {"reply": "reply", "rewrite": "rewrite"})
    graph.add_edge("reply", "finish")
    graph.add_edge("rewrite", "clarify")
    graph.add_conditional_edges(
        "clarify", route_clarification,
        {"finish_clarification": "finish_clarification", "retrieve": "retrieve"},
    )
    graph.add_edge("finish_clarification", "finish")
    graph.add_edge("retrieve", "build_context")
    graph.add_edge("build_context", "generate")
    graph.add_conditional_edges("generate", route_answer, {"suggest": "suggest", "finish": "finish"})
    graph.add_edge("suggest", "finish")
    graph.add_edge("finish", END)
    return graph.compile()
