"""FastAPI packaging check with simulated providers and evidence."""

from collections.abc import Iterator, Sequence

from drill_ir.demo.api import create_app
from drill_ir.demo.backend import Evidence
from drill_ir.demo.memory import HistoryTurn
from drill_ir.demo.scope import Intent


class SmokeBackend:
    def search(self, question: str) -> list[Evidence]:
        return [Evidence(
            aid="example",
            text="Đoạn minh họa để kiểm tra hiển thị nguồn trong container.",
            title="Nguồn mô phỏng",
        )]


def smoke_answer(
    question: str, evidence: Sequence[Evidence], history: Sequence[HistoryTurn],
) -> Iterator[str]:
    yield "Đây là câu trả lời mô phỏng. "
    yield "Giao diện đã nhận được nguồn và dữ liệu trả lời qua API."


app = create_app(
    backend_factory=SmokeBackend,
    answer_stream=smoke_answer,
    scope_classifier=lambda question, history: Intent.LEGAL,
    question_resolver=lambda question, history: question,
    clarification_checker=lambda question, history: None,
    suggestion_generator=lambda question, answer, evidence: [],
)
