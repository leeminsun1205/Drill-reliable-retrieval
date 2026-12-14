"""FastAPI packaging check with simulated providers and evidence."""

from collections.abc import Iterator, Sequence

from drill_ir.demo.api import create_app
from drill_ir.demo.backend import Evidence
from drill_ir.demo.scope import Intent
from drill_ir.rag.context import Message


class SmokeBackend:
    def search(self, question: str) -> list[Evidence]:
        return [Evidence(
            aid="example",
            text="Đoạn minh họa để kiểm tra hiển thị nguồn trong container.",
            title="Nguồn mô phỏng",
        )]


class SmokeProvider:
    def stream(self, messages: Sequence[Message], *, max_output_tokens: int) -> Iterator[str]:
        yield "Đây là câu trả lời mô phỏng. "
        yield "“Đoạn minh họa để kiểm tra hiển thị nguồn trong container.” [aid=example]"


app = create_app(
    backend_factory=SmokeBackend,
    provider_factory=SmokeProvider,
    scope_classifier=lambda question, history: Intent.LEGAL,
    question_resolver=lambda question, history: question,
    clarification_checker=lambda question, history: None,
    suggestion_generator=lambda question, answer, evidence: [],
)
