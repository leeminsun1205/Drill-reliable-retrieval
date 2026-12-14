"""Evidence-grounded answer generation through an OpenAI-compatible API."""

from __future__ import annotations

import os
from collections.abc import Sequence

from drill_ir.demo.backend import Evidence
from drill_ir.demo.memory import HistoryTurn, history_messages
from drill_ir.rag.context import ContextBudget, PackedContext
from drill_ir.rag.legal_qa import prepare_legal_answer


def prepare_answer(
    question: str, evidence: Sequence[Evidence], history: Sequence[HistoryTurn] = (),
    *, standalone_question: str | None = None, budget: ContextBudget | None = None,
) -> PackedContext:
    limits = budget or ContextBudget(
        context_tokens=int(os.environ.get("DRILL_RAG_CONTEXT_TOKENS", "8192")),
        output_tokens=int(os.environ.get("DRILL_RAG_OUTPUT_TOKENS", "768")),
    )
    return prepare_legal_answer(
        question, evidence, history=history_messages(history),
        standalone_question=standalone_question, budget=limits,
    )
