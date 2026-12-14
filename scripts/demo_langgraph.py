#!/usr/bin/env python3
"""Run the demo graph with simulated inputs, retrieval, and answers."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default="all", choices=("all", "legal", "clarify", "out_of_scope"))
    args = parser.parse_args()

    try:
        from drill_ir.demo.langgraph_workflow import build_demo_graph
    except ModuleNotFoundError as error:
        if error.name != "langgraph":
            raise
        parser.exit(1, "Install the optional dependency with python -m pip install -e '.[demo-graph]'\n")

    from drill_ir.demo.backend import Evidence
    from drill_ir.demo.interaction import Clarification
    from drill_ir.demo.scope import Intent

    class ExampleRetriever:
        def search(self, question: str) -> list[Evidence]:
            return [Evidence(aid="example", text=f"Dữ liệu minh họa cho câu hỏi '{question}'")]

    def example_answer(question, evidence, history):
        yield "Đây là câu trả lời mô phỏng. "
        yield evidence[0].text

    examples = {
        "legal": ("Cần giấy tờ gì để đăng ký thường trú?", Intent.LEGAL, None),
        "clarify": (
            "Vượt đèn đỏ bị xử lý thế nào?",
            Intent.LEGAL,
            Clarification(question="Bạn đang hỏi về loại phương tiện nào?", options=[
                "Vượt đèn đỏ bằng xe máy bị xử lý thế nào?",
                "Vượt đèn đỏ bằng ô tô bị xử lý thế nào?",
            ]),
        ),
        "out_of_scope": ("Chỉ tôi cách nấu phở.", Intent.OUT_OF_SCOPE, None),
    }
    decisions = {question: (intent, clarification) for question, intent, clarification in examples.values()}
    graph = build_demo_graph(
        backend=ExampleRetriever(),
        scope_classifier=lambda q, h: decisions[q][0],
        question_resolver=lambda q, h: q,
        clarification_checker=lambda q, h: decisions[q][1],
        answer_stream=example_answer,
    )
    cases = examples if args.case == "all" else (args.case,)
    for name in cases:
        question = examples[name][0]
        for event in graph.stream({"question": question, "history": []}, stream_mode="custom", version="v2"):
            data = event["data"]
            if data.get("type") != "_stage":
                print(json.dumps({"case": name, **data}, ensure_ascii=False))


if __name__ == "__main__":
    main()
