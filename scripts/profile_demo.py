#!/usr/bin/env python3
"""Profile an existing demo with fixed queries and write latency percentiles."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data import load_queries
from drill_ir.demo.profile import profile_request, summarize_latency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8501/api/chat")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    queries = load_queries(args.queries)
    if args.limit < 1 or args.warmup < 0 or args.timeout <= 0 or args.warmup >= len(queries):
        parser.error("Choose a positive limit and timeout, and leave at least one query after warmup")

    for query in queries[:args.warmup]:
        profile_request(args.url, query.question, timeout=args.timeout)
    samples = [
        {"qid": query.qid, **profile_request(args.url, query.question, timeout=args.timeout)}
        for query in queries[args.warmup:args.warmup + args.limit]
    ]
    result = {
        "queries_sha256": hashlib.sha256(args.queries.read_bytes()).hexdigest(),
        "warmup_queries": args.warmup,
        "io_timeout_seconds": args.timeout,
        **summarize_latency(samples),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.output), "outcomes": result["outcomes"]}, indent=2))
    if not result["answer_latency_ms"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
