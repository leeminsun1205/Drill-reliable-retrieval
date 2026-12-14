"""Measure sequential chat streams from a client without storing their text."""

from collections import Counter, defaultdict
from http.client import HTTPException
import json
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from .timing import elapsed_ms


def profile_request(url: str, question: str, *, timeout: float) -> dict:
    request = Request(
        url,
        data=json.dumps({"question": question, "history": []}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
    )
    started = monotonic()
    client_first_delta_ms = None
    outcome = "incomplete_stream"
    timing = {}
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "application/x-ndjson":
                raise ValueError("Expected a chat NDJSON stream")
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event["type"] == "delta" and event.get("text") and client_first_delta_ms is None:
                    client_first_delta_ms = elapsed_ms(started)
                if event["type"] in {"done", "error"}:
                    outcome = event.get("kind", "done") if event["type"] == "done" else "stream_error"
                    timing = event.get("timing") or {}
                    break
    except HTTPError as error:
        outcome = f"http_{error.code}"
        error.close()
    except (OSError, HTTPException, ValueError, KeyError) as error:
        outcome = type(error).__name__
    return {
        "outcome": outcome,
        "client_total_ms": elapsed_ms(started),
        "client_first_delta_ms": client_first_delta_ms,
        "server_timing": timing,
    }


def summarize_latency(samples: list[dict]) -> dict:
    """Summarize answer turns separately from clarify, no-evidence and error turns."""
    times: dict[str, list[float]] = defaultdict(list)
    for row in samples:
        if row["outcome"] != "answer":
            continue
        server = row["server_timing"]
        for key, value in {
            "client_total_ms": row["client_total_ms"],
            "client_first_delta_ms": row["client_first_delta_ms"],
            "server_total_ms": server.get("total_ms"),
            "server_first_answer_delta_ms": server.get("first_answer_delta_ms"),
            "generation_first_delta_ms": server.get("generation_first_delta_ms"),
            "provider_first_delta_ms": server.get("provider_first_delta_ms"),
            **{f"stage_{stage}_ms": duration for stage, duration in server.get("stages_ms", {}).items()},
        }.items():
            if value is not None:
                times[key].append(value)
    percentiles = {}
    for key, values in times.items():
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        percentiles[key] = {"n": len(values), "p50": float(p50), "p95": float(p95), "p99": float(p99)}
    return {"outcomes": dict(Counter(row["outcome"] for row in samples)), "answer_latency_ms": percentiles}
