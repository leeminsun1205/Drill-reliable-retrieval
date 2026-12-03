from io import BytesIO
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from drill_ir.data.corpus_export import CORPUS_SCHEMA
from drill_ir.data.io import iter_articles
from drill_ir.demo import profile
from drill_ir.demo.citation_metadata import load_citation_metadata


def test_metadata_projection_can_attach_to_original_indexed_bodies(tmp_path):
    raw, sidecar = tmp_path / "raw.parquet", tmp_path / "enriched.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "id": 4, "law_id": "legacy", "content": [{"aid": 20, "content_Article": "Archived body"}],
    }]), raw)
    rows = [{
        "id": 4, "law_id": "DT-2023", "law_name": "DỰ THẢO LUẬT",
        "content": [{"aid": 20, "content_Article": "Restored body", "article_number": "1a", "article_title": ""}],
    }]
    pq.write_table(pa.Table.from_pylist(rows, schema=CORPUS_SCHEMA), sidecar)
    metadata = load_citation_metadata(raw, sidecar)[20]
    assert (metadata.law_id, metadata.law_name, metadata.article_number) == ("DT-2023", "DỰ THẢO LUẬT", "1a")
    assert metadata.is_draft and metadata.article_title == ""
    assert load_citation_metadata(raw)[20].law_name == ""
    assert next(iter_articles(raw)).text == "Archived body"
    rows[0]["id"] = 5
    pq.write_table(pa.Table.from_pylist(rows, schema=CORPUS_SCHEMA), sidecar)
    with pytest.raises(ValueError, match="ordered document/article IDs"):
        load_citation_metadata(raw, sidecar)


def test_latency_profiler_retains_metrics_and_excludes_direct_turns(monkeypatch):
    stream = BytesIO(
        b'{"type":"delta","text":"simulated text"}\n'
        b'{"type":"done","kind":"answer","timing":{"total_ms":30,"first_answer_delta_ms":10,'
        b'"generation_first_delta_ms":5,"stages_ms":{"generation":20}}}\n'
    )
    stream.headers = SimpleNamespace(get_content_type=lambda: "application/x-ndjson")
    monkeypatch.setattr(profile, "urlopen", lambda request, timeout: stream)
    result = profile.profile_request("http://127.0.0.1:8501/api/chat", "Q", timeout=5)
    summary = profile.summarize_latency([result, {"outcome": "direct_reply"}, {"outcome": "http_503"}])
    assert summary["outcomes"] == {"answer": 1, "direct_reply": 1, "http_503": 1}
    assert summary["answer_latency_ms"]["stage_generation_ms"] == {"n": 1, "p50": 20, "p95": 20, "p99": 20}
    assert "simulated text" not in str(result)
