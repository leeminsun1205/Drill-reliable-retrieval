import hashlib
import json
from pathlib import Path
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from drill_ir.data.corpus_export import CORPUS_SCHEMA, export_corpus_parquet
from drill_ir.data.manifest import validate_manifest
from drill_ir.data.validation import validate_rows


@pytest.fixture
def snapshot(tmp_path: Path) -> tuple[Path, Path, Path]:
    corpus = [{
        "id": 0, "law_id": "law-a", "law_name": "Văn bản",
        "content": [{"aid": 10, "content_Article": "Nội dung", "article_number": "1", "article_title": ""}],
    }]
    train = [
        {"qid": 7, "question": "Điều  1?", "relevant_laws": [10, 10]},
        {"qid": 8, "question": " điều 1? ", "relevant_laws": [10]},
    ]
    json_path = tmp_path / "corpus.json"
    json_path.write_text(json.dumps(corpus), encoding="utf-8")
    enriched = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist(corpus, schema=CORPUS_SCHEMA), enriched)
    raw = tmp_path / "original.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "id": 0, "law_id": "law-a", "content": [{"aid": 10, "content_Article": "Nội dung"}],
    }]), raw)
    train_path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(train), train_path)
    public = tmp_path / "public.json"
    public.write_text('[{"id": 9, "question": "Public?"}]', encoding="utf-8")
    private = tmp_path / "private.json"
    private.write_text('[{"qid": 10, "question": "Private?", "relevant_laws": []}]', encoding="utf-8")
    dev = tmp_path / "dev.json"
    dev.write_text("[8]", encoding="utf-8")
    archive = tmp_path / "baseline.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(dev, arcname="split/dev.json")

    files = {
        "raw_corpus": raw, "enriched_json": json_path, "enriched_parquet": enriched,
        "train_queries": train_path, "public_queries": public, "private_queries": private,
        "dev_split": dev,
    }
    manifest_files = {
        role: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for role, path in files.items()
    }
    manifest_files["raw_corpus"]["optional"] = True
    manifest_files["dev_split"].update({"path": str(archive), "member": "split/dev.json"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "manifest_version": 1,
        "dataset": "fixture",
        "ordered_id_sha256": hashlib.sha256(b"[[0,[10]]]").hexdigest(),
        "files": manifest_files,
    }), encoding="utf-8")
    return manifest, raw, json_path


def test_manifest_validates_raw_and_reports_split_overlap(snapshot):
    manifest, _, _ = snapshot
    report = validate_manifest(manifest)
    assert report["status"] == "passed"
    checks = report["checks"]
    assert checks["json_parquet_equal"] is True
    assert checks["raw_ordered_id_match"] is True
    assert checks["enriched_corpus_and_train"]["duplicate_gold_rows"] == 1
    assert checks["dev_split"]["duplicate_query_groups_across_split"] == [
        {"train_qids": [7], "dev_qids": [8]},
    ]
    assert checks["dev_split"]["sensitivity_excluded_dev_qids"] == [8]


def test_manifest_distinguishes_unavailable_raw_from_a_mismatch(snapshot):
    manifest, raw, _ = snapshot
    raw.unlink()
    report = validate_manifest(manifest)
    assert report["status"] == "passed"
    assert report["files"]["raw_corpus"]["status"] == "unavailable"
    assert report["checks"]["raw_ordered_id_match"] is None

    raw.write_bytes(b"Different dataset")
    report = validate_manifest(manifest)
    assert report["status"] == "failed"
    assert report["files"]["raw_corpus"]["status"] == "hash_mismatch"
    assert report["checks"] == {}


def test_exporter_preserves_existing_raw_file(snapshot):
    _, raw, json_path = snapshot
    original = raw.read_bytes()
    with pytest.raises(ValueError, match="not an enriched corpus"):
        export_corpus_parquet(json_path, raw)
    assert raw.read_bytes() == original
    enriched = raw.with_name("corpus.parquet")
    assert export_corpus_parquet(json_path, enriched) == 1
    assert pq.read_table(enriched).to_pylist() == json.loads(json_path.read_text(encoding="utf-8"))


def test_dataset_flags_unusable_gold_and_rejects_bad_nested_types():
    corpus = [{"id": 0, "law_id": "law-a", "content": [{"aid": 11, "content_Article": " "}]}]
    queries = [
        {"id": 7, "question": "Điều nào?", "relevant_laws": [11, 12]},
        {"qid": 8, "question": "Điều nào nữa?", "relevant_laws": []},
    ]
    report = validate_rows(corpus, queries)
    assert (report.blank_gold_aids, report.missing_gold_aids, report.empty_gold_rows) == (1, 1, 1)
    assert report.valid is False
    corpus[0]["content"][0]["aid"] = "11"
    with pytest.raises(ValueError, match="requires an integer aid"):
        validate_rows(corpus, queries)
