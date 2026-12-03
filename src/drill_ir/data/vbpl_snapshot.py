"""Export DRiLL document text from a local Vietnamese Legal Documents snapshot."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .article_titles import _ARTICLE_HEADING, _body_key, _fill_titles, _source_articles
from .legal_source_text import _number_key, extract_archive_text, extract_snapshot_text, write_legal_text


def _selected_contents(path: Path, source_ids: set, column: str) -> dict:
    if not source_ids:
        return {}
    parquet = pq.ParquetFile(path, memory_map=True)
    keys = pa.array(sorted(source_ids), type=parquet.schema_arrow.field("id").type)
    contents = {}
    for batch in parquet.iter_batches(batch_size=256, columns=["id", column]):
        selected = batch.filter(pc.is_in(batch.column("id"), value_set=keys))
        for row in selected.to_pylist():
            if row["id"] in contents:
                raise ValueError(f"Duplicate content for snapshot id {row['id']}.")
            contents[row["id"]] = row[column] or ""
    return contents


def _exact_count(text: str, articles: list[dict]) -> int:
    source = _source_articles(text, list(_ARTICLE_HEADING.finditer(text)))
    source_counts = Counter(article.body_key for article in source if article.body_key)
    corpus_counts = Counter(_body_key(article["content_Article"] or "") for article in articles)
    return sum(count == 1 and source_counts[body] == 1 for body, count in corpus_counts.items())


def _export_document(
    document: dict, candidates: list[dict], contents: dict, output_dir: Path, *, archive: bool = False,
) -> dict:
    document_id = document["id"]
    law_id = document["law_id"]
    articles = document["content"]
    result = {"id": document_id, "law_id": law_id, "corpus_records": len(articles)}
    if not any((article["content_Article"] or "").strip() for article in articles):
        return result | {"status": "empty_corpus_document"}
    if not candidates:
        return result | {"status": "missing_document_number"}

    result["candidate_ids"] = [candidate["id"] for candidate in candidates]
    versions = {}
    failures = {}
    extract = extract_archive_text if archive else extract_snapshot_text
    for candidate in candidates:
        source_id = candidate["id"]
        body = contents.get(source_id)
        if not body:
            failures[source_id] = "Document text unavailable"
            continue
        try:
            text, headings = extract(body, law_id)
        except ValueError as error:
            failures[source_id] = str(error)
            continue
        if text not in versions:
            versions[text] = (candidate, headings, _exact_count(text, articles))

    if not versions:
        return result | {"status": "source_unusable", "source_errors": failures}
    if len(candidates) > 1:
        exact_versions = {
            text: version for text, version in versions.items()
            if version[1] == version[2] == len(articles)
        }
        if len(exact_versions) != 1 and (len(versions) != 1 or failures):
            return result | {"status": "ambiguous_source", "source_errors": failures}
        if len(exact_versions) == 1:
            versions = exact_versions

    text, (candidate, headings, exact) = next(iter(versions.items()))
    source_id = candidate["id"]
    output = output_dir / f"{document_id}.txt"
    status = "count_mismatch"
    if headings == len(articles):
        source = _source_articles(text, list(_ARTICLE_HEADING.finditer(text)))
        matches, _ = _fill_titles([article.copy() for article in articles], source)
        unresolved = [match.aid for match in matches if match.status in {"missing", "ambiguous", "conflict"}]
        approximate = sum(match.similarity is not None for match in matches)
        status = "review_body_matches" if unresolved else ("approximate" if approximate else "exact")
        result.update({"approximate_matches": approximate, "unresolved_aids": unresolved})
    result.update({
        "status": status,
        "source_id": source_id,
        "source_config": "legacy_content" if archive else "content",
        "issue_date": candidate["ngay_ban_hanh"],
        "source_sha256": sha256(contents[source_id].encode("utf-8")).hexdigest(),
        "headings": headings,
        "exact_matches": exact,
    })
    try:
        write_legal_text(output, text)
    except FileExistsError:
        if output.read_bytes() != text.encode("utf-8"):
            return result | {"status": "existing_output_conflict", "output": str(output)}
    return result | {"output": str(output)}


def _fill_from_archive(documents: list[dict], records: list[dict], snapshot_dir: Path, output_dir: Path) -> None:
    retry_statuses = {"missing_document_number", "source_unusable", "ambiguous_source"}
    pending = [(index, doc) for index, doc in enumerate(documents) if records[index]["status"] in retry_statuses]
    requested = {_number_key(doc["law_id"]) for _, doc in pending}
    catalog = defaultdict(list)
    columns = ["id", "document_number", "issuance_date", "legal_type"]
    for row in pq.read_table(snapshot_dir / "legacy-metadata.parquet", columns=columns).to_pylist():
        number = _number_key(row["document_number"] or "")
        if number in requested and _number_key(row["legal_type"] or "") not in {"translation", "bảndịchvănbản"}:
            catalog[number].append({"id": row["id"], "ngay_ban_hanh": row["issuance_date"]})
    source_ids = {row["id"] for candidates in catalog.values() for row in candidates}
    contents = _selected_contents(snapshot_dir / "legacy-content.parquet", source_ids, "content")

    for index, document in pending:
        result = _export_document(document, catalog[_number_key(document["law_id"])], contents, output_dir, archive=True)
        if "output" in result:
            records[index] = result | {"current_snapshot_status": records[index]["status"]}
        else:
            records[index]["archive_attempt"] = result


def export_vbpl_snapshot(
    corpus_path: Path, snapshot_dir: Path, output_dir: Path, start_id: int, end_id: int,
    *, source_revision: str, include_archive: bool = False, report_path: Path | None = None,
) -> dict[str, int]:
    """Write numbered TXT files and an audit report for the specified ID range."""
    corpus_bytes = corpus_path.read_bytes()
    corpus_sha256 = sha256(corpus_bytes).hexdigest()
    documents = [row for row in json.loads(corpus_bytes) if start_id <= row["id"] <= end_id]
    del corpus_bytes
    if not documents:
        raise ValueError("The requested ID range contains no corpus documents.")

    requested = {_number_key(document["law_id"]) for document in documents}
    catalog = defaultdict(list)
    metadata_columns = ["id", "so_ky_hieu", "ngay_ban_hanh", "loai_van_ban"]
    for row in pq.read_table(snapshot_dir / "metadata.parquet", columns=metadata_columns).to_pylist():
        number = _number_key(row["so_ky_hieu"] or "")
        if number in requested and _number_key(row["loai_van_ban"] or "") != "bảndịchvănbản":
            catalog[number].append(row)
    source_ids = {row["id"] for candidates in catalog.values() for row in candidates}
    html = _selected_contents(snapshot_dir / "content.parquet", source_ids, "content_html")

    output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        _export_document(document, catalog[_number_key(document["law_id"])], html, output_dir)
        for document in documents
    ]
    if include_archive:
        _fill_from_archive(documents, records, snapshot_dir, output_dir)
    counts = dict(sorted(Counter(record["status"] for record in records).items()))
    report = {
        "dataset": "th1nhng0/vietnamese-legal-documents",
        "license": "CC BY 4.0",
        "source_revision": source_revision,
        "archive_included": include_archive,
        "corpus_sha256": corpus_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_id": start_id,
        "end_id": end_id,
        "counts": counts,
        "documents": records,
    }
    report_path = report_path or output_dir / "vbpl-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=report_path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(report_path)
        finally:
            temporary.unlink(missing_ok=True)
    return counts
