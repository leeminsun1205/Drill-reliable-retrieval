"""Deterministic validation of DRiLL data invariants."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pyarrow.parquet as pq


@dataclass(frozen=True, slots=True)
class ValidationReport:
    documents: int
    articles: int
    queries: int
    blank_articles: int
    empty_documents: int
    duplicate_aids: int
    duplicate_qids: int
    duplicate_gold_rows: int
    missing_gold_aids: int
    duplicate_document_ids: int
    empty_gold_rows: int
    blank_gold_aids: int

    @property
    def valid(self) -> bool:
        return not any((
            self.duplicate_document_ids, self.duplicate_aids, self.duplicate_qids,
            self.empty_gold_rows, self.missing_gold_aids, self.blank_gold_aids,
        ))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def validate_dataset(corpus_path: str | Path, query_path: str | Path) -> ValidationReport:
    return validate_rows(read_rows(corpus_path), read_rows(query_path))


def read_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = pq.read_table(path).to_pylist()
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a nonempty array of rows.")
    return rows


def validate_query_rows(queries: list[dict], *, labeled: bool) -> list[int]:
    qids = []
    for index, row in enumerate(queries):
        if not isinstance(row, dict):
            raise ValueError(f"Query row {index} must be an object.")
        qid = row.get("qid", row.get("id"))
        legacy_id = row.get("id", qid)
        if type(qid) is not int or type(legacy_id) is not int or legacy_id != qid:
            raise ValueError(f"Query row {index} has a missing, invalid or conflicting qid/id.")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Query {qid} must have a nonblank question string.")
        labels = row.get("relevant_laws", None if labeled else [])
        if not isinstance(labels, list) or any(type(aid) is not int for aid in labels):
            raise ValueError(f"Query {qid} relevant_laws must be an array of integer aids.")
        if not labeled and labels:
            raise ValueError(f"Unlabeled query {qid} contains relevance labels.")
        qids.append(qid)
    return qids


def validate_rows(
    corpus: list[dict], queries: list[dict], *, require_metadata: bool = False,
) -> ValidationReport:
    if not corpus or not queries:
        raise ValueError("Validation requires corpus and query rows.")

    document_ids: list[int] = []
    aids: list[int] = []
    blank_aids: set[int] = set()
    blank_articles = 0
    empty_documents = 0
    for index, document in enumerate(corpus):
        if not isinstance(document, dict) or type(document.get("id")) is not int:
            raise ValueError(f"Corpus row {index} requires an integer document id.")
        doc_id = document["id"]
        document_ids.append(doc_id)
        if not isinstance(document.get("law_id"), str) or not document["law_id"].strip():
            raise ValueError(f"Document {doc_id} requires a nonblank law_id string.")
        if require_metadata and not isinstance(document.get("law_name"), str):
            raise ValueError(f"Enriched document {doc_id} requires a law_name string.")
        content = document.get("content")
        if not isinstance(content, list):
            raise ValueError(f"Document {doc_id} content must be an array of articles.")
        empty_documents += not content
        for position, article in enumerate(content, start=1):
            if not isinstance(article, dict) or type(article.get("aid")) is not int:
                raise ValueError(f"Document {doc_id} article {position} requires an integer aid.")
            aid = article["aid"]
            aids.append(aid)
            body = article.get("content_Article")
            if "content_Article" not in article or (body is not None and not isinstance(body, str)):
                raise ValueError(f"Article {aid} requires a content_Article string or null.")
            if not (body or "").strip():
                blank_articles += 1
                blank_aids.add(aid)
            if require_metadata:
                for field in ("article_number", "article_title"):
                    if not isinstance(article.get(field), str):
                        raise ValueError(f"Enriched article {aid} requires a {field} string.")

    qids = validate_query_rows(queries, labeled=True)
    gold_rows = [row["relevant_laws"] for row in queries]
    gold_aids = {aid for row in gold_rows for aid in row}
    aid_set = set(aids)

    return ValidationReport(
        documents=len(corpus),
        articles=len(aids),
        queries=len(queries),
        blank_articles=blank_articles,
        empty_documents=empty_documents,
        duplicate_aids=len(aids) - len(aid_set),
        duplicate_qids=len(qids) - len(set(qids)),
        duplicate_gold_rows=sum(len(row) != len(set(row)) for row in gold_rows),
        missing_gold_aids=len(gold_aids - aid_set),
        duplicate_document_ids=len(document_ids) - len(set(document_ids)),
        empty_gold_rows=sum(not row for row in gold_rows),
        blank_gold_aids=len(gold_aids & blank_aids),
    )
