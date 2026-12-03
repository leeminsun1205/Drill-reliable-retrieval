"""Read citation labels separately from the article text used in retrieval."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from drill_ir.data.io import ordered_article_ids


@dataclass(frozen=True, slots=True)
class CitationMetadata:
    law_id: str
    law_name: str
    article_number: str
    article_title: str
    is_draft: bool


def load_citation_metadata(
    corpus_path: Path, citation_path: Path | None = None,
) -> dict[int, CitationMetadata]:
    path = citation_path or corpus_path
    parquet = pq.ParquetFile(path)
    leaf_paths = [parquet.schema.column(i).path for i in range(len(parquet.schema))]
    columns = [
        name for name in leaf_paths if name in {"id", "law_id", "law_name"}
        or (name.startswith("content.") and name.rsplit(".", 1)[-1] in {"aid", "article_number", "article_title"})
    ]
    documents = parquet.read(columns=columns).to_pylist()
    if path.resolve() != corpus_path.resolve():
        indexed = pq.ParquetFile(corpus_path)
        aid_columns = [
            name for i in range(len(indexed.schema))
            if (name := indexed.schema.column(i).path).startswith("content.") and name.endswith(".aid")
        ]
        if ordered_article_ids(documents) != ordered_article_ids(indexed.read(columns=["id", *aid_columns]).to_pylist()):
            raise ValueError("Citation corpus differs from retrieval corpus in ordered document/article IDs")

    metadata = {}
    for document in documents:
        law_id = document["law_id"]
        law_name = document.get("law_name") or ""
        is_draft = law_name.strip().casefold().startswith("dự thảo")
        for article in document["content"] or ():
            metadata[article["aid"]] = CitationMetadata(
                law_id=law_id,
                law_name=law_name,
                article_number=article.get("article_number") or "",
                article_title=article.get("article_title") or "",
                is_draft=is_draft,
            )
    return metadata
