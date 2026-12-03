"""Export the maintained legal corpus to Parquet without losing metadata."""

import json
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq


CORPUS_SCHEMA = pa.schema([
    ("id", pa.int64()),
    ("law_id", pa.string()),
    ("content", pa.list_(pa.struct([
        ("aid", pa.int64()),
        ("content_Article", pa.string()),
        ("article_number", pa.string()),
        ("article_title", pa.string()),
    ]))),
    ("law_name", pa.string()),
])


def _article_ids(documents: list[dict]) -> list[tuple[int, list[int]]]:
    return [(row["id"], [article["aid"] for article in row["content"]]) for row in documents]


def export_corpus_parquet(source: Path, destination: Path) -> int:
    """Verify JSON equality and existing ID order before publishing the export."""
    if source.resolve() == destination.resolve():
        raise ValueError("The source JSON and destination Parquet must be different files.")
    with source.open(encoding="utf-8") as stream:
        documents = json.load(stream)
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus JSON must contain a nonempty array of documents.")

    if destination.is_file():
        previous = pq.read_table(destination, columns=["id", "content"]).to_pylist()
        if _article_ids(previous) != _article_ids(documents):
            raise ValueError("The destination has a different document or article ID order.")
        del previous
        mode = S_IMODE(destination.stat().st_mode)
    else:
        mode = None

    table = pa.Table.from_pylist(documents, schema=CORPUS_SCHEMA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".parquet", delete=False) as stream:
        staged = Path(stream.name)
    try:
        pq.write_table(table, staged, compression="snappy", row_group_size=1000)
        if pq.read_table(staged).to_pylist() != documents:
            raise ValueError("The staged Parquet does not match the source JSON.")
        if mode is not None:
            staged.chmod(mode)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return len(documents)
