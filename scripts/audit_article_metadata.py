#!/usr/bin/env python3
"""Check every titled article against local TXT files and report likely shifts."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.article_metadata_audit import ArticleAudit, audit_document
from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR, LOCAL_STATS_DIR


def summarize(rows: list[ArticleAudit]) -> dict:
    previous_cohort = [row for row in rows if row.prior_heading_similarity_pct is not None]
    histogram = dict.fromkeys(("95–100%", "90–<95%", "80–<90%", "60–<80%", "0–<60%"), 0)
    for row in previous_cohort:
        score = row.prior_heading_similarity_pct
        band = next(label for cutoff, label in zip((95, 90, 80, 60, 0), histogram) if score >= cutoff)
        histogram[band] += 1
    shifts = defaultdict(Counter)
    for row in rows:
        if row.status in {"number_mismatch", "title_mismatch", "body_matches_other_article", "ambiguous"}:
            shifts[row.id][row.status] += 1
    return {
        "documents": len({row.id for row in rows}),
        "titled_records": len(rows),
        "status": dict(Counter(row.status for row in rows)),
        "previous_heading_only": {
            "records": len(previous_cohort),
            "similarity_bands": histogram,
            "status": dict(Counter(row.status for row in previous_cohort)),
        },
        "review_by_document": dict(sorted(shifts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--source-dir", type=Path, action="append", help="May be supplied more than once")
    parser.add_argument("--id", type=int, action="append", help="Audit only these document IDs")
    parser.add_argument("--output", type=Path, help="TSV output path")
    args = parser.parse_args()
    source_dirs = args.source_dir or [LOCAL_LEGAL_TEXT_DIR]
    corpus_bytes = args.corpus.read_bytes()
    documents = json.loads(corpus_bytes)
    selected = set(args.id or [])
    if selected - {doc["id"] for doc in documents}:
        parser.error("One or more selected document IDs do not exist in the corpus")
    output = args.output or LOCAL_STATS_DIR / (
        "article_metadata_audit_selected.tsv" if selected else "article_metadata_audit.tsv"
    )
    if output.suffix != ".tsv":
        parser.error("--output must end in .tsv")
    rows = [
        row for doc in documents if not selected or doc["id"] in selected
        for row in audit_document(doc, source_dirs)
    ]
    priority = {"number_mismatch": 0, "body_matches_other_article": 1, "title_mismatch": 2, "ambiguous": 3}
    rows.sort(key=lambda row: (priority.get(row.status, 3), row.id, row.aid))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(ArticleAudit)],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(row.to_dict() for row in rows)
    summary = summarize(rows)
    summary.update(corpus=str(args.corpus), corpus_sha256=sha256(corpus_bytes).hexdigest(),
                   source_dirs=[str(path) for path in source_dirs], selected_ids=sorted(selected))
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "review_by_document"},
                     ensure_ascii=False, indent=2))
    print(f"{output}\n{summary_path}")


if __name__ == "__main__":
    main()
