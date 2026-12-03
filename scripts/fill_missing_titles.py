#!/usr/bin/env python3
"""Apply easy title matching to the IDs listed in data/missing.txt."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR
from drill_ir.data.article_titles import fill_document_titles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, default=Path("data/missing.txt"))
    parser.add_argument("--source-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--dry-run", action="store_true", help="Preview matches without saving")
    args = parser.parse_args()

    try:
        lines = args.ids_file.read_text(encoding="utf-8-sig").splitlines()
        sources = {}
        for line_number, line in enumerate(lines, 1):
            value = line.strip()
            if not value:
                continue
            if not value.isascii() or not value.isdecimal():
                raise ValueError(f"{args.ids_file}:{line_number}: expected a numeric document ID.")
            doc_id = int(value)
            sources[doc_id] = args.source_dir / f"{doc_id}.txt"
        print(f"Checking {len(sources)} documents in easy mode.", flush=True)
        reports = fill_document_titles(args.corpus, sources, dry_run=args.dry_run, easy=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    totals = Counter()
    fill_label = "would fill" if args.dry_run else "filled"
    for doc_id, report in reports.items():
        if isinstance(report, Exception):
            print(f"{sources[doc_id].name} | skipped | {report}")
            totals["skipped"] += 1
            continue

        filled = [article for article in report.articles if article.status == "filled"]
        blank = sum(article.title == "" for article in filled)
        positional = sum(article.positional and bool(article.title) for article in filled)
        conflicts = sum(article.status == "conflict" for article in report.articles)
        print(
            f"{sources[doc_id].name} | {fill_label}={len(filled) - blank} | positional={positional}"
            f" | blank={blank} | title conflicts={conflicts} | document name={report.law_name_status}"
        )
        totals.update(
            updated=int(report.has_changes), filled=len(filled) - blank,
            blank=blank, positional=positional, conflicts=conflicts,
        )

    updated_label = "would update" if args.dry_run else "updated"
    print(
        f"Documents {updated_label}={totals['updated']} | skipped={totals['skipped']} | "
        f"titles {fill_label}={totals['filled']} | positional={totals['positional']} | "
        f"blank={totals['blank']} | title conflicts={totals['conflicts']}"
    )
    if totals["skipped"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
