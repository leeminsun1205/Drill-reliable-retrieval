#!/usr/bin/env python3
"""Check or apply article numbering corrections using a local source TXT."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR
from drill_ir.data.article_alignment import align_article_numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int, help="Document ID in the formatted corpus")
    parser.add_argument("--source-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--apply", action="store_true", help="Save the proposed corrections to the formatted corpus")
    args = parser.parse_args()

    source_path = args.source_dir / f"{args.id}.txt"
    try:
        report = align_article_numbers(args.corpus, source_path, args.id, apply=args.apply)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{source_path}: {error}\n")

    print(f"id={args.id} | law_id={report.law_id} | TXT headings={report.source_count} | corpus records={report.corpus_count}")
    print(f"Exact anchors={report.exact_anchors} | duplicate heading artifacts removed={report.discarded_headings}")
    number_changes = 0
    titles_filled = 0
    for group in report.groups:
        records = group.records
        special = group.method in {"split", "merged", "formula_truncated"}
        if special:
            print(f"{group.method} | TXT articles={', '.join(group.source_numbers)} | aids={', '.join(str(r.aid) for r in records)}")
        for record in records:
            renumbered = record.previous_number != record.number
            filled = record.title_status == "filled" and bool(record.title)
            number_changes += renumbered
            titles_filled += filled
            if special or renumbered or filled or record.title_status == "conflict":
                title = f" | {record.title}" if record.title else ""
                print(
                    f"aid={record.aid} | {record.previous_number or '(blank)'} -> {record.number}"
                    f" | {group.method} | title {record.title_status}{title}"
                )
    if report.unmatched_aids:
        print("Unmatched corpus aids: " + ", ".join(map(str, report.unmatched_aids)))
    if report.unmatched_source_numbers:
        print("Unmatched TXT articles: " + ", ".join(report.unmatched_source_numbers))
    label = "Applied" if args.apply else "Preview"
    print(f"{label} | article numbers changed={number_changes} | nonblank titles filled={titles_filled}")


if __name__ == "__main__":
    main()
