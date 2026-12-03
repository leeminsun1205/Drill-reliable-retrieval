#!/usr/bin/env python3
"""Fill document names and article titles from local text files."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR
from drill_ir.data.article_titles import DocumentTitleResult, fill_article_titles, fill_document_titles


def print_document_report(
    document_id: int, source_path: Path, report: DocumentTitleResult, *, dry_run: bool,
) -> None:
    print(f"id={document_id} | law_id={report.law_id} | source={source_path}")
    print(f"TXT headings={report.heading_count} | exact matches={report.exact_match_count}/{len(report.articles)}")
    if report.heading_count != len(report.articles):
        coverage = report.exact_match_count / max(report.heading_count, len(report.articles))
        print(f"Article count mismatch | corpus records={len(report.articles)} | exact coverage={coverage:.1%}")
    name_status = (
        "would_fill" if dry_run and report.law_name_status == "filled" else report.law_name_status
    )
    name = f" | {report.law_name}" if report.law_name else ""
    print(f"law_name | {name_status}{name}")
    for position, result in enumerate(report.articles, 1):
        status = "would_fill" if dry_run and result.status == "filled" else result.status
        heading = (
            f" | Điều {result.source_number}. {result.title}"
            if result.title else f" | corpus_position={position}"
        )
        if result.title == "":
            heading = f" | Điều {result.source_number} | title left empty (same as body)"
        method = f" | approximate={result.similarity:.1%}" if result.similarity is not None else ""
        if result.positional:
            method = " | positional (easy)"
        print(f"aid={result.aid} | {status}{heading}{method}")
    filled = sum(result.status == "filled" for result in report.articles)
    blank = sum(result.status == "filled" and result.title == "" for result in report.articles)
    blank_note = f" ({blank} left blank)" if blank else ""
    label = "Would fill" if dry_run else "Filled"
    print(f"{label} {filled} of {len(report.articles)} article titles{blank_note}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int, help="Document ID or first ID of a range")
    parser.add_argument("end_id", metavar="END_ID|easy", nargs="?", help="Last ID of a range, or 'easy' for a single ID")
    parser.add_argument("--source-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--dry-run", action="store_true", help="Preview matches without saving")
    args = parser.parse_intermixed_args()

    if args.end_id in {None, "easy"}:
        source_path = args.source_dir / f"{args.id}.txt"
        try:
            report = fill_article_titles(
                args.corpus, source_path, args.id, dry_run=args.dry_run, easy=args.end_id == "easy",
            )
        except (OSError, ValueError) as error:
            parser.exit(1, f"{source_path}: {error}\n")
        print_document_report(args.id, source_path, report, dry_run=args.dry_run)
        return

    try:
        end_id = int(args.end_id)
    except ValueError:
        parser.error("expected an integer end_id or 'easy'")
    if end_id < args.id:
        parser.error("end_id must be greater than or equal to id")
    sources = {document_id: args.source_dir / f"{document_id}.txt" for document_id in range(args.id, end_id + 1)}
    try:
        reports = fill_document_titles(args.corpus, sources, dry_run=args.dry_run)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.corpus}: {error}\n")

    skipped = 0
    for document_id, report in reports.items():
        source_path = sources[document_id]
        if isinstance(report, Exception):
            print(f"id={document_id} | skipped | source={source_path} | {report}")
            skipped += 1
            continue
        print_document_report(document_id, source_path, report, dry_run=args.dry_run)
    print(f"Documents checked: {len(reports) - skipped}/{len(reports)} | skipped: {skipped}")
    if skipped:
        parser.exit(1)


if __name__ == "__main__":
    main()
