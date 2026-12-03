#!/usr/bin/env python3
"""Bulk export legal document TXT from the local VBPL snapshot."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import (
    LOCAL_EDITABLE_CORPUS,
    LOCAL_LEGAL_TEXT_DIR,
    LOCAL_STATS_DIR,
    LOCAL_VBPL_DIR,
)
from drill_ir.data.vbpl_snapshot import export_vbpl_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-id", type=int, required=True)
    parser.add_argument("--end-id", type=int, default=2156)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--snapshot-dir", type=Path, default=LOCAL_VBPL_DIR)
    parser.add_argument("--output-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    parser.add_argument("--source-revision", default="8977887f17be2defae4c5171d55562e1cde7d695")
    parser.add_argument("--include-archive", action="store_true", help="Try the legacy snapshot for documents without an export")
    args = parser.parse_args()
    report_dir = args.output_dir
    if report_dir.resolve() == LOCAL_LEGAL_TEXT_DIR.resolve():
        report_dir = LOCAL_STATS_DIR
    report_path = report_dir / "vbpl-report.json"

    try:
        counts = export_vbpl_snapshot(
            args.corpus, args.snapshot_dir, args.output_dir, args.start_id, args.end_id,
            source_revision=args.source_revision, include_archive=args.include_archive, report_path=report_path,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps(counts, ensure_ascii=False))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
