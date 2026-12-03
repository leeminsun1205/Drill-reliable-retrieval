#!/usr/bin/env python3
"""Fill complete documents and list the IDs that still need work."""

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR, LOCAL_STATS_DIR
from drill_ir.data.article_titles import fill_remaining_titles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-id", type=int, default=181, help="First document ID to check (default: 181)")
    parser.add_argument("--source-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    args = parser.parse_args()

    try:
        corpus = args.corpus.resolve(strict=True)
        report_dir = LOCAL_STATS_DIR if corpus == LOCAL_EDITABLE_CORPUS.resolve() else corpus.parent
        report_dir.mkdir(parents=True, exist_ok=True)
        remain_path = report_dir.resolve() / "remain.txt"
        if remain_path == corpus:
            raise ValueError("The corpus and remaining-ID report must be different files.")
        with NamedTemporaryFile(dir=remain_path.parent, encoding="utf-8", mode="w", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                filled, remaining = fill_remaining_titles(corpus, args.source_dir, args.start_id)
                stream.writelines(f"{doc_id}\n" for doc_id in remaining)
                stream.close()
                temporary.replace(remain_path)
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    for doc_id in filled:
        print(f"{doc_id}.txt")


if __name__ == "__main__":
    main()
