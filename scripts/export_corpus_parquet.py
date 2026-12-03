#!/usr/bin/env python3
"""Export the maintained corpus JSON to the local Parquet corpus."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.corpus_export import export_corpus_parquet
from drill_ir.data.paths import LOCAL_DATASET_DIR, LOCAL_EDITABLE_CORPUS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--output", type=Path, default=LOCAL_DATASET_DIR / "parquet" / "legal-corpus.parquet")
    args = parser.parse_args()
    try:
        documents = export_corpus_parquet(args.corpus, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported {documents:,} documents to {args.output}")


if __name__ == "__main__":
    main()
