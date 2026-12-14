#!/usr/bin/env python3
"""Launch cross-encoder training from the repository checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.reranking.train_cross_encoder import main


if __name__ == "__main__":
    main()
