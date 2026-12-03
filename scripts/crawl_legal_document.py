#!/usr/bin/env python3
"""Read one legal document by URL or saved HTML and export its body as TXT."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drill_ir.data.paths import LOCAL_EDITABLE_CORPUS, LOCAL_LEGAL_TEXT_DIR
from drill_ir.data.legal_source_text import extract_legal_text, write_legal_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int, help="Numeric document id in the corpus")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="URL of a permitted full-text HTML page")
    source.add_argument("--html", type=Path, help="Local HTML file saved from the full-text page")
    parser.add_argument("--corpus", type=Path, default=LOCAL_EDITABLE_CORPUS)
    parser.add_argument("--output-dir", type=Path, default=LOCAL_LEGAL_TEXT_DIR)
    args = parser.parse_args()

    try:
        with args.corpus.open(encoding="utf-8") as stream:
            documents = [row for row in json.load(stream) if row["id"] == args.id]
        if len(documents) != 1:
            raise ValueError(f"Expected one corpus document with id {args.id}, found {len(documents)}.")
        document = documents[0]
        if args.url:
            if not args.url.startswith(("https://", "http://")):
                raise ValueError("--url must be an HTTP or HTTPS URL.")
            with urlopen(args.url, timeout=20) as response:
                html = response.read()
                encoding = response.headers.get_content_charset() or "utf-8-sig"
                origin = response.geturl()
        else:
            html = args.html.read_bytes()
            encoding = "utf-8-sig"
            origin = str(args.html)
        text, issue_date, headings = extract_legal_text(html.decode(encoding), document["law_id"])

        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / f"{args.id}.txt"
        write_legal_text(output, text)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps({
        "id": args.id,
        "law_id": document["law_id"],
        "issue_date": issue_date,
        "source": origin,
        "read_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(html).hexdigest(),
        "headings": headings,
        "corpus_records": len(document["content"]),
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
