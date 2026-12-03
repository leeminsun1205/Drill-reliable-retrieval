"""Read document names and match article titles from a local legal text."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
import fcntl
import json
import os
from pathlib import Path
import re
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict
from unicodedata import normalize


_ARTICLE_HEADING = re.compile(
    r"^[^\S\n]*Điều[^\S\n]+(?P<number>[0-9]+)\."
    r"(?:[^\S\n]+|(?=[^\W\d_]))(?P<title>\S[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_SECTION_HEADING = re.compile(
    r"^[^\S\n]*(?:Phần|Chương|Mục|Tiểu mục)[^\S\n]+(?:[IVXLCDM]+|[0-9]+)"
    r"(?=[^\S\n]*(?:$|[.:]))",
    re.IGNORECASE | re.MULTILINE,
)
_DOCUMENT_TYPE = re.compile(
    r"(?:BỘ LUẬT|LUẬT|PHÁP LỆNH|NGHỊ ĐỊNH|NGHỊ QUYẾT|QUYẾT ĐỊNH|"
    r"THÔNG TƯ(?: LIÊN TỊCH)?|CHỈ THỊ)",
    re.IGNORECASE,
)
_DOCUMENT_NAME_BOUNDARY = re.compile(
    r"^(?:(?:Căn cứ|Theo đề nghị|Xét đề nghị)\b|Số\s*:|[IVXLCDM]+\.\s)",
    re.IGNORECASE,
)
_BODY_TYPOGRAPHY = str.maketrans({
    "‐": "-", "‑": "-", "–": "-", "—": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...",
})
_MIN_EXACT_MATCH_PERCENT = 30
_MIN_MISMATCH_EXACT_PERCENT = 80
_MIN_BODY_SIMILARITY = 0.85


class _CorpusArticle(TypedDict):
    aid: int
    content_Article: str
    article_number: str
    article_title: str


class _CorpusDocument(TypedDict):
    id: int
    law_id: str
    law_name: str
    content: list[_CorpusArticle]


@dataclass(frozen=True)
class _SourceArticle:
    number: str
    title: str
    body_key: str


@dataclass(frozen=True)
class ArticleTitleResult:
    aid: int
    status: Literal["filled", "already_set", "conflict", "missing", "ambiguous"]
    source_number: str | None = None
    title: str | None = None
    similarity: float | None = None
    positional: bool = False


@dataclass(frozen=True)
class DocumentTitleResult:
    law_id: str
    law_name: str | None
    law_name_status: Literal["filled", "already_set", "conflict", "missing"]
    articles: list[ArticleTitleResult]
    heading_count: int
    exact_match_count: int

    @property
    def is_complete(self) -> bool:
        complete = {"filled", "already_set"}
        return self.law_name_status in complete and all(article.status in complete for article in self.articles)

    @property
    def has_changes(self) -> bool:
        return self.law_name_status == "filled" or any(
            article.status == "filled" and article.title for article in self.articles
        )


_DocumentReports = dict[int, DocumentTitleResult | OSError | ValueError]


def extract_law_name(source_text: str) -> str | None:
    """Read the title block below a standalone document-type line."""
    lines = iter(source_text.strip().splitlines())
    document_type = " ".join(next(lines, "").split())
    if not _DOCUMENT_TYPE.fullmatch(document_type):
        return None

    title_lines = []
    for raw_line in lines:
        line = " ".join(raw_line.split())
        if not line and not title_lines:
            continue
        if (
            not line.isupper()
            or _DOCUMENT_NAME_BOUNDARY.match(line)
            or _ARTICLE_HEADING.match(line)
            or _SECTION_HEADING.match(line)
        ):
            break
        title_lines.append(line)
    return " ".join(title_lines) if title_lines else None


def _body_key(text: str) -> str:
    normalized = normalize("NFC", text).casefold().translate(_BODY_TYPOGRAPHY)
    return "".join(normalized.split())


def _source_articles(text: str, headings: list[re.Match[str]]) -> list[_SourceArticle]:
    end_offsets = [heading.start() for heading in headings[1:]] + [len(text)]
    articles = []
    for heading, end in zip(headings, end_offsets):
        body = text[heading.end():end]
        section = _SECTION_HEADING.search(body)
        if section:
            body = body[:section.start()]
        articles.append(_SourceArticle(heading["number"], (heading["title"] or "").strip(), _body_key(body)))
    return articles


def _apply_title(
    article: _CorpusArticle, source: _SourceArticle, similarity: float | None = None, *,
    positional: bool = False, omit_body_as_title: bool = False,
) -> ArticleTitleResult:
    current_title = article["article_title"]
    title = source.title
    if current_title == title:
        status = "already_set"
    elif current_title:
        status = "conflict"
    else:
        status = "filled"
        if omit_body_as_title and _body_key(title) == _body_key(article["content_Article"] or ""):
            title = ""
        else:
            article["article_title"] = title
    return ArticleTitleResult(article["aid"], status, source.number, title, similarity, positional)


def _fill_titles(
    articles: list[_CorpusArticle], source_articles: list[_SourceArticle], *, easy: bool = False,
) -> tuple[list[ArticleTitleResult], int]:
    body_keys = [_body_key(article["content_Article"] or "") for article in articles]
    corpus_counts = Counter(body_keys)
    source_positions: defaultdict[str, list[int]] = defaultdict(list)
    for position, source in enumerate(source_articles):
        if source.body_key:
            source_positions[source.body_key].append(position)

    exact_matches = {}
    for position, body in enumerate(body_keys):
        matches = source_positions.get(body, [])
        if len(matches) == 1 and corpus_counts[body] == 1:
            exact_matches[position] = matches[0]

    counts_match = len(articles) == len(source_articles)
    if not counts_match:
        larger_count = max(len(articles), len(source_articles))
        if 100 * len(exact_matches) <= _MIN_MISMATCH_EXACT_PERCENT * larger_count:
            raise ValueError(
                f"Article count mismatch: source has {len(source_articles)} headings, "
                f"corpus has {len(articles)} article records. Exact matches: "
                f"{len(exact_matches)}/{larger_count}, require more than {_MIN_MISMATCH_EXACT_PERCENT}%."
            )
    positions_match = all(position == source_position for position, source_position in exact_matches.items())
    if easy and not positions_match:
        raise ValueError("Easy mode found an exact body match at a different position.")
    # Comparing at the same position is safe only with equal counts and unshifted exact matches.
    allow_approximate = (
        counts_match
        and 100 * len(exact_matches) >= _MIN_EXACT_MATCH_PERCENT * len(articles)
        and positions_match
    )

    results = []
    for position, (article, body) in enumerate(zip(articles, body_keys, strict=True)):
        if position in exact_matches:
            results.append(_apply_title(article, source_articles[exact_matches[position]], omit_body_as_title=easy))
            continue
        if body in source_positions:
            results.append(ArticleTitleResult(article["aid"], "ambiguous"))
            continue
        source = source_articles[position] if allow_approximate else None
        if (
            source is not None and body and source.body_key and corpus_counts[body] == 1
            and len(source_positions[source.body_key]) == 1 and source.body_key not in corpus_counts
        ):
            similarity = SequenceMatcher(None, body, source.body_key, autojunk=False).ratio()
            if similarity >= _MIN_BODY_SIMILARITY:
                results.append(_apply_title(article, source, similarity, omit_body_as_title=easy))
                continue
        results.append(ArticleTitleResult(article["aid"], "missing"))

    if easy:
        if not any(result.status in {"filled", "already_set"} for result in results):
            raise ValueError("Easy mode requires at least one title matched by the regular rules.")
        for position, result in enumerate(results):
            if result.status in {"missing", "ambiguous"}:
                results[position] = _apply_title(
                    articles[position], source_articles[position], positional=True, omit_body_as_title=True,
                )
    return results, len(exact_matches)


def _write_corpus(path: Path, documents: list[_CorpusDocument], mode: int) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(documents, stream, ensure_ascii=False, indent=4)
            stream.write("\n")
            stream.close()
            temporary_path.chmod(mode)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def _locked_corpus(corpus_path: Path) -> Iterator[tuple[Path, list[_CorpusDocument], int]]:
    path = corpus_path.resolve(strict=True)
    while True:
        with path.open(encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            opened_file = os.fstat(stream.fileno())
            # Another invocation may have replaced the file while we waited.
            if not os.path.samestat(opened_file, path.stat()):
                continue
            yield path, json.load(stream), S_IMODE(opened_file.st_mode)
            return


def _fill_document(
    document: _CorpusDocument, source_path: Path, *, allow_count_mismatch: bool, easy: bool,
) -> DocumentTitleResult:
    source_text = normalize("NFC", source_path.read_text(encoding="utf-8-sig"))
    headings = list(_ARTICLE_HEADING.finditer(source_text))
    document_id = document["id"]
    law_id = document["law_id"]
    articles = document["content"]
    if len(headings) != len(articles) and (easy or not allow_count_mismatch):
        raise ValueError(
            f"Article count mismatch for id {document_id} ({law_id}): "
            f"source has {len(headings)} headings, corpus has {len(articles)} article records."
        )
    if not articles:
        raise ValueError(f"Document id {document_id} ({law_id}) has no article records.")
    if any("article_title" not in article for article in articles):
        raise ValueError("The target document must have the derived 'article_title' field.")
    results, exact_count = _fill_titles(articles, _source_articles(source_text, headings), easy=easy)
    law_name = extract_law_name(source_text)
    current_name = document.get("law_name", "")
    if law_name is None:
        status = "missing"
    elif current_name == law_name:
        status = "already_set"
    elif current_name:
        status = "conflict"
    else:
        document["law_name"] = law_name
        status = "filled"
    return DocumentTitleResult(law_id, law_name, status, results, len(headings), exact_count)


def _fill_corpus_titles(
    corpus_path: Path, select_sources: Callable[[Iterable[int]], Mapping[int, Path]], *,
    dry_run: bool = False, complete_only: bool = False, allow_count_mismatch: bool = False, easy: bool = False,
) -> _DocumentReports:
    with _locked_corpus(corpus_path) as (path, documents, mode):
        positions_by_id: defaultdict[int, list[int]] = defaultdict(list)
        for position, document in enumerate(documents):
            positions_by_id[document["id"]].append(position)

        reports: _DocumentReports = {}
        changed = False
        for document_id, source_path in select_sources(positions_by_id).items():
            matches = positions_by_id[document_id]
            if len(matches) != 1:
                reports[document_id] = ValueError(
                    f"Expected one document with id {document_id}, found {len(matches)}."
                )
                continue
            position = matches[0]
            document = documents[position]
            if complete_only:
                document = document.copy()
                document["content"] = [article.copy() for article in document["content"]]
            try:
                report = _fill_document(document, source_path, allow_count_mismatch=allow_count_mismatch, easy=easy)
            except (OSError, ValueError) as error:
                reports[document_id] = error
                continue
            reports[document_id] = report
            if report.has_changes and (not complete_only or report.is_complete):
                documents[position] = document
                changed = True
        if changed and not dry_run:
            _write_corpus(path, documents, mode)
        return reports


def fill_document_titles(
    corpus_path: Path, sources: Mapping[int, Path], *, dry_run: bool = False,
    allow_count_mismatch: bool = False, easy: bool = False,
) -> _DocumentReports:
    """Process available source files and save successful changes in one write."""
    return _fill_corpus_titles(
        corpus_path, lambda _ids: sources,
        dry_run=dry_run, allow_count_mismatch=allow_count_mismatch, easy=easy,
    )


def fill_remaining_titles(corpus_path: Path, source_dir: Path, start_id: int) -> tuple[list[int], list[int]]:
    """Return newly completed and unresolved document IDs in ascending order."""
    def select_sources(document_ids: Iterable[int]) -> dict[int, Path]:
        return {doc_id: source_dir / f"{doc_id}.txt" for doc_id in sorted(document_ids) if doc_id >= start_id}

    reports = _fill_corpus_titles(corpus_path, select_sources, complete_only=True)
    filled = []
    remaining = []
    for doc_id, report in reports.items():
        if isinstance(report, Exception) or not report.is_complete:
            remaining.append(doc_id)
        elif report.has_changes:
            filled.append(doc_id)
    return filled, remaining


def fill_article_titles(
    corpus_path: Path, source_path: Path, document_id: int, *, dry_run: bool = False, easy: bool = False,
) -> DocumentTitleResult:
    """Fill an empty document name and article titles, or preview the changes."""
    result = fill_document_titles(
        corpus_path, {document_id: source_path}, dry_run=dry_run, allow_count_mismatch=True, easy=easy,
    )[document_id]
    if isinstance(result, Exception):
        raise result
    return result
