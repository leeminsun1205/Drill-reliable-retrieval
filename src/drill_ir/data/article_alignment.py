"""Align derived article metadata against the ordered headings in a local TXT."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from os.path import commonprefix
from pathlib import Path
import re
from typing import Literal
from unicodedata import normalize

from .article_titles import (
    _CorpusArticle,
    _SourceArticle,
    _apply_title,
    _body_key,
    _locked_corpus,
    _source_articles,
    _write_corpus,
)


_ALIGNMENT_HEADING = re.compile(
    r"^[^\S\n]*Điều[^\S\n]+(?P<number>[0-9]+)[^\S\n]*"
    r"(?:[.:,](?:(?:[^\S\n]+|(?=[^\W\d_]))(?P<title>\S[^\n]*)|[^\S\n]*))?$",
    re.IGNORECASE | re.MULTILINE,
)
_MAX_SHIFT = 3
_MIN_FRAGMENT_LENGTH = 24
_MIN_GROUP_COVERAGE_PERCENT = 60
_MIN_APPROXIMATE_SIMILARITY = 0.90
_MAX_FUZZY_LENGTH = 6_000
_FORMULA_CONTEXT = 256
_Method = Literal["exact", "approximate", "split", "merged", "formula_truncated"]
_METHOD_STRENGTH: dict[_Method, int] = {
    "exact": 4, "split": 3, "merged": 3, "approximate": 2, "formula_truncated": 2,
}


@dataclass(frozen=True)
class AlignedRecord:
    aid: int
    previous_number: str
    number: str
    title: str | None
    title_status: str


@dataclass(frozen=True)
class AlignmentGroup:
    method: _Method
    source_numbers: tuple[str, ...]
    records: tuple[AlignedRecord, ...]


@dataclass(frozen=True)
class ArticleAlignmentReport:
    law_id: str
    corpus_count: int
    source_count: int
    discarded_headings: int
    exact_anchors: int
    groups: tuple[AlignmentGroup, ...]
    unmatched_aids: tuple[int, ...]
    unmatched_source_numbers: tuple[str, ...]


@dataclass(frozen=True)
class _Match:
    corpus_start: int
    source_start: int
    corpus_width: int
    source_width: int
    method: _Method


@dataclass(frozen=True)
class _Path:
    score: tuple[int, int]
    matches: frozenset[_Match]


def _parse_source(text: str) -> tuple[list[_SourceArticle], int]:
    headings = list(_ALIGNMENT_HEADING.finditer(text))
    source: list[_SourceArticle] = []
    for article in _source_articles(text, headings):
        if source and source[-1].number == article.number:
            previous = source[-1]
            same_title = _body_key(previous.title) == _body_key(article.title)
            # Some pasted texts repeat the heading with just a list marker before the real copy.
            if same_title and min(len(previous.body_key), len(article.body_key)) <= 1:
                source[-1] = max((previous, article), key=lambda item: len(item.body_key))
                continue
        source.append(article)
    if not source:
        raise ValueError("The TXT has no recognizable article headings.")
    first = int(source[0].number)
    for expected, article in enumerate(source, first):
        if int(article.number) != expected:
            raise ValueError(f"TXT numbering is not consecutive. Expected Điều {expected}, found Điều {article.number}.")
    return source, len(headings) - len(source)


def _ordered_fragments(parts: list[str], whole: str) -> bool:
    offset = 0
    covered = 0
    for part in parts:
        if len(part) < _MIN_FRAGMENT_LENGTH:
            return False
        start = whole.find(part, offset)
        if start < 0:
            return False
        offset = start + len(part)
        covered += len(part)
    return 100 * covered >= _MIN_GROUP_COVERAGE_PERCENT * len(whole)


def _single_match(body: str, source: str) -> _Method | None:
    if not body or not source:
        return None
    if body == source:
        return "exact"
    shorter, longer = sorted((body, source), key=len)
    if len(body) >= 80 and len(source) - len(body) >= 32:
        prefix = len(commonprefix((body, source)))
        if prefix >= 80:
            suffix = body[prefix:]
            # A verified prefix can end at the cut, or reconnect to a verified suffix.
            if not suffix or (len(suffix) >= _MIN_FRAGMENT_LENGTH and source.endswith(suffix)):
                start = max(0, prefix - _FORMULA_CONTEXT)
                stop = prefix + (len(source) - len(body) if suffix else _FORMULA_CONTEXT)
                around_cut = source[start:stop]
                if "côngthức" in around_cut or ("trongđó:" in around_cut and "=" in around_cut):
                    return "formula_truncated"
    if (len(shorter) < _MIN_FRAGMENT_LENGTH
            or 2 * len(shorter) / (len(body) + len(source)) < _MIN_APPROXIMATE_SIMILARITY):
        return None
    if shorter in longer:
        return "approximate"
    if len(longer) > _MAX_FUZZY_LENGTH:
        return None
    if not (shorter[:_MIN_FRAGMENT_LENGTH] in longer or shorter[-_MIN_FRAGMENT_LENGTH:] in longer):
        return None
    matcher = SequenceMatcher(None, body, source, autojunk=False)
    if matcher.quick_ratio() >= _MIN_APPROXIMATE_SIMILARITY and matcher.ratio() >= _MIN_APPROXIMATE_SIMILARITY:
        return "approximate"
    return None


def _align_gap(
    corpus: list[str], source: list[str], start: tuple[int, int], end: tuple[int, int],
) -> frozenset[_Match]:
    if start[0] == end[0] or start[1] == end[1]:
        return frozenset()

    paths = {start: _Path((0, 0), frozenset())}

    def extend(target: tuple[int, int], path: _Path, match: _Match | None = None) -> None:
        i, j = target
        if i > end[0] or j > end[1] or abs(i - j) > _MAX_SHIFT:
            return
        candidate = path
        if match is not None:
            coverage = match.corpus_width + match.source_width
            score = (path.score[0] + coverage, path.score[1] + coverage * _METHOD_STRENGTH[match.method])
            candidate = _Path(score, path.matches | {match})
        existing = paths.get(target)
        if existing is None or candidate.score > existing.score:
            paths[target] = candidate
        elif candidate.score == existing.score:
            paths[target] = _Path(candidate.score, candidate.matches & existing.matches)

    for i in range(start[0], end[0] + 1):
        for j in range(max(start[1], i - _MAX_SHIFT), min(end[1], i + _MAX_SHIFT) + 1):
            path = paths.get((i, j))
            if path is None:
                continue
            extend((i + 1, j), path)
            extend((i, j + 1), path)
            if i == end[0] or j == end[1]:
                continue
            method = _single_match(corpus[i], source[j])
            if method is not None:
                extend((i + 1, j + 1), path, _Match(i, j, 1, 1, method))
            for width in range(2, _MAX_SHIFT + 2):
                if i + width <= end[0] and _ordered_fragments(corpus[i:i + width], source[j]):
                    extend((i + width, j + 1), path, _Match(i, j, width, 1, "split"))
                if j + width <= end[1] and _ordered_fragments(source[j:j + width], corpus[i]):
                    extend((i + 1, j + width), path, _Match(i, j, 1, width, "merged"))
    return paths[end].matches


def _match_articles(corpus: list[str], source: list[str]) -> tuple[list[_Match], int]:
    if abs(len(corpus) - len(source)) > _MAX_SHIFT:
        raise ValueError(f"Article count difference exceeds {_MAX_SHIFT} (TXT={len(source)}, corpus={len(corpus)}).")
    corpus_counts, source_counts = Counter(corpus), Counter(source)
    source_positions = {body: j for j, body in enumerate(source) if body and source_counts[body] == 1}
    anchors = [(i, source_positions[body]) for i, body in enumerate(corpus)
               if body in source_positions and corpus_counts[body] == 1]
    if not anchors:
        raise ValueError("No unique exact body match to anchor the alignment.")
    if any(j1 >= j2 for (_, j1), (_, j2) in zip(anchors, anchors[1:])):
        raise ValueError("Exact body matches disagree on the article order.")
    if any(abs(i - j) > _MAX_SHIFT for i, j in anchors):
        raise ValueError(f"An exact body match is displaced by more than {_MAX_SHIFT} positions.")

    matches = {_Match(i, j, 1, 1, "exact") for i, j in anchors}
    start = (0, 0)
    for end in (*anchors, (len(corpus), len(source))):
        matches.update(_align_gap(corpus, source, start, end))
        start = (end[0] + 1, end[1] + 1)
    return sorted(matches, key=lambda match: match.corpus_start), len(anchors)


def _number_updates(
    articles: list[_CorpusArticle], source: list[_SourceArticle], matches: list[_Match],
) -> tuple[AlignmentGroup, ...]:
    groups = []
    for match in matches:
        targets = articles[match.corpus_start:match.corpus_start + match.corpus_width]
        headings = source[match.source_start:match.source_start + match.source_width]
        first = headings[0]
        records = []
        for article in targets:
            old_number = article["article_number"]
            title, status = None, "missing"
            if first.title:
                applied = _apply_title(article, first, omit_body_as_title=True)
                title, status = applied.title, applied.status
            article["article_number"] = first.number
            records.append(AlignedRecord(article["aid"], old_number, first.number, title, status))
        groups.append(AlignmentGroup(match.method, tuple(head.number for head in headings), tuple(records)))
    return tuple(groups)


def align_article_numbers(
    corpus_path: Path, source_path: Path, document_id: int, *, apply: bool = False,
) -> ArticleAlignmentReport:
    """Preview or apply verified article numbers and fill blank titles for one document."""
    text = normalize("NFC", source_path.read_text(encoding="utf-8-sig"))
    source, discarded = _parse_source(text)
    with _locked_corpus(corpus_path) as (path, documents, mode):
        docs = [doc for doc in documents if doc["id"] == document_id]
        if len(docs) != 1:
            raise ValueError(f"Expected one document with id {document_id}, found {len(docs)}.")
        document = docs[0]
        articles = document["content"]
        if any("article_number" not in a or "article_title" not in a for a in articles):
            raise ValueError("The target must be a formatted corpus with article numbers and titles.")
        corpus_bodies = [_body_key(a["content_Article"] or "") for a in articles]
        source_bodies = [a.body_key or _body_key(a.title) for a in source]
        matches, anchor_count = _match_articles(corpus_bodies, source_bodies)
        groups = _number_updates(articles, source, matches)
        matched_aids = {record.aid for group in groups for record in group.records}
        matched_numbers = {number for group in groups for number in group.source_numbers}
        report = ArticleAlignmentReport(
            document["law_id"], len(articles), len(source), discarded, anchor_count, groups,
            tuple(a["aid"] for a in articles if a["aid"] not in matched_aids),
            tuple(a.number for a in source if a.number not in matched_numbers),
        )
        changed = any(
            record.previous_number != record.number or (record.title_status == "filled" and record.title)
            for group in groups for record in group.records
        )
        if apply and changed:
            _write_corpus(path, documents, mode)
        return report
