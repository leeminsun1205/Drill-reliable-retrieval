"""Audit stored article numbers and titles against local source text."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cached_property, lru_cache
import re
from pathlib import Path
from unicodedata import normalize

from .article_titles import _source_articles

_HEADING_END = (
    r"[^\S\n]+(?P<number>[0-9]+[a-zđ]?)[^\S\n]*"
    r"(?:[.:,](?:(?:[^\S\n]+|(?=[^\W\d_]))(?P<title>\S[^\n]*)|[^\S\n]*))?$"
)
_LEGACY_HEADING = re.compile(r"^[^\S\n]*Điều" + _HEADING_END, re.I | re.M)
_HEADING = re.compile(
    r'^[^\S\n]*(?P<quote>[“"])?(?:Điều\.?|Điền|Đỉều|Điểu|Điêu)' + _HEADING_END, re.I | re.M,
)
_AMENDMENT_OPENING = re.compile(
    r'\bnhư\s+sau[.:]?\s*(?P<quote>[“"])|^[ \t]*(?P<heading_quote>[“"])(?=Điều|Chương|Mục)',
    re.IGNORECASE | re.MULTILINE,
)
_AMENDS_ARTICLE = re.compile(r"(?:bổ sung|sửa đổi)[^\n]*?\bĐiều\s+(\d+[a-zđ]?)\b[^\n]*như sau[.:]?\s*$",
                            re.IGNORECASE)
_MIN_EVIDENCE_CHARS = 40
_STRONG_SIMILARITY = 0.92
_MIN_ALTERNATIVE_MARGIN = 0.10
_MIN_RUNNER_UP_MARGIN = 0.05


def _key(value: str) -> str:
    return "".join(char for char in normalize("NFC", value).casefold() if char.isalnum())


@lru_cache(maxsize=256)
def _grams(body: str) -> Counter[str]:
    width = 5
    return Counter(body[index:index + width] for index in range(max(1, len(body) - width + 1)))


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    a, b = _grams(left), _grams(right)
    if len(a) > len(b):
        a, b = b, a
    overlap = sum(min(count, b[gram]) for gram, count in a.items() if gram in b)
    return 2 * overlap / (a.total() + b.total())


@dataclass(frozen=True)
class SourceHeading:
    number: str
    title: str
    path: str
    line: int

    @cached_property
    def key(self) -> tuple[str, str]:
        return self.number, _key(self.title)


@dataclass(frozen=True)
class SourceArticle:
    heading: SourceHeading
    body: str
    parent: SourceHeading | None = None

    @property
    def citation(self) -> SourceHeading:
        return self.parent or self.heading


@dataclass(frozen=True)
class Evidence:
    article: SourceArticle
    score: float
    method: str

    @property
    def heading(self) -> SourceHeading:
        return self.article.citation


@dataclass(frozen=True)
class ArticleAudit:
    id: int
    law_id: str
    aid: int
    article_number: str
    article_title: str
    status: str
    heading_similarity_pct: float | None
    source_number: str = ""
    source_title: str = ""
    source_similarity_pct: float | None = None
    evidence: str = ""
    source_path: str = ""
    source_line: int | None = None
    quoted_number: str = ""
    prior_heading_similarity_pct: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _quote_spans(text: str) -> list[tuple[int, int]]:
    openings = {
        match.start(match.lastgroup) for match in _AMENDMENT_OPENING.finditer(text)
    }
    spans = [(start, text.find("”", start + 1)) for start in openings if text[start] == "“"]
    stack = []
    for match in re.finditer('"', text):
        position, char = match.start(), match[0]
        if not stack:
            if position in openings:
                stack.append((position, char))
            continue
        current = stack[-1][1]
        if position > 0 and text[position - 1].isspace() and not text[position + 1:position + 2].isspace():
            stack.append((position, char))
        elif current == char:
            start, _ = stack.pop()
            if start in openings:
                spans.append((start, position))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _parse_source(text: str, path: Path, *, legacy: bool = False) -> list[SourceArticle]:
    pattern = _LEGACY_HEADING if legacy else _HEADING
    matches = list(pattern.finditer(text))
    newlines = [match.start() for match in re.finditer("\n", text)]
    quotes = [] if legacy else _quote_spans(text)
    quote_starts = [start for start, _ in quotes]
    last_outer = None
    articles = []
    for match, article in zip(matches, _source_articles(text, matches), strict=True):
        start = match.start()
        quote_index = bisect_right(quote_starts, start) - 1
        within_quote = quote_index >= 0 and start < quotes[quote_index][1]
        heading = SourceHeading(article.number.casefold(), article.title, str(path),
                                bisect_right(newlines, start) + 1)
        parent = None
        if not legacy and last_outer:
            preceding = _AMENDS_ARTICLE.search(text[max(0, start - 220):start])
            unquoted_amendment = preceding and preceding[1].casefold() == heading.number
            if within_quote or match["quote"] or unquoted_amendment:
                parent = last_outer
        articles.append(SourceArticle(heading, _key(article.body_key), parent))
        if parent is None:
            last_outer = heading
    return articles


def _make_index(articles: list[SourceArticle], field) -> dict:
    index = defaultdict(list)
    for article in articles:
        index[field(article)].append(article)
    return index


def _prior_heading_similarity(
    body: str, expected: tuple[str, str], old_bodies: dict, old_headings: dict,
) -> float | None:
    same_heading = old_headings.get(expected)
    if not same_heading:
        return None
    exact = {a.heading.key for a in old_bodies.get(body, ()) if a.heading.title}
    if expected in exact or (len(body) >= _MIN_EVIDENCE_CHARS and len(exact) == 1):
        return None
    return _percent(max(_similarity(body, a.body) for a in same_heading))


def _percent(score: float) -> float:
    return round(score * 100, 2)


def _compare(body: str, article: SourceArticle) -> Evidence:
    score = _similarity(body, article.body)
    method = "exact" if score == 1 and body == article.body else "five_gram"
    if method != "exact":
        short, long = sorted((body, article.body), key=len)
        if len(short) >= _MIN_EVIDENCE_CHARS and short in long:
            method = "fragment"
    return Evidence(article, score, method)


def _anchors(body: str) -> list[str]:
    if len(body) < _MIN_EVIDENCE_CHARS:
        return []
    end = len(body) - 24
    return [body[index:index + 24] for index in (0, end // 4, end // 2, 3 * end // 4, end)]


def _candidate_evidence(
    body: str, expected: tuple[str, str], source: list[SourceArticle],
    by_body: dict,
) -> list[Evidence]:
    # Fast path for the majority of records. No pairwise scoring is needed.
    direct = [a for a in by_body.get(body, ()) if body and a.heading.key == expected]
    if direct:
        return [Evidence(replace(direct[0], parent=None), 1.0, "exact")]
    direct = [a for a in by_body.get(body, ()) if body and a.citation.key == expected]
    if direct:
        return [Evidence(direct[0], 1.0, "exact")]
    evidence_by_heading = {}
    anchors = _anchors(body)
    for article in source:
        if article.parent and article.heading.key == expected:
            article = replace(article, parent=None)
        key = article.citation.key
        if (key != expected and article.body != body and key[0] != expected[0]
                and key[1] != expected[1] and not any(seed in article.body for seed in anchors)):
            continue
        # Keep the expected pair even if its content differs substantially.
        if not article.body and key != expected:
            continue
        evidence = _compare(body, article)
        previous = evidence_by_heading.get(key)
        if previous is None or (evidence.score, evidence.method == "fragment") > (
            previous.score, previous.method == "fragment",
        ):
            evidence_by_heading[key] = evidence
    return sorted(evidence_by_heading.values(), key=lambda match: -match.score)


def _classify(
    body: str, expected: tuple[str, str], evidence: list[Evidence], has_source: bool,
    verified_paths: set[str], confirmed_headings: set[SourceHeading],
) -> tuple[str, Evidence | None, Evidence | None]:
    same = next((match for match in evidence if match.heading.key == expected), None)
    if same and same.method == "exact":
        return ("quoted_amendment" if same.article.parent else "exact"), same, same
    alternatives = [match for match in evidence if match.heading.key != expected]
    if alternatives and len(body) >= _MIN_EVIDENCE_CHARS:
        best, *others = alternatives
        current_score = same.score if same else 0.0
        runner_up = others[0].score if others else 0.0
        if best.method == "exact" or (
            best.score >= _STRONG_SIMILARITY and best.heading.path in verified_paths
        ):
            if best.score - current_score >= _MIN_ALTERNATIVE_MARGIN:
                if best.score - runner_up < _MIN_RUNNER_UP_MARGIN:
                    return "ambiguous", same, best
                if best.heading.number == expected[0] and not best.heading.title:
                    return "source_heading_without_title", same, best
                if same and best.heading.number != expected[0] and best.heading in confirmed_headings:
                    return "body_matches_other_article", same, best
                status = "number_mismatch" if best.heading.number != expected[0] else "title_mismatch"
                return status, same, best
    if same:
        if same.method == "fragment":
            return "same_heading_fragment", same, same
        if same.score >= 0.80:
            return "same_heading_variant", same, same
        return "heading_only", same, same
    return ("unresolved" if has_source else "no_source"), None, evidence[0] if evidence else None


def audit_document(document: dict, source_dirs: list[Path]) -> list[ArticleAudit]:
    records = document["content"]
    titled = [record for record in records if (record.get("article_title") or "").strip()]
    if not titled:
        return []
    source, legacy_source = [], []
    for directory in source_dirs:
        path = directory / f"{document['id']}.txt"
        if not path.is_file():
            continue
        text = normalize("NFC", path.read_text(encoding="utf-8-sig", errors="replace"))
        source.extend(_parse_source(text, path))
        if len(titled) == len(records):
            legacy_source.extend(_parse_source(text, path, legacy=True))
    by_body = _make_index(source, lambda a: a.body)
    old_bodies = _make_index([article for article in legacy_source if article.body], lambda a: a.body)
    old_headings = _make_index(legacy_source, lambda a: a.heading.key)
    inputs = [
        (record, _key(record["content_Article"] or ""),
         (str(record.get("article_number") or "").strip().casefold(), _key(record["article_title"])))
        for record in titled
    ]
    confirmed_headings = {
        article.heading for _, body, expected in inputs if len(body) >= _MIN_EVIDENCE_CHARS
        for article in by_body.get(body, ()) if article.heading.key == expected
    }
    verified_paths = {heading.path for heading in confirmed_headings}
    results = []
    for record, body, expected in inputs:
        evidence = _candidate_evidence(body, expected, source, by_body)
        status, same, best = _classify(body, expected, evidence, bool(source), verified_paths, confirmed_headings)
        results.append(ArticleAudit(
            document["id"], document["law_id"], record["aid"], expected[0], record["article_title"],
            status, _percent(same.score) if same else None,
            best.heading.number if best else "", best.heading.title if best else "",
            _percent(best.score) if best else None, best.method if best else "",
            best.heading.path if best else "", best.heading.line if best else None,
            best.article.heading.number if best and best.article.parent else "",
            _prior_heading_similarity(body, expected, old_bodies, old_headings),
        ))
    return results
