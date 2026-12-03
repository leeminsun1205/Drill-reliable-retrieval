"""Convert an HTML legal document with a visible header to local corpus TXT."""

from html.parser import HTMLParser
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from .article_titles import _ARTICLE_HEADING, _DOCUMENT_TYPE


_BLOCKS = frozenset({"article", "div", "p", "li", "section", "tr", "h1", "h2", "h3", "h4", "h5", "h6"})
_HIDDEN = frozenset({"head", "script", "style", "noscript", "template"})
_SOURCE_NUMBER = re.compile(r"^(?:[\w]+ +)?Số(?: +ký +hiệu)? *: *(?P<number>.+)$", re.IGNORECASE)
_ISSUE_DATE = re.compile(r"\bngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})\b", re.IGNORECASE)
_CLOSING = re.compile(r"^(?:Nơi nhận\s*:|PHỤ LỤC\s*$|(?:TM|KT|TL|TUQ)\.\s+.+|\(Đã ký\)\s*$)", re.IGNORECASE)
_PREAMBLE = re.compile(r"^(?:Căn cứ|Theo đề nghị|Xét đề nghị)\b", re.IGNORECASE)
_SEPARATOR = re.compile(r"[-_–—]{3,}")


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HIDDEN:
            self.hidden.append(tag)
        if not self.hidden and (tag == "br" or tag in _BLOCKS):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if self.hidden[-1] == tag:
                self.hidden.pop()
            return
        if tag in _BLOCKS:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append("\t")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def _number_key(value: str) -> str:
    return "".join(normalize("NFC", value).split()).casefold()


def _html_lines(html: str) -> list[str]:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return [line.strip() for line in normalize("NFC", "".join(parser.parts)).splitlines() if line.strip()]


def _header_numbers(lines: list[str]) -> list[tuple[int, str]]:
    return [
        (index, match["number"]) for index, line in enumerate(lines)
        if (match := _SOURCE_NUMBER.fullmatch(re.split(r"\t|\s+\|\s+", line, maxsplit=1)[0].strip()))
    ]


def _trim_article_body(lines: list[str], start: int, *, allow_eof: bool = False) -> tuple[str, int]:
    first_article = next((index for index in range(start + 1, len(lines)) if _ARTICLE_HEADING.fullmatch(lines[index])), None)
    if first_article is None:
        raise ValueError("The source has no article headings.")
    title_end = next((index for index in range(start + 1, first_article) if _PREAMBLE.match(lines[index])), None)
    if title_end is None or title_end == start + 1:
        raise ValueError("Expected a title followed by a preamble.")
    end = next((index for index in range(first_article + 1, len(lines)) if _CLOSING.match(lines[index])), None)
    if end is None and not allow_eof:
        raise ValueError("The source has no recognized closing block after the articles.")

    title_lines = lines[start + 1:title_end]
    separator = next((index for index, line in enumerate(title_lines) if _SEPARATOR.fullmatch(line)), None)
    title = " ".join(title_lines[:separator]).upper()
    text = "\n\n".join([lines[start].upper(), title, *lines[title_end:end]]) + "\n"
    return text, len(list(_ARTICLE_HEADING.finditer(text)))


def extract_legal_text(html: str, law_id: str) -> tuple[str, str, int]:
    """Return the trimmed text, issue date, and number of article headings."""
    lines = _html_lines(html)
    number_matches = [
        index for index, number in _header_numbers(lines)
        if _number_key(number) == _number_key(law_id)
    ]
    if len(number_matches) != 1:
        raise ValueError(f"Expected one visible header with the exact document number {law_id!r}.")
    header_index = number_matches[0]
    start = next((index for index in range(header_index + 1, len(lines)) if _DOCUMENT_TYPE.fullmatch(lines[index])), None)
    if start is None:
        raise ValueError("The document type heading is missing after the document number.")
    date = _ISSUE_DATE.search(" ".join(lines[header_index:start]))
    if date is None:
        raise ValueError("The issue date is missing from the document header.")

    text, headings = _trim_article_body(lines, start)
    return text, f"{int(date[1]):02d}/{int(date[2]):02d}/{date[3]}", headings


def _snapshot_article_lines(lines: list[str], law_id: str) -> tuple[str, int]:
    start = next((index for index, line in enumerate(lines) if _DOCUMENT_TYPE.fullmatch(line)), None)
    if start is None:
        raise ValueError("The document type heading is missing.")
    visible_numbers = {_number_key(number) for _, number in _header_numbers(lines[:start])}
    if visible_numbers and visible_numbers != {_number_key(law_id)}:
        raise ValueError("The visible document number differs from the snapshot metadata.")
    return _trim_article_body(lines, start, allow_eof=True)


def extract_snapshot_text(html: str, law_id: str) -> tuple[str, int]:
    """Read a VBPL snapshot HTML row verified against joined metadata."""
    return _snapshot_article_lines(_html_lines(html), law_id)


def extract_archive_text(text: str, law_id: str) -> tuple[str, int]:
    """Read a VBPL archive plain-text row verified against joined metadata."""
    lines = [line.strip() for line in normalize("NFC", text).splitlines() if line.strip()]
    return _snapshot_article_lines(lines, law_id)


def write_legal_text(output: Path, text: str) -> None:
    """Publish complete text atomically while preserving any existing output."""
    with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            output.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)
