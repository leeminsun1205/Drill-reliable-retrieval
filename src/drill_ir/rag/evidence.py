"""Ranked source text and the exact span presented to the generator."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Evidence:
    aid: str
    text: str
    law_id: str = ""
    title: str = ""
    score: float | None = None
    law_name: str = ""
    article_number: str = ""
    article_title: str = ""
    is_draft: bool = False
    chunk_id: str | None = None
    chunk_start: int | None = None
    chunk_end: int | None = None


@dataclass(frozen=True, slots=True)
class PackedEvidence:
    source: Evidence
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.source.text[self.start:self.end]

    def to_dict(self) -> dict:
        return {**asdict(self.source), "text": self.text, "char_start": self.start, "char_end": self.end}
