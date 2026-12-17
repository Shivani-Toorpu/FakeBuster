"""Evidence selection and validation shared by the UI and evaluation runner."""
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, HttpUrl, TypeAdapter, ValidationError

Verdict = Literal["TRUE", "FALSE", "PARTIALLY TRUE", "INSUFFICIENT INFORMATION"]
URL = TypeAdapter(HttpUrl)


class InconsistentEvidence(ValueError):
    """The proposed verdict and cited stances disagree."""


class Source(BaseModel):
    source_id: int
    title: str
    url: str
    content: str


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    source_id: int
    quote: str
    basis: Literal["RECORD", "ANALYSIS", "REPETITION"]
    origin: str
    stance: Literal["SUPPORTS", "CONTRADICTS"]


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    evidence_gap: bool = False
    verdict: Verdict
    explanation: str
    citations: list[Citation]


def select_sources(rows: list, limit: int, max_chars: int = 2400) -> list[Source]:
    sources, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("content"), str):
            continue
        content = " ".join(row["content"].split())[:max_chars]
        try:
            url = URL.validate_python(row.get("url"))
        except ValidationError:
            continue
        if not content or url.username or url.password:
            continue
        link = urlsplit(str(url))._replace(fragment="").geturl()
        if link in seen:
            continue
        seen.add(link)
        sources.append(Source(source_id=len(sources) + 1, url=link, content=content,
                              title=str(row.get("title") or url.host)[:200]))
        if len(sources) == limit:
            break
    return sources


def validate_assessment(raw: str, sources: list[Source]) -> Assessment:
    result = Assessment.model_validate_json(raw)
    if not result.explanation:
        raise ValueError("Missing explanation")
    passages = {s.source_id: s.content for s in sources}
    stances = set()
    quotes = {}
    for citation in result.citations:
        if len(citation.quote) < 12 or citation.quote not in passages.get(citation.source_id, ""):
            raise ValueError("Unverified quotation")
        if quotes.setdefault(citation.quote, citation.stance) != citation.stance:
            raise ValueError("Conflicting uses of one quote")
        stances.add(citation.stance)
    required = {
        "TRUE": {"SUPPORTS"},
        "FALSE": {"CONTRADICTS"},
        "PARTIALLY TRUE": {"SUPPORTS", "CONTRADICTS"},
    }
    if result.verdict in required and stances != required[result.verdict]:
        raise InconsistentEvidence("Evidence inconsistent with verdict")
    return result
