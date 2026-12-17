"""The model selects source-local passage numbers. Only Python supplies quote text."""
import json
import re

from typing import Literal

from deep import Findings, StrictModel
from grounding import sufficient



class Selection(StrictModel):
    passage_id: int
    basis: Literal["RECORD", "ANALYSIS", "REPETITION"]
    origin: str
    stance: Literal["SUPPORTS", "CONTRADICTS"]


class Decision(StrictModel):
    citations: list[Selection]
    coverage: Literal["COMPLETE", "DISTINCT_PARTS", "UNRESOLVED"]
    explanation: str


class Decisions(Findings):
    assessments: list[Decision]


def numbered(sources, queries=(), budget=5200):
    from retrieval import BM25
    from urllib.parse import urlsplit
    documents, lookup = [], {}
    for source in sources:
        chunks = []
        for sentence in re.split(r"(?<=[.!?।])\s+", source.content):
            while len(sentence) > 500:
                end = sentence.rfind(" ", 250, 500)
                end = end if end > 0 else 480
                chunks.append(sentence[:end])
                sentence = sentence[end:].lstrip()
            if len(sentence) < 12 and chunks:
                chunks[-1] += " " + sentence
            elif sentence:
                chunks.append(sentence)
        chunks = [chunk for chunk in chunks if len(chunk) >= 12 and chunk in source.content]
        if not chunks:
            continue
        # Score within the window before clipping, so late corrections can survive.
        index = BM25(chunks)
        order = list(dict.fromkeys(i for group in zip(*(index.rank(q) for q in queries)) for i in group))
        chosen = set()
        remaining = max(500, budget // len(sources))
        for i in order or range(len(chunks)):
            if len(chunks[i]) <= remaining:
                chosen.add(i)
                remaining -= len(chunks[i])
            if len(chosen) == 5:
                break
        excerpts = {}
        for i in sorted(chosen):
            pid = len(lookup) + 1
            excerpts[pid] = chunks[i]
            lookup[pid] = (source.source_id, chunks[i])
        documents.append({"host": urlsplit(source.url).hostname, "title": source.title[:110],
                          "passages": excerpts})
    return documents, lookup


def schema_for(schema, lookup):
    definition = schema.model_json_schema()
    if lookup:
        definition["$defs"]["Selection"]["properties"]["passage_id"]["enum"] = list(lookup)
    return definition


def resolve(raw, advanced, lookup, sources):
    schema = Decisions if advanced else Decision
    data = schema.model_validate_json(raw).model_dump()
    for assessment in data["assessments"] if advanced else [data]:
        coverage = assessment.pop("coverage")
        for cite in assessment["citations"]:
            key = cite.pop("passage_id")
            if key not in lookup:
                raise ValueError("Unknown passage")
            cite["source_id"], cite["quote"] = lookup[key]
        useful = [c for c in assessment["citations"] if c["basis"] != "REPETITION"]
        stances = {c["stance"] for c in useful}
        verdict = "INSUFFICIENT INFORMATION"
        if coverage == "COMPLETE" and sufficient(useful, sources):
            if stances == {"SUPPORTS"}:
                verdict = "TRUE"
            elif stances == {"CONTRADICTS"}:
                verdict = "FALSE"
        # Only deep.aggregate can establish distinct, individually checked parts.
        assessment["verdict"] = verdict
        if verdict != "INSUFFICIENT INFORMATION":
            assessment["citations"] = useful
        elif coverage == "COMPLETE":
            assessment["evidence_gap"] = True
    return json.dumps(data)
