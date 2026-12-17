"""Opt-in benchmark. Each example can spend Tavily and Groq credits."""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Literal, get_args

from pydantic import BaseModel, Field

from app import DEFAULT_MODEL, LIMITS, MAX_LENGTH, VerificationError, build_clients, verify
from claim_context import Context, parse_date
from evidence import Verdict
from retrieval import url_key


class Example(BaseModel):
    id: str = Field(min_length=1)
    claim: str = Field(min_length=1, max_length=MAX_LENGTH)
    language: Literal["en", "hi", "te", "ta"]
    expected: Verdict
    reference: str = Field(min_length=1)
    reference_urls: list[str] = Field(default_factory=list)
    claim_date: str | None = None
    speaker: str = ""
    country: str = ""

    def context(self, cutoff=False):
        return Context(parse_date(self.claim_date), self.speaker, self.country, cutoff)


def summarize(rows):
    completed = [r for r in rows if "predicted" in r]
    stats = {"attempted": len(rows), "failed": len(rows) - len(completed)}
    if not completed:
        return stats
    stats["confusion"] = {label: {p: sum(r["expected"] == label and r["predicted"] == p for r in completed)
                                   for p in get_args(Verdict)} for label in get_args(Verdict)}
    stats["abstention_rate"] = sum(r["predicted"] == "INSUFFICIENT INFORMATION" for r in completed) / len(completed)
    stats["correct_per_attempt"] = sum(r["expected"] == r["predicted"] for r in completed) / len(rows)
    matched = [r for r in completed if r.get("reference_urls")]
    if matched:
        stats["reference_cases"] = len(matched)
        for field in ("sources", "cited"):
            hits = sum(bool({url_key(u) for u in r["reference_urls"]} &
                            {url_key(u) for u in r[field].values()}) for r in matched)
            stats[field + "_reference_hit_rate"] = hits / len(matched)
    times = sorted(r["seconds"] for r in completed)
    scores = {}
    for label in get_args(Verdict):
        actual = sum(r["expected"] == label for r in completed)
        predicted = sum(r["predicted"] == label for r in completed)
        correct = sum(r["expected"] == r["predicted"] == label for r in completed)
        if actual + predicted:
            scores[label] = 2 * correct / (actual + predicted)
    stats.update(accuracy=sum(r["predicted"] == r["expected"] for r in completed) / len(completed),
                 macro_f1=sum(scores.values()) / len(scores), f1=scores,
                 median_seconds=median(times), p95_seconds=times[math.ceil(.95 * len(times)) - 1])
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--depth", choices=LIMITS, default="basic")
    parser.add_argument("--live", action="store_true", help="Send claims to external APIs")
    parser.add_argument("--limit", type=int, help="Maximum examples to run")
    parser.add_argument("--as-of", action="store_true", help="Exclude undated and later sources")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive.")
    examples = [Example.model_validate_json(line) for line in args.dataset.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()]
    if not examples or len({e.id for e in examples}) != len(examples) or any(not e.claim.strip() for e in examples):
        parser.error("Provide nonempty claims with unique IDs.")
    examples = examples[:args.limit]
    for example in examples:
        example.context(args.as_of)
    if not args.live:
        print(f"Validated {len(examples)} examples offline. Add --live to run paid API requests.")
        return
    clients = build_clients()
    rows = []
    for example in examples:
        row = example.model_dump()
        try:
            result = verify(example.claim, *clients, depth=args.depth, language=example.language, context=example.context(args.as_of))
            cited = {c.source_id for c in result.assessment.citations}
            row.update(target=result.target, checked_claim=result.checked_claim,
                       queries=result.queries, cited={s.source_id: s.url for s in result.sources if s.source_id in cited},
                       statements=[{"claim": claim, "assessment": part.model_dump()} for claim, part in result.parts],
                       predicted=result.assessment.verdict, assessment=result.assessment.model_dump(),
                       seconds=result.elapsed_seconds, tokens=result.tokens,
                       sources={s.source_id: s.url for s in result.sources})
        except VerificationError as exc:
            row["error"] = str(exc)
        rows.append(row)
    print(json.dumps({"model": os.getenv("GROQ_MODEL") or DEFAULT_MODEL, "depth": args.depth, "as_of": args.as_of,
                      "timestamp": datetime.now(timezone.utc).isoformat(),
                      "summary": summarize(rows),
                      "by_language": {lang: summarize([r for r in rows if r["language"] == lang])
                                      for lang in sorted({r["language"] for r in rows})}, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
