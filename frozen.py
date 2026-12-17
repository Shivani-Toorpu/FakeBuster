"""Snapshot paired Quick Search queries and resume scoring against the same evidence."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app import DEFAULT_MODEL, build_clients, search_plan
from compare import Experiment, sample
from evaluate import Example, summarize

ROOT = Path(__file__).parent / "evaluation"
CACHE = ROOT / "snapshots"


def examples():
    rows = [Example.model_validate_json(line) for line in
            (ROOT / "averitec-200.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 200 or len({x.id for x in rows}) != 200:
        raise ValueError("Regenerate the dataset with benchmark.py")
    return sample(rows, 200)


def path_for(query):
    return CACHE / (hashlib.sha256(query.encode()).hexdigest() + ".json")


def collect(rows, search):
    CACHE.mkdir(exist_ok=True)
    queries = list(dict.fromkeys(q for row in rows for q in
                                 search_plan(row.claim, "content", row.context())[-1]))

    def fetch(query):
        path = path_for(query)
        if path.exists():
            return "cached"
        start = perf_counter()
        try:
            data = search.search(query=query, topic="general", search_depth="basic", max_results=5,
                                 time_range=None, include_answer=False, timeout=20)
        except Exception as exc:
            if type(exc).__name__ in {"ReadTimeout", "ConnectionError"}:
                return type(exc).__name__
            raise RuntimeError(type(exc).__name__) from None
        if data.get("error") or not isinstance(data.get("results"), list):
            raise ValueError("Invalid search response")
        snapshot = dict(query=query, seconds=perf_counter()-start,
                        retrieved=datetime.now(timezone.utc).isoformat(), results=data["results"][:5])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot), encoding="utf-8")
        tmp.replace(path)
        return "saved"

    from collections import Counter
    counts = Counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, status in enumerate(pool.map(fetch, queries), 1):
            counts[status] += 1
            if i % 25 == 0 or i == len(queries):
                print(i, counts, flush=True)


class FrozenSearch:
    def search(self, query, search_depth, **kwargs):
        if search_depth != "basic":
            raise ValueError("Only Quick Search has frozen results")
        data = json.loads(path_for(query).read_text(encoding="utf-8"))
        if data["query"] != query:
            raise ValueError("Snapshot mismatch")
        return data


def score(rows, model, limit):
    name = os.getenv("GROQ_MODEL") or DEFAULT_MODEL
    dest = ROOT / "quick.private.jsonl"
    results = [json.loads(s) for s in dest.read_text(encoding="utf-8").splitlines()] if dest.exists() else []
    if any(r["model"] != name for r in results):
        raise ValueError("Cannot mix results across models")
    done = {r["id"] for r in results}
    pending = [r for r in rows if r.id not in done]
    with dest.open("a", encoding="utf-8") as f:
        for example in pending[:limit]:
            row = Experiment(FrozenSearch(), model).run(example, "basic")
            if "error" in row and row.get("reason") not in ("ValueError", "ValidationError", "InconsistentEvidence"):
                print("Paused", row.get("reason"), row.get("status"), row.get("retry_after"))
                break
            row.update(model=name, credits=0)
            row.pop("estimated_usd", None)
            print(example.id, row.get("predicted", "invalid"), flush=True)
            results.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
    summary = dict(model=name, stage="Quick Search with frozen Tavily results",
                   remaining=len(rows)-len(results), **summarize(results))
    (ROOT / "quick-progress.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "score"])
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Choose a positive limit")
    dataset = examples()
    client, llm = build_clients()
    if args.action == "collect":
        collect(dataset, client)
    else:
        score(dataset, llm, args.limit)
