"""Small, paired live experiments. Store aggregate results separately from claims."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, sleep

from groq import RateLimitError

from app import DEFAULT_MODEL, VerificationError, build_clients, verify
from evaluate import Example, summarize
from evidence import InconsistentEvidence


class Experiment:
    """Record successful usage and replay a fixed plan and search snapshot per claim."""
    def __init__(self, search, llm, max_wait=0):
        self.max_wait = max_wait
        self.provider = search
        self.model = llm
        self.chat = SimpleNamespace(completions=self)
        self.results = {}
        self.plan = None
        self.mode = None

    def search(self, **kwargs):
        key = (kwargs["query"], kwargs["search_depth"])
        if self.mode == "semantic":
            return self.results[key]
        results = self.provider.search(**kwargs)
        self.credits += 1 if key[1] == "basic" else 2
        self.results[key] = results
        return results

    def create(self, **kwargs):
        planning = kwargs["response_format"]["json_schema"]["name"] == "plan"
        if planning and self.mode == "semantic":
            return self.plan
        try:
            response = self.model.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            delay = exc.response.headers.get("retry-after", "")
            if not delay.isdigit() or not 60 < int(delay) <= self.max_wait:
                raise
            wait = int(delay) + 10
            print("Waiting for provider quota", wait, "seconds", flush=True)
            sleep(wait)
            self.quota_wait += wait
            response = self.model.chat.completions.create(**kwargs)
        if planning:
            self.plan = response
        usage = response.usage
        self.inputs += usage.prompt_tokens
        self.outputs += usage.completion_tokens
        return response

    def run(self, example, mode):
        self.mode = mode
        self.inputs = self.outputs = self.credits = self.quota_wait = 0
        row = example.model_dump()
        start = perf_counter()
        try:
            result = verify(example.claim, self, self, language=example.language, context=example.context(),
                            depth="basic" if mode == "basic" else "advanced", semantic=mode == "semantic")
            sources = {s.source_id: s.url for s in result.sources}
            row.update(predicted=result.assessment.verdict, sources=sources,
                       target=result.target, checked_claim=result.checked_claim,
                       cited={c.source_id: sources[c.source_id] for c in result.assessment.citations},
                       assessment=result.assessment.model_dump(), queries=result.queries,
                       parts=[(c, a.model_dump()) for c, a in result.parts])
        except VerificationError as exc:
            cause = exc.__cause__
            if type(cause) in (ValueError, InconsistentEvidence):
                row["validation"] = str(cause)
            if getattr(cause, "status_code", None) == 429:
                row["retry_after"] = cause.response.headers.get("retry-after")
                print("Retry after (seconds)", row["retry_after"], flush=True)
            row.update(error=str(exc), reason=type(cause).__name__, status=getattr(cause, "status_code", None))
        row.update(mode=mode, quota_wait=self.quota_wait, seconds=perf_counter()-start, credits=self.credits,
                   prompt_tokens=self.inputs, completion_tokens=self.outputs)
        if (os.getenv("GROQ_MODEL") or DEFAULT_MODEL) == DEFAULT_MODEL:
            row["estimated_usd"] = self.credits * .008 + (.33*self.inputs + .71*self.outputs)/1e6
        return row


def report(rows):
    modes = {}
    for mode in ("basic", "advanced", "semantic"):
        group = [r for r in rows if r["mode"] == mode]
        modes[mode] = summarize(group)
        if group and all("estimated_usd" in r for r in group):
            modes[mode]["estimated_usd"] = sum(r["estimated_usd"] for r in group)
    pairs = {}
    for other in ("basic", "semantic"):
        outcomes = {}
        for r in rows:
            if "predicted" in r:
                outcomes.setdefault(r["id"], {})[r["mode"]] = r["predicted"] == r["expected"]
        complete = [o for o in outcomes.values() if other in o and "advanced" in o]
        pairs[other] = dict(paired=len(complete),
                            deep_wins=sum(o["advanced"] and not o[other] for o in complete),
                            deep_losses=sum(o[other] and not o["advanced"] for o in complete))
    return {"modes": modes, "deep_vs": pairs}


def sample(examples, limit):
    groups = {}
    for example in examples:
        groups.setdefault((example.language, example.expected), []).append(example)
    return [group[i] for i in range(max(map(len, groups.values())))
            for group in groups.values() if i < len(group)][:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--cooldown", type=int, default=0, help="Seconds between modes, excluded from latency")
    parser.add_argument("--live", type=Path, help="New JSON report path. Uses provider credits.")
    parser.add_argument("--with-reranker", action="store_true", help="Replay Deep Dive with model reranking")
    parser.add_argument("--resume", action="store_true", help="Skip recorded attempts for this dataset")
    parser.add_argument("--max-wait", type=int, default=0, help="Allow one extended quota wait per model request up to this many seconds")
    parser.add_argument("--retry-transient", type=Path, help="Read prior report and retry only timeout, connection or throttle failures")
    args = parser.parse_args()
    if args.retry_transient and (args.resume or args.with_reranker):
        parser.error("Use a new paired report for transient retries")
    if args.resume and args.with_reranker:
        parser.error("Reranker replay requires an uninterrupted run with its search and plan cache.")
    examples = [Example.model_validate_json(s) for s in args.dataset.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not examples or args.limit < 1 or len({e.id for e in examples}) != len(examples):
        parser.error("Use unique examples and a positive limit")
    if not 0 <= args.offset < len(examples) or args.cooldown < 0:
        parser.error("Choose a valid offset and nonnegative cooldown")
    examples = sample(examples, args.limit + args.offset)[args.offset:]
    if not args.live:
        print([e.id for e in examples])
        return
    retry = None
    if args.retry_transient:
        prior = json.loads(args.retry_transient.read_text(encoding="utf-8"))
        retry = {(r["id"], r["mode"]) for r in prior["rows"] if r.get("reason") in
                 ("RateLimitError", "ReadTimeout", "APIConnectionError", "ConnectionError", "APITimeoutError")}
        if not retry:
            parser.error("No transient failures")
    clients = build_clients()
    rows = []
    if args.resume:
        previous = json.loads(args.live.read_text(encoding="utf-8"))
        rows = previous["rows"]
        inputs = {e.id: e for e in examples}
        if previous["model"] != (os.getenv("GROQ_MODEL") or DEFAULT_MODEL) or any(
                r["id"] not in inputs or Example.model_validate(r) != inputs[r["id"]] for r in rows):
            parser.error("Report does not match the selected examples or model")
    done = {(r["id"], r["mode"]) for r in rows}
    with args.live.open("r+" if args.resume else "x", encoding="utf-8") as out:
        for example in examples:
            experiment = Experiment(*clients, max_wait=args.max_wait)
            for mode in (("basic", "advanced", "semantic") if args.with_reranker else ("basic", "advanced")):
                if retry is not None and (example.id, mode) not in retry:
                    continue
                if (example.id, mode) in done:
                    continue
                if rows:
                    sleep(args.cooldown)
                row = experiment.run(example, mode)
                rows.append(row)
                print(example.id, mode, row.get("predicted", row.get("reason")), row.get("status"), flush=True)
                out.seek(0)
                json.dump({"model": os.getenv("GROQ_MODEL") or DEFAULT_MODEL, "rows": rows,
                           "timestamp": datetime.now(timezone.utc).isoformat(), **report(rows)}, out, indent=2)
                out.truncate()
                out.flush()
                if row.get("reason") in ("ConnectionError", "APIConnectionError") or row.get("status") in (400, 401, 403, 429) or row.get("reason") in ("InvalidAPIKeyError", "UsageLimitExceededError"):
                    return
                if mode == "advanced" and "error" in row:
                    break


if __name__ == "__main__":
    main()
