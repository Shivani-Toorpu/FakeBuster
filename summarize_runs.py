"""Summarize compatible paired runs without publishing the underlying claims."""
import argparse
import json
from pathlib import Path

from compare import report


def merge(runs):
    models = {run["model"] for run in runs}
    if len(models) != 1:
        raise ValueError("Compare runs with the same model")
    rows = [row for run in runs for row in run["rows"]]
    cases, latest = {}, {}
    for row in rows:
        case = (row["claim"], row["expected"], row["language"])
        if cases.setdefault(row["id"], case) != case:
            raise ValueError("Same ID has different ground truth or input")
        latest[row["id"], row["mode"]] = row
    summary = report(list(latest.values()))
    summary.update(model=models.pop(), cases=len(cases), attempts=len(rows),
                   failures=sum("error" in r for r in rows),
                   tavily_credits=sum(r["credits"] for r in rows))
    if all("estimated_usd" in r for r in rows):
        summary["all_attempts_estimated_usd"] = sum(r["estimated_usd"] for r in rows)
    fields = ("id", "mode", "expected", "predicted", "seconds", "quota_wait", "status", "validation", "reason",
              "prompt_tokens", "completion_tokens", "credits", "estimated_usd")
    summary["attempts_by_case"] = [{k: r[k] for k in fields if k in r} for r in rows]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Compatible reports, oldest first")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = merge([json.loads(path.read_text(encoding="utf-8")) for path in args.reports])
    payload = json.dumps(result, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    else:
        print(payload)
