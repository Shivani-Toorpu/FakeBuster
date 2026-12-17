"""Prepare a fixed AVeriTeC subset and score claim-to-question retrieval offline."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from retrieval import BM25

ROOT = Path(__file__).parent / "evaluation"
URL = "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data/dev.json"
DIGEST = "499793726b4a5406780928a3d9dedc48d6dd53de778f22437d129cacdb08e300"
LABELS = {"Supported": "TRUE", "Refuted": "FALSE", "Not Enough Evidence": "INSUFFICIENT INFORMATION"}


def prepare(data, excluded=()):
    remaining = Counter({"Supported": 85, "Refuted": 85, "Not Enough Evidence": 30})
    seen, examples, questions = set(), [], []
    entries = list(enumerate(data))
    if excluded:
        remaining = Counter({"Supported": 8, "Refuted": 8, "Not Enough Evidence": 4})
        seen.update(e["claim"].casefold() for e in excluded)
        entries.sort(key=lambda pair: hashlib.sha256(f"holdout-v1-{pair[0]}".encode()).digest())
    for i, entry in entries:
        label, claim = entry["label"], entry["claim"].strip()
        if not remaining[label] or not 1 <= len(claim) <= 400 or claim.casefold() in seen:
            continue
        items = [q for q in entry["questions"] if q.get("question")]
        if not items or not entry.get("fact_checking_article"):
            continue
        seen.add(claim.casefold())
        remaining[label] -= 1
        urls = sorted({a["source_url"] for q in items for a in q["answers"]
                       if str(a.get("source_url")).startswith(("http://", "https://"))})
        uid = f"averitec-dev-{i}"
        examples.append(dict(id=uid, language="en", claim=claim, expected=LABELS[label],
                             reference=entry["fact_checking_article"], reference_urls=urls,
                             claim_date=entry.get("claim_date"), speaker=entry.get("speaker") or "",
                             country=entry.get("location_ISO_code") or ""))
        questions.extend((uid, q["question"]) for q in items)
    if remaining.total():
        raise ValueError(f"Insufficient eligible examples: {remaining}")
    return examples, questions


def main():
    path = ROOT / "averitec-dev.json"
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Source file differs from the reviewed AVeriTeC dev split.")
    if not path.exists():
        path.write_bytes(raw)
    examples, questions = prepare(json.loads(raw))
    output = ROOT / "averitec-200.jsonl"
    output.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")
    holdout, _ = prepare(json.loads(raw), examples)
    (ROOT / "averitec-20.jsonl").write_text("".join(json.dumps(e) + "\n" for e in holdout), encoding="utf-8")
    index = BM25([q for _, q in questions])
    ranks = []
    for e in examples:
        ranked = index.rank(e["claim"])
        ranks.append(next(j for j, i in enumerate(ranked, 1) if questions[i][0] == e["id"]))
    print(json.dumps({"claims": len(examples), "questions": len(questions),
                      "question_hit_at_1": ranks.count(1) / len(ranks),
                      "question_hit_at_5": sum(r <= 5 for r in ranks) / len(ranks),
                      "question_mrr": sum(1 / r for r in ranks) / len(ranks)}, indent=2))


if __name__ == "__main__":
    main()
