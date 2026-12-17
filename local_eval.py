"""Offline English NLI baseline over the frozen Quick Search evidence.
Does not use Groq or simulate the production LLM's evidence-origin judgment.
"""
import json
import sys
from time import perf_counter

from frozen import ROOT, FrozenSearch, examples, search_plan
from evaluate import summarize
from evidence import select_sources
from grounding import balanced, publisher
from passages import numbered
from retrieval import shortlist, url_key

sys.path.insert(0, str(ROOT.parent / ".bench-libs"))
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer, Padding, Truncation

MODEL = ROOT / "local-model"


def predict(scores):
    # Require corroboration across publishers and abstain on conflicting evidence.
    support = {host for host, p in scores if p[1] >= .75}
    oppose = {host for host, p in scores if p[0] >= .75}
    if len(support) >= 2 and not oppose:
        return "TRUE"
    if len(oppose) >= 2 and not support:
        return "FALSE"
    return "INSUFFICIENT INFORMATION"


def run():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(MODEL / "model_quantized.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.truncation = Truncation(max_length=256)
    tokenizer.padding = Padding()
    tokenizer = tokenizer.compile()
    labels = json.loads((MODEL / "config.json").read_text())["id2label"]
    assert labels == {"0": "contradiction", "1": "entailment", "2": "neutral"}
    rows = []
    search = FrozenSearch()
    for example in examples():
        started = perf_counter()
        claim, _, _, _, queries = search_plan(example.claim, "content", example.context())
        try:
            responses = [search.search(q, "basic") for q in queries]
        except FileNotFoundError:
            continue
        a, b = [r["results"] for r in responses]
        combined = [group[i] for i in range(max(len(a), len(b))) for group in (a,b) if i < len(group)]
        focus = list(dict.fromkeys([claim, *queries]))
        candidates = shortlist(combined, focus, len(combined))
        sources = balanced([s for s in candidates if len(s.content) >= 12], select_sources(b, len(b)), 5)
        docs, _ = numbered(sources, focus)
        passages = [(publisher(s.url), " ".join(d["passages"].values()))
                    for s, d in zip(sources, docs) if d["passages"]]
        scores = []
        if passages:
            encoded = tokenizer.encode_batch([(p, claim) for _, p in passages])
            features = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            batch = {x.name: np.asarray([getattr(e, features[x.name]) for e in encoded], dtype=np.int64)
                     for x in session.get_inputs()}
            logits = session.run(None, batch)[0]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            scores = [(host, p) for (host,_), p in zip(passages, probs.tolist())]
        refs = {url_key(url) for url in example.reference_urls}
        row = dict(id=example.id, expected=example.expected, predicted=predict(scores),
                   seconds=perf_counter()-started, publishers=len({h for h,_ in scores}),
                   reference=bool(refs), hit=any(url_key(s.url) in refs for s in sources),
                   search_seconds=max(r["seconds"] for r in responses))
        rows.append(row)
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
    result = dict(model="onnx-community/nli-deberta-v3-xsmall-ONNX",
                  revision="e8b96a58cbfed9e8d43932208db32a2a74a98e51",
                  summary=summarize(rows), reference_cases=sum(r["reference"] for r in rows),
                  reference_hits=sum(r["hit"] for r in rows), rows=rows)
    print(result["summary"], flush=True)
    (ROOT / "local-baseline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
