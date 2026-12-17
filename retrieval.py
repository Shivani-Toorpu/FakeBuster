"""Bounded passage retrieval with Unicode-aware lexical ranking."""
import math
import re
import unicodedata
from collections import Counter, OrderedDict
from time import monotonic
from urllib.parse import parse_qsl, urlencode, urlsplit

from evidence import select_sources


def terms(text):
    # Keep combining vowel signs in Indic scripts attached to their word.
    normalized = unicodedata.normalize("NFC", text).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in normalized).split()


class BM25:
    def __init__(self, texts):
        self.docs = [Counter(terms(text)) for text in texts]
        self.mean = sum(doc.total() for doc in self.docs) / max(len(self.docs), 1) or 1
        df = Counter(term for doc in self.docs for term in doc)
        self.idf = {t: math.log((len(self.docs) + 1) / (n + .5)) for t, n in df.items()}

    def rank(self, query):
        words = sorted(set(terms(query)))

        def score(i):
            doc = self.docs[i]
            norm = 1.2 * (.25 + .75 * doc.total() / self.mean)
            return sum(self.idf[t] * doc[t] * 2.2 / (doc[t] + norm) for t in words if t in doc)

        return sorted(range(len(self.docs)), key=score, reverse=True)


def url_key(url):
    parsed = urlsplit(re.sub(r"^https?://web\.archive\.org/web/\d+/", "", url))
    query = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}]
    return (parsed.hostname or "").removeprefix("www."), parsed.path.rstrip("/"), urlencode(sorted(query))


def shortlist(rows, queries, limit):
    # Rank overlapping windows before taking one contiguous quoteable passage per page.
    windows, labels = [], []
    for source in select_sources(rows, len(rows), max_chars=12000):
        for start in range(0, len(source.content), 1800):
            passage = source.content[start:start + 2400]
            windows.append(source.model_copy(update={"content": passage}))
            labels.append(source.title + " " + passage)
            if start + 2400 >= len(source.content):
                break
    index = BM25(labels)
    rankings = [index.rank(q) for q in queries]
    selected, urls, fingerprints = [], set(), []
    for group in zip(*rankings):
        for i in group:
            source = windows[i]
            key = url_key(source.url)
            if key in urls:
                continue
            urls.add(key)
            words = terms(source.content)
            shingles = set(zip(words, words[1:], words[2:])) or {tuple(words)}
            if any(len(shingles & seen) >= .85 * len(shingles | seen) for seen in fingerprints):
                continue
            fingerprints.append(shingles)
            selected.append(source.model_copy(update={"source_id": len(selected) + 1}))
            if len(selected) == limit:
                return selected
    return selected


class SearchCache:
    """Per-session LRU. Only nonempty successful responses are cached."""
    def __init__(self, ttl=300, capacity=24):
        self.ttl, self.capacity = ttl, capacity
        self.entries = OrderedDict()

    def get(self, key):
        entry = self.entries.pop(key, None)
        if entry and entry[0] > monotonic():
            self.entries[key] = entry
            return entry[1]
        return None

    def put(self, key, rows):
        if rows:
            self.entries[key] = (monotonic() + self.ttl, rows)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
