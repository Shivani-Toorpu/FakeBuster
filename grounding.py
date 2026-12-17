"""Evidence rules shared by Quick Search and Deep Dive."""
import re
from itertools import combinations
from urllib.parse import urlsplit

from retrieval import terms, url_key

CONTENT = """Verify the factual substance of reported speech, including statements
introduced by says, said, claimed, or quotation marks. Do not treat the existence
of the quote as the proposition. If the only question is whether someone said it,
or meaning is ambiguous, leave coverage UNRESOLVED and suggest attribution mode."""
ATTRIBUTION = """Verify only whether the specified person made the statement.
Preserve speaker, wording and context. A genuine original transcript or recording
can establish attribution. Evidence that the substance is false cannot refute
attribution. Absence of a transcript does not establish fabrication."""
RULES = """Check for counterevidence before concluding. Search terms are not evidence.
Label each cited passage with its basis:
RECORD = original record, dataset or other primary source directly resolving the target.
ANALYSIS = independent verification with relevant evidence.
REPETITION = bare assertion, hearsay or repetition without independent verification.
For factual substance, a transcript quoting the claimant is REPETITION, never RECORD.
Identify the original reporting outlet, study or record as origin. Cite RECORD only
for the directly responsible primary source. News coverage of a record is ANALYSIS.
Use identical origin names for syndicated stories and reports based on the same evidence.
Use UNKNOWN if not identifiable. Cite up to three passages. Seek either direct primary
evidence or two independent analyses. Explain uncertainty when this standard is unmet."""


def counter_query(claim, target):
    prefix = ("original transcript misattributed fabricated quote" if target == "attribution"
              else "fact check corrections contrary evidence")
    return f"{prefix} {claim}"


def publisher(url):
    # Conservative heuristic for common multi-label public suffixes.
    host = url_key(url)[0] or urlsplit(url).hostname or ""
    labels = host.rstrip(".").lower().split(".")
    size = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in {
        "co", "com", "gov", "org", "ac", "edu", "net", "nic"} else 2
    return ".".join(labels[-size:])


def diverse(sources):
    first, rest, seen = [], [], set()
    for source in sources:
        key = publisher(source.url)
        (rest if key in seen else first).append(source)
        seen.add(key)
    return first + rest


def balanced(sources, challenges, limit):
    """Keep the best available challenge result even when its wording differs."""
    ordered = diverse(sources)
    selected = ordered[:limit]
    links = {url_key(s.url) for s in challenges}
    if selected and not any(url_key(s.url) in links for s in selected):
        alternative = next((s for s in ordered[limit:] if url_key(s.url) in links), None)
        if alternative:
            selected[-1] = alternative
    return [s.model_copy(update={"source_id": i}) for i, s in enumerate(selected, 1)]


def sufficient(citations, sources):
    hosts = {s.source_id: publisher(s.url) for s in sources}
    analyses = []
    for citation in citations:
        origin = " ".join(terms(citation["origin"]))
        if origin in {"", "unknown", "none", "n a", "unidentified"}:
            continue
        if citation["basis"] == "RECORD":
            return True
        if citation["basis"] != "ANALYSIS":
            continue
        analyses.append((hosts[citation["source_id"]], origin, set(terms(citation["quote"]))))
    for (a, x, left), (b, y, right) in combinations(analyses, 2):
        same_origin = set(x.split()) <= set(y.split()) or set(y.split()) <= set(x.split())
        if a != b and not same_origin and len(left & right) < .8 * min(len(left), len(right)):
            return True
    return False


# Only detach simple affirmative introductions. Questions, negation, conditional
# speech and complicated reporting stay intact for the model to interpret.
INTRO = re.compile(
    r"^(?P<speaker>[A-Z][\w.-]*(?:\s+(?:[A-Z][\w.-]*|of|the|de|van)){0,6})"
    r"\s+(?:says|said|claims|claimed|stated|states|asserts|asserted)\b"
    r"\s*[:,]?\s*(?:that\s+)?(?P<body>.+)$"
)


def proposition(text, target):
    if target != "content" or text.endswith("?"):
        return text, ""
    match = INTRO.match(text)
    if not match or match["speaker"].split()[0] in {"If", "Did", "Has", "When", "Whether"}:
        return text, ""
    body = match["body"].strip()
    if body.lower().startswith(("of ", "about ", "on ", "to ", "in ")):
        return text, ""
    if len(body.split()) < 3 or re.search(r"\b(?:but|while)\b.+\b(?:said|says|claimed)\b", body):
        return text, ""
    # Remove quotation delimiters, preserving the text outside a partial quote.
    if body.count(chr(34)) == 2:
        body = body.replace(chr(34), "")
    if body.count("“") == body.count("”") == 1:
        body = body.replace("“", "").replace("”", "")
    return body.strip(), match["speaker"]