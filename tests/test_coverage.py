"""Provider-independent invariants for the assessment contract."""
import json
import unittest

from passages import resolve


class CoverageTests(unittest.TestCase):
    def verdict(self, coverage, stances, advanced=False):
        lookup = {1: (1, "The event occurred."), 2: (2, "The event was cancelled.")}
        item = dict(coverage=coverage, explanation="Evidence review",
                    citations=[dict(basis="RECORD", origin="archive", passage_id=i, stance=stance)
                               for i, stance in enumerate(stances, 1)])
        raw = dict(covers_original_claim=True, assessments=[item]) if advanced else item
        parsed = json.loads(resolve(json.dumps(raw), advanced, lookup, []))
        return (parsed["assessments"][0] if advanced else parsed)["verdict"]

    def test_verdict_requires_evidence(self):
        for coverage in ["COMPLETE", "UNRESOLVED", "DISTINCT_PARTS"]:
            self.assertEqual(self.verdict(coverage, []), "INSUFFICIENT INFORMATION")
        self.assertEqual(self.verdict("COMPLETE", ["SUPPORTS"]), "TRUE")
        self.assertEqual(self.verdict("COMPLETE", ["CONTRADICTS"]), "FALSE")

    def test_unresolved_is_never_definitive(self):
        for stance in ["SUPPORTS", "CONTRADICTS"]:
            self.assertEqual(self.verdict("UNRESOLVED", [stance]), "INSUFFICIENT INFORMATION")
            self.assertEqual(self.verdict("DISTINCT_PARTS", [stance]), "INSUFFICIENT INFORMATION")

    def test_conflicting_sources_and_mixed_claims(self):
        mixed = ["SUPPORTS", "CONTRADICTS"]
        self.assertEqual(self.verdict("COMPLETE", mixed), "INSUFFICIENT INFORMATION")
        self.assertEqual(self.verdict("DISTINCT_PARTS", mixed), "INSUFFICIENT INFORMATION")
        self.assertEqual(self.verdict("DISTINCT_PARTS", mixed, advanced=True), "INSUFFICIENT INFORMATION")
