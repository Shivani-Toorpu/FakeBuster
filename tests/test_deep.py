import json
import unittest
from unittest.mock import Mock, patch

import deep
from app import VerificationError, verify
from evaluate import summarize
from retrieval import SearchCache, shortlist, terms


def response(data):
    choice = Mock(finish_reason="stop")
    choice.message.content = json.dumps(data)
    return Mock(choices=[choice], usage=Mock(total_tokens=25))


class DeepTests(unittest.TestCase):
    def setUp(self):
        self.search, self.llm = Mock(), Mock()
        self.plan = dict(claims=["A launched", "B launched"], queries=["launch record", "ప్రయోగం"])
        self.passage = "A launched in March. B never launched."
        self.rows = [{"url": "https://agency.example/a", "content": self.passage}]
        self.search.search.return_value = {"results": self.rows}
        self.findings = dict(covers_original_claim=True, assessments=[
            dict(coverage="COMPLETE", explanation="A succeeded.", citations=[
                dict(basis="RECORD", origin="archive", passage_id=1, stance="SUPPORTS")]),
            dict(coverage="COMPLETE", explanation="B failed.", citations=[
                dict(basis="RECORD", origin="archive", passage_id=2, stance="CONTRADICTS")])])

    def run_deep(self):
        self.llm.chat.completions.create.side_effect = [
            response(self.plan), response({"source_ids": [1]}), response(self.findings)]
        return verify("A and B launched", self.search, self.llm, language="en", depth="advanced", time_range="year", semantic=True)

    def test_separate_claims(self):
        result = self.run_deep()
        self.assertEqual(result.assessment.verdict, "PARTIALLY TRUE")
        self.assertEqual(len(result.parts), 2)
        self.assertEqual(result.tokens, 75)
        self.assertIn("corrections", result.queries[1])
        self.assertEqual(result.queries[2], self.plan["queries"][0])
        self.assertEqual(self.search.search.call_count, 3)
        for call in self.search.search.call_args_list:
            self.assertEqual(call.kwargs["time_range"], "year")
            self.assertEqual(call.kwargs["max_results"], 15)

    def test_missing_evidence(self):
        self.findings["assessments"][1].update(coverage="UNRESOLVED", citations=[])
        self.assertEqual(self.run_deep().assessment.verdict, "INSUFFICIENT INFORMATION")

    def test_incomplete_coverage(self):
        self.findings["assessments"].pop()
        with self.assertRaises(VerificationError):
            self.run_deep()

    def test_reject_invented_rank_and_excess_queries(self):
        with self.assertRaises(ValueError):
            deep.rerank('{"source_ids":[99]}', [])
        self.plan["queries"].append("extra")
        with self.assertRaises(VerificationError):
            self.run_deep()
        self.assertEqual(self.search.search.call_count, 2)

    def test_passage_and_duplicates(self):
        content = "general introduction " * 160 + "mission landed in 2023"
        rows = [dict(url="https://example.org/p", content=content),
                dict(url="https://example.org/p?utm_source=x", content=content),
                dict(url="https://copy.example/p", content=content)]
        sources = shortlist(rows, ["mission landed"], 5)
        self.assertIn("mission landed", sources[0].content)
        self.assertEqual(len(sources), 1)
        self.assertEqual(terms("भारत తెలుగు"), ["भारत", "తెలుగు"])

    def test_cache_scope_expiry_and_filters(self):
        cache = SearchCache()
        self.llm.chat.completions.create.return_value = response(self.findings["assessments"][0])
        def check(period):
            return verify("A launched", self.search, self.llm, language="en", time_range=period, cache=cache)
        with patch("retrieval.monotonic", return_value=0):
            self.assertEqual(check("day").cache_hits, 0)
            self.assertEqual(check("day").cache_hits, 2)
            self.assertEqual(check("week").cache_hits, 0)
        with patch("retrieval.monotonic", return_value=301):
            self.assertEqual(check("day").cache_hits, 0)

    def test_reference_metrics(self):
        row = dict(expected="TRUE", predicted="TRUE", seconds=1,
                   reference_urls=["https://web.archive.org/web/20201010/http://example.org/a"],
                   sources={1: "https://www.example.org/a?utm_campaign=x"}, cited={})
        stats = summarize([row])
        self.assertEqual(stats["sources_reference_hit_rate"], 1)
        self.assertEqual(stats["cited_reference_hit_rate"], 0)
