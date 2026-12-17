import json
import unittest
from datetime import date
from threading import Barrier
from unittest.mock import Mock

from app import verify
from claim_context import Context, parse_date
from evidence import Source
from passages import numbered
from retrieval import SearchCache


def response(value):
    choice = Mock(finish_reason="stop")
    choice.message.content = json.dumps(value)
    return Mock(choices=[choice], usage=Mock(total_tokens=12))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.search, self.llm = Mock(), Mock()
        self.context = Context(parse_date("5-4-2020"), "Example speaker", "IN", True)
        self.row = dict(url="https://example.org/1", content="This is the relevant evidence.")
        self.answer = dict(coverage="COMPLETE", explanation="Matches.",
                           citations=[dict(basis="RECORD", origin="archive", passage_id=1, stance="SUPPORTS")])
        self.create = self.llm.chat.completions.create
        self.create.return_value = response(self.answer)

    def test_historical_scope(self):
        self.search.search.return_value = {"results": [
            dict(self.row, published_date="2020-04-05"),
            dict(self.row, url="https://example.org/new", published_date="2020-04-06"),
            dict(self.row, url="https://example.org/unknown")]}
        result = verify("Claim", self.search, self.llm, context=self.context, language="en")
        self.assertEqual(len(result.sources), 1)
        kwargs = self.search.search.call_args.kwargs
        self.assertEqual(kwargs["end_date"], "2020-04-05")
        self.assertTrue(kwargs["filter_by_published_date"])
        request = self.create.call_args.kwargs
        data = json.loads(request["messages"][1]["content"])
        self.assertEqual(data["claim_date"], "2020-04-05")
        self.assertEqual(data["speaker"], "Example speaker")
        schema = request["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["$defs"]["Selection"]["properties"]["passage_id"]["enum"], [1])

    def test_cutoff_isolates_cache(self):
        self.search.search.return_value = {"results": [self.row]}
        cache = SearchCache()
        for cutoff in (False, True):
            context = Context(date(2020, 4, 5), cutoff=cutoff)
            result = verify("Claim", self.search, self.llm, context=context, language="en", cache=cache)
        self.assertEqual(result.assessment.verdict, "INSUFFICIENT INFORMATION")
        self.assertEqual(self.search.search.call_count, 4)
        self.create.assert_called_once()

    def test_late_correction(self):
        correction = "The launch date was corrected to March 2021."
        source = Source(source_id=1, title="Record", url=self.row["url"],
                        content="Administrative boilerplate. " * 50 + correction)
        _, lookup = numbered([source], ["launch date March"], budget=500)
        self.assertIn((1, correction), lookup.values())

    def test_parallel_queries_and_two_model_calls(self):
        both = Barrier(2, timeout=3)
        def search(**kwargs):
            if kwargs["query"] != "first":
                both.wait()
            return {"results": [self.row]}
        self.search.search.side_effect = search
        self.create.side_effect = [response(dict(claims=["Claim"], queries=["first", "second"])),
                                   response(dict(covers_original_claim=True, assessments=[self.answer]))]
        result = verify("Claim", self.search, self.llm, depth="advanced", language="en")
        planning = json.loads(self.create.call_args_list[0].kwargs["messages"][1]["content"])
        self.assertEqual(set(planning), {"claim", "language"})
        self.assertEqual(result.tokens, 24)
        self.assertEqual(self.create.call_count, 2)

    def test_conflicting_evidence_abstains_without_retry(self):
        self.search.search.return_value = {"results": [dict(self.row, content="The agency confirmed it. A second report denied it.")]}
        self.answer["citations"].append(dict(basis="RECORD", origin="archive", passage_id=2, stance="CONTRADICTS"))
        self.create.return_value = response(self.answer)
        result = verify("Claim", self.search, self.llm, language="en")
        self.assertEqual(result.assessment.verdict, "INSUFFICIENT INFORMATION")
        self.create.assert_called_once()
