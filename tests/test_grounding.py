import json
import unittest
from unittest.mock import Mock

from app import verify
from evidence import Source
from grounding import balanced, diverse, publisher, proposition
from passages import resolve


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            Source(source_id=1, title="A", url="https://news.one.co.in/a",
                   content="The launch occurred on the first day of March."),
            Source(source_id=2, title="B", url="https://two.in/b",
                   content="An independent observer confirmed a March 1 liftoff."),
        ]

    def decision(self, basis="ANALYSIS", origins=("Study A", "Study B"), stances=None):
        stances = stances or ["SUPPORTS"] * len(origins)
        decision = dict(coverage="COMPLETE", explanation="Evidence review", citations=[
            dict(passage_id=i, origin=origin, basis=basis, stance=stance)
            for i, (origin, stance) in enumerate(zip(origins, stances), 1)])
        lookup = {s.source_id: (s.source_id, s.content) for s in self.sources}
        return json.loads(resolve(json.dumps(decision), False, lookup, self.sources))

    def test_publisher_diversity(self):
        self.assertEqual(publisher("https://m.news.one.co.in/x"), "one.co.in")
        first, second = self.sources
        other = first.model_copy(update={"url": "https://other.one.co.in/b"})
        self.assertEqual(diverse([first, other, second]), [first, second, other])

    def test_two_analyses_require_independent_origins_and_publishers(self):
        self.assertEqual(self.decision()["verdict"], "TRUE")
        for origins in [("Study A",), ("Study A", "study-a"), ("Unknown", "B")]:
            self.assertTrue(self.decision(origins=origins)["evidence_gap"])
        self.sources[1].url = "https://archive.one.co.in/b"
        self.assertTrue(self.decision()["evidence_gap"])

    def test_repetition_and_copied_evidence(self):
        self.assertTrue(self.decision("REPETITION")["evidence_gap"])
        self.sources[1].content = self.sources[0].content
        self.assertTrue(self.decision()["evidence_gap"])

    def test_primary_record_can_resolve_but_not_override_conflict(self):
        self.assertEqual(self.decision("RECORD", ("Survey",))["verdict"], "TRUE")
        self.assertTrue(self.decision("RECORD", stances=["SUPPORTS", "CONTRADICTS"])["evidence_gap"])

    def test_target_changes_search_and_evidence_instructions(self):
        for target, marker in [("content", "corrections"), ("attribution", "misattributed")]:
            search, llm = Mock(), Mock()
            def lookup(**kwargs):
                return {"results": [self.sources[0].model_dump()] if marker in kwargs["query"] else []}
            search.search.side_effect = lookup
            call = llm.chat.completions.create
            choice = Mock(finish_reason="stop")
            choice.message.content = json.dumps(dict(coverage="COMPLETE", explanation="Based on the record",
                citations=[dict(passage_id=1, basis="RECORD", origin="Archive", stance="CONTRADICTS")]))
            call.return_value = Mock(choices=[choice], usage=Mock(total_tokens=15))
            result = verify("The speaker said the launch occurred in May.", search, llm,
                            language="en", target=target, time_range="year")
            self.assertEqual(result.assessment.verdict, "FALSE")
            self.assertIn(marker, result.queries[1])
            self.assertEqual(json.loads(call.call_args.kwargs["messages"][1]["content"])["target"], target)
            self.assertTrue(all(c.kwargs["time_range"] == "year" for c in search.search.call_args_list))

    def test_quoted_claim_isolated_before_search(self):
        text = 'Donald Trump says Biden "is even talking about taking the wall down."'
        claim, speaker = proposition(text, "content")
        self.assertEqual(speaker, "Donald Trump")
        self.assertEqual(claim, "Biden is even talking about taking the wall down.")
        self.assertEqual(proposition(text, "attribution"), (text, ""))
        for original in ["Did someone say the wall fell?", "The agency did not say it was true.",
                         "If Alex said he won the election, the record is wrong."]:
            self.assertEqual(proposition(original, "content"), (original, ""))

    def test_same_study_is_not_independent(self):
        self.assertTrue(self.decision(origins=("Office X", "Office X report"))["evidence_gap"])
        self.assertTrue(self.decision("RECORD", ("UNKNOWN",))["evidence_gap"])

    def test_repeated_quote_does_not_resolve_reported_fact(self):
        text = 'Anita said "The mission failed."'
        search, model = Mock(), Mock()
        search.search.return_value = dict(results=[dict(url="https://example.org", content=text)])
        call = model.chat.completions.create
        for target, basis, expected in [("content", "REPETITION", "INSUFFICIENT INFORMATION"),
                                        ("attribution", "RECORD", "TRUE")]:
            choice = Mock(finish_reason="stop")
            choice.message.content = json.dumps(dict(coverage="COMPLETE", explanation="Transcript",
                citations=[dict(passage_id=1, stance="SUPPORTS", basis=basis, origin="Archive")]))
            call.return_value = Mock(choices=[choice], usage=Mock(total_tokens=10))
            answer = verify(text, search, model, language="en", target=target)
            self.assertEqual(answer.assessment.verdict, expected)
            if target == "content":
                self.assertNotIn("Anita", answer.queries[1])
                self.assertEqual(answer.checked_claim, "The mission failed.")
            else:
                self.assertEqual(answer.checked_claim, text)
    def test_challenge_retained_when_lexical_ranking_would_exclude_it(self):
        first, second = self.sources
        third = Source(source_id=3, title="Correction", url="https://another.org", content="Official correction.")
        result = balanced([first, second, third], [third], 2)
        self.assertEqual([s.url for s in result], [first.url, third.url])
        self.assertEqual([s.source_id for s in result], [1, 2])