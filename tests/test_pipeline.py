import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from app import VerificationError, verify


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.search, self.llm = Mock(), Mock()
        self.create = self.llm.chat.completions.create
        self.row = {"url": "https://example.org/report", "content": "A" * 220 + ". The mission launched."}
        self.search.search.return_value = {"results": [self.row]}
        self.citation = {"basis": "RECORD", "origin": "archive", "stance": "SUPPORTS", "passage_id": 2}
        self.answer = {"coverage": "COMPLETE", "explanation": "Confirmed.", "citations": [self.citation]}
        self.choice = Mock(finish_reason="stop")
        self.create.return_value = Mock(choices=[self.choice], usage=Mock(total_tokens=120))
        self.reply()

    def reply(self):
        self.choice.message.content = json.dumps(self.answer)

    def check_claim(self):
        return verify("Mission launched", self.search, self.llm, language="te", depth="basic", time_range="week")

    def test_options_and_longer_passage(self):
        result = self.check_claim()
        self.assertEqual(result.tokens, 120)
        self.assertEqual(result.assessment.verdict, "TRUE")
        args = self.search.search.call_args.kwargs
        self.assertEqual((args["time_range"], args["max_results"]), ("week", 5))
        self.create.assert_called_once()
        self.assertIn("Telugu", self.create.call_args.kwargs["messages"][1]["content"])

    def test_failure_never_calls_llm(self):
        for response in [TimeoutError(), {}, {"error": "provider error", "results": []}]:
            self.search.search.side_effect = [response, response]
            with self.assertRaises(VerificationError):
                self.check_claim()
        self.create.assert_not_called()

    def test_no_usable_sources(self):
        for rows in [[], [{"url": "javascript:void(0)", "content": "text"}], [{}]]:
            self.search.search.return_value = {"results": rows}
            self.assertEqual(self.check_claim().assessment.verdict, "INSUFFICIENT INFORMATION")
        self.create.assert_not_called()

    def test_duplicates(self):
        self.search.search.return_value = {"results": [self.row, dict(self.row, url=self.row["url"] + "#same")]}
        self.assertEqual(len(self.check_claim().sources), 1)

    def test_invalid_analysis(self):
        for change in [{"coverage": "UNKNOWN"}, {"verdict": "FALSE"}, {"verdict": "PARTIALLY TRUE"},
                       {"verdict": "Probably"}, {"explanation": " "},
                       {"citations": [dict(self.citation, source_id=2)]},
                       {"citations": [dict(self.citation, passage_id=99)]}]:
            self.choice.message.content = json.dumps({**self.answer, **change})
            with self.assertRaises(VerificationError):
                self.check_claim()

    def test_incomplete_response(self):
        self.choice.finish_reason = "length"
        with self.assertRaises(VerificationError):
            self.check_claim()

    def test_invalid_claim(self):
        for claim in [" ", "x" * 401]:
            with self.assertRaises(ValueError):
                verify(claim, self.search, self.llm)
        self.search.search.assert_not_called()

    def test_ui(self):
        with patch("app.build_clients", return_value=(self.search, self.llm)):
            page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "news_validator.py"), default_timeout=20).run()
            page.button[2].click().run()
            self.assertIn("Mars", page.text_area[0].value)
            page.button[-1].click().run()
            self.assertFalse(page.exception)
            self.assertTrue(any("Verdict: TRUE" in x.value for x in page.markdown))
            self.assertTrue(any("The mission launched." in x.value for x in page.text))
            page.checkbox[0].check()
            self.search.search.side_effect = TimeoutError("secret")
            page.button[-1].click().run()
            self.assertFalse(page.exception)
            self.assertIn("Search unavailable", page.error[0].value)
            self.assertNotIn("secret", page.error[0].value)
            self.assertFalse(any("Verdict: TRUE" in x.value for x in page.markdown))
