import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from app import complete
from groq import RateLimitError

from summarize_runs import merge
from compare import Experiment, report, sample
from evaluate import Example
from evidence import Source
from passages import numbered, resolve


class ExperimentTests(unittest.TestCase):
    def test_translated_examples(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/regional.jsonl"
        cases = [Example.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({case.id for case in cases}), 21)
        self.assertEqual(len(cases), 21)
        for language in ("hi", "ta", "te"):
            self.assertEqual(sum(c.language == language for c in cases), 7)
            self.assertEqual({c.expected for c in cases if c.language == language},
                             {"TRUE", "FALSE", "PARTIALLY TRUE"})

    def test_ranker_control_replays_original_inputs(self):
        search, model = Mock(), Mock()
        call = model.chat.completions.create
        call.return_value.usage.prompt_tokens = 10
        call.return_value.usage.completion_tokens = 15
        run = Experiment(search, model)
        run.mode = "advanced"
        run.inputs = run.outputs = run.credits = 0
        options = dict(query="mission", search_depth="advanced")
        plan = dict(response_format={"json_schema": {"name": "plan"}})
        rows, response = run.search(**options), run.create(**plan)
        run.mode = "semantic"
        self.assertIs(run.search(**options), rows)
        self.assertIs(run.create(**plan), response)
        self.assertEqual((run.credits, run.inputs, run.outputs), (2, 10, 15))
        search.search.assert_called_once()
        call.assert_called_once()

    def test_paired_counts_skip_errors(self):
        data = dict(id="a", expected="TRUE", seconds=1)
        rows = [dict(data, mode="basic", error="timeout"), dict(data, mode="advanced", predicted="TRUE"),
                dict(data, mode="semantic", predicted="FALSE")]
        result = report(rows)
        self.assertEqual(result["deep_vs"]["basic"]["paired"], 0)
        self.assertEqual(result["deep_vs"]["semantic"]["deep_wins"], 1)

    def test_only_server_supplies_quotation(self):
        text = "चंद्रयान का प्रक्षेपण हुआ।"
        _, lookup = numbered([Source(source_id=1, title="report", url="https://example.org", content=text)])
        ref = dict(basis="RECORD", origin="archive", passage_id=1, stance="SUPPORTS")
        result = dict(coverage="COMPLETE", explanation="Confirmed", citations=[ref])
        self.assertEqual(json.loads(resolve(json.dumps(result), False, lookup, []))["citations"][0]["quote"], text)
        ref["quote"] = "Invented."
        with self.assertRaises(ValueError):
            resolve(json.dumps(result), False, lookup, [])

    @patch("app.sleep")
    def test_retry_bound(self, sleep):
        model, status = Mock(), Mock()
        def throttled(delay):
            return RateLimitError("slow", response=Mock(headers={"retry-after": delay}), body=None)
        call = model.chat.completions.create
        call.side_effect = [throttled("4"), "ok"]
        self.assertEqual(complete(model, status), "ok")
        sleep.assert_called_once_with(8)
        call.side_effect = [throttled("120")]
        with self.assertRaises(RateLimitError):
            complete(model, status)
        self.assertEqual(call.call_count, 3)

    def test_summary_includes_failed_attempts(self):
        case = dict(id="a", language="hi", expected="TRUE", claim="private text", mode="basic",
                    credits=1, seconds=2, estimated_usd=.008)
        failed = dict(model="m", rows=[dict(case, error="quota")])
        passed = dict(model="m", rows=[dict(case, predicted="TRUE")])
        summary = merge([failed, passed])
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["modes"]["basic"]["accuracy"], 1)
        self.assertEqual(summary["tavily_credits"], 2)
        self.assertNotIn("private text", json.dumps(summary))
        with self.assertRaises(ValueError):
            merge([failed, dict(passed, model="other")])
