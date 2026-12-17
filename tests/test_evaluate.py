import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate import main, summarize


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        stats = summarize([{"expected": "TRUE", "predicted": "TRUE", "seconds": 1},
                           {"expected": "FALSE", "predicted": "TRUE", "seconds": 3},
                           {"error": "timeout"}])
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertAlmostEqual(stats["macro_f1"], 1 / 3)
        self.assertEqual(stats["p95_seconds"], 3)
        self.assertEqual(stats["median_seconds"], 2)
        self.assertNotIn("accuracy", summarize([{"error": "timeout"}]))

    def test_smoke_dataset_offline(self):
        dataset = Path(__file__).resolve().parents[1] / "evaluation" / "smoke.jsonl"
        with patch("sys.argv", ["evaluate.py", str(dataset)]), patch("evaluate.build_clients") as clients:
            main()
            clients.assert_not_called()
