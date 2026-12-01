import unittest
from agent_lab.eval import evaluate


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.cases = [{"id": f"case-{i}", "split": "dev", "family": "tool"} for i in range(5)]
        self.cases += [{"id": "held-out", "split": "test", "family": "tool"}]
        self.results = []
        for v in ("general", "specialist"):
            self.results += [{"id": f"case-{i}", "variant": v, "ok": True,
                              "seconds": 2.0 if v == "general" else 1.0,
                              "cost_usd": 0.1 if v == "general" else 0.01}
                             for i in range(5)]

    def test_valid_comparison(self):
        x = evaluate(self.cases, self.results)
        self.assertEqual(x["n"], 5)
        self.assertAlmostEqual(x["comparisons"]["specialist"]["time_savings"], 0.5)
        self.assertEqual(x["comparisons"]["specialist"]["status"], "meets_dev_thresholds")
        self.assertEqual(x["comparisons"]["specialist"]["regressions"], 0)

    def test_low_baseline_is_invalid(self):
        for row in self.results:
            if row["variant"] == "general" and row["id"] == "case-0":
                row["ok"] = False
        self.assertFalse(evaluate(self.cases, self.results, min_baseline=0.9)["valid_baseline"])

    def test_different_cases_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            evaluate(self.cases, self.results[:-1])

    def test_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate result"):
            evaluate(self.cases, self.results + [dict(self.results[0])])

    def test_bogus_success_rejected(self):
        self.results[0]["ok"] = 1
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate(self.cases, self.results)

    def test_test_set_not_used_by_default(self):
        self.results += [{"id": "held-out", "variant": v, "ok": False,
                          "seconds": 9, "cost_usd": 1}
                         for v in ("general", "specialist")]
        x = evaluate(self.cases, self.results)
        self.assertEqual(x["split"], "dev")
        self.assertEqual(x["n"], 5)


if __name__ == "__main__":
    unittest.main()
