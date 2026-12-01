import unittest

from ultron_core.inference_benchmark import _percentile, run_benchmark


class InferenceBenchmarkTests(unittest.TestCase):
    def test_percentile_is_deterministic_and_bounded(self):
        self.assertEqual(_percentile([4.0, 1.0, 3.0, 2.0], 0.5), 2.0)
        self.assertEqual(_percentile([4.0, 1.0, 3.0, 2.0], 0.95), 4.0)

    def test_fixture_benchmark_records_context_and_no_training(self):
        report = run_benchmark(warmup=0, iterations=3, num_threads=1)
        self.assertEqual(report["benchmark"], "ultron-inference-fixture-cpu")
        self.assertFalse(report["training_performed"])
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertFalse(report["trained_quality_evaluated"])
        self.assertFalse(report["physical_memory_enforced"])
        self.assertEqual([case["prompt_characters"] for case in report["cases"]], [16, 64, 192])
        for case in report["cases"]:
            self.assertGreaterEqual(case["latency_ms_median"], 0.0)
            self.assertGreaterEqual(case["latency_ms_p95"], case["latency_ms_median"])
            self.assertLessEqual(case["generated_tokens"], case["max_new_tokens"])


if __name__ == "__main__":
    unittest.main()
