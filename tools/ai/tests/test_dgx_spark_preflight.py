import tempfile
import unittest
from pathlib import Path

from tools.ai.dgx_spark_preflight import PreflightError, _ctest_summary


class CTestSummaryTest(unittest.TestCase):
    def _summary(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ctest.log"
            path.write_text(text, encoding="utf-8")
            return _ctest_summary(path)

    def test_reports_enabled_disabled_and_timing(self):
        summary = self._summary(
            "1/3 Test #1: one Passed\n"
            "2/3 Test #2: two Passed\n"
            "3/3 Test #3: three ***Not Run (Disabled)\n"
            "100% tests passed, 0 tests failed out of 2\n"
            "Total Test time (real) = 12.34 sec\n"
        )

        self.assertEqual(summary["registered"], 4)
        self.assertEqual(summary["enabled"], 2)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["disabled"], 1)
        self.assertEqual(
            summary["excluded_project_tests"], ["duel_mccfr_subgame_test"]
        )
        self.assertEqual(summary["total_seconds"], 12.34)

    def test_rejects_failed_ctest_evidence(self):
        with self.assertRaisesRegex(PreflightError, "not fully passing"):
            self._summary(
                "1/1 Test #1: one Failed\n"
                "0% tests passed, 1 tests failed out of 1\n"
                "Total Test time (real) = 1.00 sec\n"
            )


class RuntimeLauncherContractTest(unittest.TestCase):
    def test_freezes_absolute_clang_17_compiler_paths(self):
        launcher = Path(__file__).parents[1] / "run_dgx_spark_preflight.sh"
        text = launcher.read_text(encoding="utf-8")

        self.assertIn("-DCMAKE_C_COMPILER=/usr/bin/clang-17", text)
        self.assertIn("-DCMAKE_CXX_COMPILER=/usr/bin/clang++-17", text)


class FirstPhaseLauncherContractTest(unittest.TestCase):
    def test_prepares_run_manifest_inside_the_pinned_runtime(self):
        launcher = Path(__file__).parents[1] / "run_neural_search_first_hour.sh"
        text = launcher.read_text(encoding="utf-8")

        self.assertIn("python tools/ai/prepare_neural_search_run.py", text)
        self.assertIn("rapid-da-is-exit-v2/seed-20260803-v1", text)
        self.assertNotIn("rapid-da-is-exit-v1/seed-20260803-v1", text)
        self.assertNotIn(
            'python3 "${DUEL_REPO_ROOT}/tools/ai/prepare_neural_search_run.py"',
            text,
        )


if __name__ == "__main__":
    unittest.main()
