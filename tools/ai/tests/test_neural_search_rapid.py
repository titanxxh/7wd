import copy
import hashlib
import json
import stat
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tools.ai.neural_search.bundle import create_manifest, write_manifest
from tools.ai.neural_search.orchestrator import (
    CONFIRMATION_EVALUATIONS,
    OrchestratorError,
    RapidOrchestrator,
)
from tools.ai.neural_search.rapid import (
    RAPID_CONFIRMATION_ROOTS,
    RAPID_CONFIRMATION_START,
    RAPID_TREND_ROOTS,
    RAPID_TREND_START,
    early_no_go,
    final_verdict,
    paired_score_delta,
    seal_evaluation_report,
    validate_strength_report,
)
from tools.ai.ppo.evaluation import summarize_runner_output
from tools.ai.run_neural_search_evaluation import main as evaluation_main
from tools.ai.tests.test_agent_evaluation import (
    payload,
    policies,
    runner_config,
    write_protocol_runner,
)


def report(evaluation_set, root_start, root_count, wins):
    value = payload(
        candidate_token="greedy:v1",
        opponent_token="one_step:v1",
        evaluation_set=evaluation_set,
        root_start=root_start,
        root_count=root_count,
    )
    for index, game in enumerate(value["games"]):
        score = 1.0 if index // 2 < wins else 0.0
        seat = game["candidate_seat"]
        game["candidate_score"] = score
        game["returns"] = (
            [score * 2 - 1, 1 - score * 2]
            if seat == 0
            else [1 - score * 2, score * 2 - 1]
        )
        game["winner"] = seat if score == 1 else 1 - seat
        game["terminal_reason"] = "civilian"
    value["summary"] = summarize_runner_output(value)
    return seal_evaluation_report(value)


class NeuralSearchRapidTest(unittest.TestCase):
    def _bundle(self, root, name, generation):
        bundle = root / name
        bundle.mkdir(parents=True)
        model = bundle / "policy.ts"
        model.write_bytes(f"fixture-{name}".encode())
        manifest = create_manifest(
            model,
            generation=generation,
            run_seed=20260803,
            checkpoint_sha256=f"{generation % 10}" * 64,
            training_mix_sha256=f"{(generation + 1) % 10}" * 64,
        )
        write_manifest(bundle, manifest)
        return bundle

    def test_confirmation_marker_makes_an_interrupted_read_invalid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            t2 = self._bundle(root, "t2", 0)
            t11 = self._bundle(root, "t11", 21)
            runner = root / "runner"
            runner.write_bytes(b"runner")
            orchestrator = object.__new__(RapidOrchestrator)
            orchestrator.root = root
            orchestrator.runner = runner
            orchestrator.manifest = {"manifest_sha256": "a" * 64}
            orchestrator._now = lambda: datetime(
                2026, 8, 3, tzinfo=timezone.utc
            )
            orchestrator._event = lambda stage, value: None

            self.assertTrue(orchestrator._arm_confirmation(t11, t2))
            with self.assertRaisesRegex(OrchestratorError, "cannot be resumed"):
                orchestrator._arm_confirmation(t11, t2)

            for directory in CONFIRMATION_EVALUATIONS.values():
                report = root / "evaluations" / directory / "report.json"
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text("{}", encoding="utf-8")
            self.assertFalse(orchestrator._arm_confirmation(t11, t2))

    def test_warm_start_uses_latest_checkpoint_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "warm-start"
            (output / "checkpoint-000064").mkdir(parents=True)
            (output / "checkpoint-000128").mkdir()
            calls = []
            orchestrator = object.__new__(RapidOrchestrator)
            orchestrator.root = root
            orchestrator.run_manifest_path = root / "run-manifest.json"
            orchestrator._event = lambda stage, value: None

            def run(arguments):
                calls.append(arguments)
                self._bundle(output, "bundle", 0)

            orchestrator._run = run

            self.assertEqual(orchestrator._warm_start(), output / "bundle")
            self.assertEqual(
                calls[0][-2:],
                ["--resume", output / "checkpoint-000128"],
            )

    def test_evaluation_identity_is_bound_to_runner_and_bundles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = self._bundle(root, "candidate", 21)
            opponent = self._bundle(root, "opponent", 0)
            candidate_manifest = json.loads(
                (candidate / "manifest.json").read_text()
            )
            opponent_manifest = json.loads(
                (opponent / "manifest.json").read_text()
            )
            runner = root / "runner"
            runner.write_bytes(b"runner")
            orchestrator = object.__new__(RapidOrchestrator)
            orchestrator.runner = runner
            report_value = {
                "runner_sha256": hashlib.sha256(b"runner").hexdigest(),
                "candidate_policy_hash": candidate_manifest["bundle_sha256"],
                "candidate_policy_contract_sha256": candidate_manifest[
                    "bundle_sha256"
                ],
                "candidate_artifact_sha256": candidate_manifest[
                    "bundle_sha256"
                ],
                "candidate_policy_kind": "neural_search_deterministic",
                "opponent_policy_hash": opponent_manifest["bundle_sha256"],
                "opponent_policy_contract_sha256": opponent_manifest[
                    "bundle_sha256"
                ],
                "opponent_artifact_sha256": opponent_manifest["bundle_sha256"],
                "opponent_policy_kind": "neural_search_deterministic",
            }
            orchestrator._validate_evaluation_identity(
                report_value, candidate, opponent
            )
            report_value["opponent_artifact_sha256"] = "0" * 64
            with self.assertRaisesRegex(OrchestratorError, "opponent identity"):
                orchestrator._validate_evaluation_identity(
                    report_value, candidate, opponent
                )

    def test_full_scheduler_uses_only_preregistered_evaluations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._bundle(root, "warm-start/bundle", 0)
            for generation in range(1, 22):
                self._bundle(
                    root,
                    f"generations/generation-{generation:06d}/bundle",
                    generation,
                )
            started = datetime(2026, 8, 3, tzinfo=timezone.utc)
            orchestrator = object.__new__(RapidOrchestrator)
            orchestrator.root = root
            orchestrator.started = started
            orchestrator.deadline = started.replace(hour=12)
            orchestrator.manifest = {
                "manifest_sha256": "a" * 64,
                "runtime": {"selected_actor_games_per_second": 1.0},
            }
            orchestrator._now = lambda: started.replace(hour=11, minute=59)
            orchestrator._wait_until = lambda stage: None
            orchestrator._before = lambda stage: None
            orchestrator._warm_start = lambda: root / "warm-start/bundle"
            orchestrator._guide_parity = lambda bundle: None
            orchestrator._run_generation = lambda generation: 0.0
            evaluations = []

            def evaluate(*, name, candidate, opponent, evaluation_set):
                evaluations.append((name, evaluation_set))
                if name == "trend-t2-vs-one-step":
                    wins = 51
                elif name == "trend-t4-vs-one-step":
                    wins = 54
                elif name == "trend-t8-vs-one-step":
                    wins = 57
                elif name == "trend-t11-vs-one-step":
                    wins = 59
                elif name == "confirmation-t2-vs-one-step":
                    wins = 102
                elif name == "confirmation-t11-vs-one-step":
                    wins = 115
                elif name == "confirmation-t11-vs-t2":
                    wins = 154
                else:
                    wins = 70
                if evaluation_set == "rapid-trend":
                    return report(
                        evaluation_set,
                        RAPID_TREND_START,
                        RAPID_TREND_ROOTS,
                        wins,
                    )
                return report(
                    evaluation_set,
                    RAPID_CONFIRMATION_START,
                    RAPID_CONFIRMATION_ROOTS,
                    wins,
                )

            orchestrator._evaluation = evaluate
            armed = []
            orchestrator._arm_confirmation = (
                lambda t11, t2: armed.append((t11, t2)) or True
            )

            result = orchestrator.run()

            self.assertEqual(result["verdict"], "GO")
            self.assertEqual(len(armed), 1)
            self.assertEqual(len(evaluations), 10)
            self.assertEqual(
                set(result["evidence"]["direct_trend_reports"]),
                {"t4", "t8", "t11"},
            )
            self.assertEqual(result["evidence"]["runtime_events"]["count"], 4)
            self.assertNotIn("test-v1", {item[1] for item in evaluations})

    def test_evaluation_cli_writes_one_complete_private_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner = root / "runner"
            write_protocol_runner(runner, runner_config(policies()))
            output = root / "report.json"
            arguments = [
                "--runner",
                str(runner),
                "--candidate",
                "greedy:v1",
                "--opponent",
                "one_step:v1",
                "--evaluation-set",
                "rapid-trend",
                "--scratch",
                str(root / "scratch"),
                "--output",
                str(output),
                "--workers",
                "4",
            ]
            self.assertEqual(evaluation_main(arguments), 0)
            report_value = json.loads(output.read_text())
            self.assertEqual(report_value["summary"]["pair_count"], 128)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
            self.assertEqual(evaluation_main(arguments), 1)

    def test_validates_exact_domains_and_rejects_timing_or_hash_drift(self):
        trend = report("rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 64)
        validate_strength_report(
            trend,
            evaluation_set="rapid-trend",
            root_start=RAPID_TREND_START,
            root_count=RAPID_TREND_ROOTS,
        )
        slow = copy.deepcopy(trend)
        slow["summary"]["timings_ns"]["candidate"]["decision"]["p95"] = (
            500_000_001
        )
        slow["report_sha256"] = seal_evaluation_report(
            {key: value for key, value in slow.items() if key != "report_sha256"}
        )["report_sha256"]
        with self.assertRaisesRegex(Exception, "500 ms"):
            validate_strength_report(
                slow,
                evaluation_set="rapid-trend",
                root_start=RAPID_TREND_START,
                root_count=RAPID_TREND_ROOTS,
            )
        tampered = copy.deepcopy(trend)
        tampered["games"][0]["candidate_score"] = 0.5
        with self.assertRaisesRegex(Exception, "SHA256"):
            validate_strength_report(
                tampered,
                evaluation_set="rapid-trend",
                root_start=RAPID_TREND_START,
                root_count=RAPID_TREND_ROOTS,
            )

    def test_mechanical_go_and_early_no_go_use_paired_roots(self):
        trend = {
            "t2": report("rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 51),
            "t4": report("rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 54),
            "t8": report("rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 57),
            "t11": report("rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 59),
        }
        confirmation_t2 = report(
            "rapid-confirmation",
            RAPID_CONFIRMATION_START,
            RAPID_CONFIRMATION_ROOTS,
            102,
        )
        confirmation_t11 = report(
            "rapid-confirmation",
            RAPID_CONFIRMATION_START,
            RAPID_CONFIRMATION_ROOTS,
            115,
        )
        direct = report(
            "rapid-confirmation",
            RAPID_CONFIRMATION_START,
            RAPID_CONFIRMATION_ROOTS,
            154,
        )
        verdict = final_verdict(
            trend_vs_one_step=trend,
            confirmation_t11_vs_t2=direct,
            confirmation_t2_vs_one_step=confirmation_t2,
            confirmation_t11_vs_one_step=confirmation_t11,
        )
        self.assertEqual(verdict.verdict, "GO")
        self.assertGreater(
            paired_score_delta(confirmation_t11, confirmation_t2).overall,
            0.03,
        )

        regressed = report(
            "rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 44
        )
        direct_t8 = report(
            "rapid-trend", RAPID_TREND_START, RAPID_TREND_ROOTS, 57
        )
        self.assertTrue(
            early_no_go(
                t2_vs_one_step=trend["t2"],
                t8_vs_one_step=regressed,
                t8_vs_t2=direct_t8,
            )
        )


if __name__ == "__main__":
    unittest.main()
