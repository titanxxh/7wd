import copy
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ai.neural_search.split import semantic_sha256
from tools.ai.population_crossplay import (
    ANCHORS,
    DEVELOPMENT_REPORT_CONTRACT_ID,
    DEVELOPMENT_EVALUATION_SET,
    DEVELOPMENT_ROOT_COUNT,
    DEVELOPMENT_ROOT_START,
    MODES,
    POLICY_BY_NAME,
    POLICY_ORDER,
    ComparisonTask,
    PairObservation,
    PopulationCrossplayError,
    analyze_confirmation,
    analyze_mode,
    build_confirmation_plan,
    confirmation_tasks,
    development_tasks,
    observation_evidence,
    recommended_training_parent,
    regret_matching,
    simple_cycles,
    task_endpoint,
    validate_antisymmetric_payoff,
    validate_cell_report,
)
from tools.ai.ppo.evaluation import EvaluationError, summarize_runner_output
from tools.ai.run_population_crossplay import (
    DEFAULT_OUTPUT,
    ROOT as RUN_ROOT,
    _build_tree,
    _evaluate_task,
    _revalidate_development,
    _resolve_formal_output,
    _validate_confirmation_tree,
    _validate_run_manifest_contract,
    _validate_development_tree,
    _write_private_json,
)
from tools.ai.tests.test_agent_evaluation import payload, policies, policy


def fixture_observations(mode, overrides=None):
    overrides = overrides or {}
    result = []
    for task in development_tasks():
        if task.mode != mode:
            continue
        mean, seats = overrides.get(
            (task.candidate, task.opponent), (0.5, (0.5, 0.5))
        )
        result.append(
            PairObservation(
                mode=mode,
                candidate=task.candidate,
                opponent=task.opponent,
                paired_mean=mean,
                paired_interval=(max(0.0, mean - 0.05), min(1.0, mean + 0.05)),
                seat_means=seats,
            )
        )
    return result


class PopulationCrossplayTest(unittest.TestCase):
    def test_formal_output_root_cannot_be_redirected(self):
        self.assertEqual(_resolve_formal_output(DEFAULT_OUTPUT), DEFAULT_OUTPUT.resolve())
        with tempfile.TemporaryDirectory() as directory:
            redirected = Path(directory) / "redirected"
            with self.assertRaises(PopulationCrossplayError):
                _resolve_formal_output(redirected)
            link = Path(directory) / "link"
            link.symlink_to(DEFAULT_OUTPUT)
            with self.assertRaises(PopulationCrossplayError):
                _resolve_formal_output(link)

    def test_build_tree_requires_canonical_sibling_targets_and_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            runner = build / "duel_evaluation_runner"
            protocol = build / "duel_evaluation_protocol_test"
            runner.write_bytes(b"runner")
            protocol.write_bytes(b"protocol")
            (build / "CMakeCache.txt").write_text(
                "\n".join(
                    (
                        "CMAKE_BUILD_TYPE:STRING=Release",
                        "CMAKE_C_COMPILER:UNINITIALIZED=clang-17",
                        "CMAKE_CXX_COMPILER:UNINITIALIZED=clang++-17",
                        "SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER:BOOL=ON",
                        f"CMAKE_HOME_DIRECTORY:INTERNAL={RUN_ROOT}",
                    )
                ),
                encoding="utf-8",
            )
            selected, evidence = _build_tree(runner, protocol)
            self.assertEqual(selected, build)
            self.assertEqual(evidence["build_type"], "Release")

            outside = build / "other"
            outside.mkdir()
            moved = outside / protocol.name
            moved.write_bytes(b"protocol")
            with self.assertRaises(PopulationCrossplayError):
                _build_tree(runner, moved)

    def test_output_writer_uses_private_directory_and_json_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir(mode=0o700)
            target = output / "development/raw/g0-vs-g1/report.json"
            _write_private_json(output, target, {"ok": True})
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            for path in (
                output,
                output / "development",
                output / "development/raw",
                output / "development/raw/g0-vs-g1",
            ):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)

    def test_failed_cell_retains_private_root_shards_for_diagnosis(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir(mode=0o700)
            task = ComparisonTask("raw", "g0", "g1")
            with mock.patch(
                "tools.ai.run_population_crossplay.run_validation",
                side_effect=EvaluationError("fixture failure"),
            ) as run_validation_mock:
                with self.assertRaises(PopulationCrossplayError):
                    _evaluate_task(
                        runner=Path(directory) / "runner",
                        output=output,
                        task=task,
                        stage="development",
                        runner_sha256="a" * 64,
                        expected_protocol={},
                    )
            self.assertTrue(run_validation_mock.call_args.kwargs["candidate_logits"])
            self.assertTrue(run_validation_mock.call_args.kwargs["opponent_logits"])
            scratch = (
                output
                / ".failures/development/raw"
                / task.slug
            )
            self.assertTrue(scratch.is_dir())
            self.assertEqual(stat.S_IMODE(scratch.stat().st_mode), 0o700)

    def test_development_tree_is_exact_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir(mode=0o700)
            paths = {
                Path("run-manifest.json"),
                Path("development/report.json"),
                Path("confirmation/plan.json"),
                *(
                    Path(task.manifest(stage="development")["output"])
                    for task in development_tasks()
                ),
            }
            for path in paths:
                _write_private_json(output, output / path, {"path": str(path)})
            _validate_development_tree(output)

            confirmation_task = ComparisonTask("raw", "g1", "g0")
            _write_private_json(
                output,
                output
                / confirmation_task.manifest(stage="confirmation")["output"],
                {},
            )
            _write_private_json(output, output / "confirmation/report.json", {})
            _validate_confirmation_tree(output, (confirmation_task,))
            _write_private_json(output, output / "unexpected.json", {})
            with self.assertRaises(PopulationCrossplayError):
                _validate_confirmation_tree(output, (confirmation_task,))

    def test_run_manifest_contract_rejects_resealed_orchestration_drift(self):
        source_commit = "a" * 40
        runtime = {"runtime": "fixture"}
        runner_sha256 = "b" * 64
        protocol_sha256 = "c" * 64
        protocol_path = "/workspace/build/duel_evaluation_protocol_test"
        build = {
            "build_directory": "/workspace/build",
            "cmake_cache_sha256": "d" * 64,
            "source_directory": str(RUN_ROOT),
            "build_type": "Release",
            "c_compiler": "clang-17",
            "cxx_compiler": "clang++-17",
            "command": ["cmake", "--build", "/workspace/build"],
            "elapsed_seconds": 1.0,
            "stdout_sha256": "e" * 64,
            "stderr_sha256": "f" * 64,
            "runner_sha256": runner_sha256,
            "protocol_test_sha256": protocol_sha256,
        }
        protocol_test = {
            "path": protocol_path,
            "sha256": protocol_sha256,
            "passed": True,
        }
        protocol = {"protocol": "fixture"}
        inventory = {"inventory_sha256": "1" * 64}
        descriptions = {
            "protocol": protocol,
            "description_sha256": "2" * 64,
        }
        root_probe = {"probe_sha256": "3" * 64}
        output = DEFAULT_OUTPUT.resolve()
        manifest = {
            "contract_id": "learner-population-crossplay-v1",
            "schema_version": 1,
            "source_commit": source_commit,
            "clean_worktree": True,
            "started_at": "2026-08-06T00:00:00+00:00",
            "invocation": {
                "argv": ["python3", "-m", "tools.ai.run_population_crossplay"],
                "cwd": str(RUN_ROOT),
                "stage": "development",
                "runner": "/workspace/build/duel_evaluation_runner",
                "protocol_test": protocol_path,
                "output": str(output),
                "evaluation_workers": 3,
            },
            "runtime": runtime,
            "build": build,
            "runner": {
                "sha256": runner_sha256,
                "protocol": protocol,
                "root_domain_probe": root_probe,
                "protocol_test": protocol_test,
            },
            "policy_inventory": inventory,
            "runner_descriptions": descriptions,
            "root_domains": {
                "learner-population-crossplay-v1-development": [57216, 57280],
                "learner-population-crossplay-v1-confirmation": [57280, 57344],
            },
            "orchestration": {
                "evaluation_workers": 3,
                "root_batch_size": 1,
                "seat_control": "same-root-double-seat",
                "common_random_numbers_across_modes": True,
                "tasks": [
                    task.manifest(stage="development")
                    for task in development_tasks()
                ],
            },
            "resource_gates": {
                "decision_p95_ns_at_most": 500_000_000,
                "decision_max_ns_strictly_less_than": 5_000_000_000,
                "peak_rss_kb_strictly_less_than": 4 * 1024 * 1024,
            },
            "isolation": {
                "training_performed": False,
                "self_play_generated": False,
                "demonstration_payloads_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_read": False,
                "network_used": False,
            },
        }
        manifest["manifest_sha256"] = semantic_sha256(manifest)
        arguments = {
            "source_commit": source_commit,
            "runtime": runtime,
            "build": build,
            "runner_sha256": runner_sha256,
            "protocol_test": protocol_test,
            "inventory": inventory,
            "descriptions": descriptions,
            "root_domain_probe": root_probe,
            "output": output,
        }
        _validate_run_manifest_contract(manifest, **arguments)

        tampered = copy.deepcopy(manifest)
        tampered["orchestration"]["evaluation_workers"] = 2
        tampered.pop("manifest_sha256")
        tampered["manifest_sha256"] = semantic_sha256(tampered)
        with self.assertRaises(PopulationCrossplayError):
            _validate_run_manifest_contract(tampered, **arguments)

    def test_development_inventory_is_exact_and_has_no_diagonal(self):
        tasks = development_tasks()
        self.assertEqual(len(tasks), 54)
        self.assertEqual(len(set(tasks)), 54)
        for mode in MODES:
            selected = [task for task in tasks if task.mode == mode]
            learned = [task for task in selected if task.opponent in POLICY_ORDER]
            anchored = [task for task in selected if task.opponent in ANCHORS]
            self.assertEqual(len(learned), 15)
            self.assertEqual(len(anchored), 12)
            self.assertTrue(all(task.candidate != task.opponent for task in selected))

    def test_frozen_ids_are_derived_from_the_declared_hashes(self):
        for name in POLICY_ORDER:
            frozen = POLICY_BY_NAME[name]
            with self.subTest(name=name):
                self.assertEqual(frozen.raw_id, int(frozen.model_sha256[:16], 16))
                self.assertEqual(
                    frozen.bundle_id, int(frozen.bundle_sha256[:16], 16)
                )

    def test_regret_matching_fixtures_are_deterministic(self):
        matching_pennies = [[1.0, -1.0], [-1.0, 1.0]]
        first = regret_matching(matching_pennies)
        second = regret_matching(matching_pennies)
        self.assertEqual(first, second)
        self.assertEqual(first["row_mixture"], [0.5, 0.5])
        self.assertEqual(first["column_mixture"], [0.5, 0.5])
        self.assertEqual(first["restricted_saddle_gap"], 0.0)

        rock_paper_scissors = [
            [0.0, -1.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 1.0, 0.0],
        ]
        rps = regret_matching(rock_paper_scissors)
        for probability in rps["row_mixture"] + rps["column_mixture"]:
            self.assertAlmostEqual(probability, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(rps["restricted_saddle_gap"], 0.0, places=12)

        dominant = regret_matching([[0.0, 1.0], [-1.0, 0.0]])
        self.assertGreater(dominant["row_mixture"][0], 0.999)
        self.assertGreater(dominant["column_mixture"][0], 0.999)
        self.assertLess(dominant["restricted_saddle_gap"], 0.001)

    def test_population_payoff_rejects_non_antisymmetric_input(self):
        validate_antisymmetric_payoff([[0.0, 1.0], [-1.0, 0.0]])
        with self.assertRaises(PopulationCrossplayError):
            validate_antisymmetric_payoff([[0.0, 1.0], [0.0, 0.0]])
        with self.assertRaises(PopulationCrossplayError):
            regret_matching([[0.0, float("nan")], [0.0, 0.0]])

    def test_cycle_detection_is_canonical(self):
        cycles = simple_cycles(
            POLICY_ORDER,
            {("g0", "g1"), ("g1", "g2"), ("g2", "g0"), ("g3", "g4")},
        )
        self.assertEqual(cycles, (("g0", "g1", "g2"),))

    def test_analysis_orients_reverse_seats_and_finds_cycle(self):
        observations = fixture_observations(
            "raw",
            {
                ("g0", "g1"): (0.60, (0.61, 0.59)),
                ("g1", "g2"): (0.60, (0.58, 0.62)),
                ("g0", "g2"): (0.40, (0.39, 0.41)),
            },
        )
        analysis = analyze_mode("raw", observations)
        g0 = POLICY_ORDER.index("g0")
        g2 = POLICY_ORDER.index("g2")
        self.assertAlmostEqual(analysis["paired_score_matrix"][g2][g0], 0.60)
        self.assertAlmostEqual(analysis["seat_0_score_matrix"][g2][g0], 0.59)
        self.assertAlmostEqual(analysis["seat_1_score_matrix"][g2][g0], 0.61)
        self.assertEqual(
            analysis["suspected_simple_cycles"][0]["nodes"],
            ["g0", "g1", "g2", "g0"],
        )

    def test_parent_selection_uses_the_frozen_tie_break(self):
        analysis = analyze_mode("raw", fixture_observations("raw"))
        matrix = analysis["paired_score_matrix"]
        for row in range(len(POLICY_ORDER)):
            for column in range(len(POLICY_ORDER)):
                matrix[row][column] = 0.5
        analysis["anchors"]["g0"]["one_step:v1"]["paired_mean_score"] = 0.6
        analysis["anchors"]["g1"]["one_step:v1"]["paired_mean_score"] = 0.6
        analysis["anchors"]["g0"]["greedy:v1"]["paired_mean_score"] = 0.7
        analysis["anchors"]["g1"]["greedy:v1"]["paired_mean_score"] = 0.7
        selected = recommended_training_parent(analysis)
        expected = min(
            ("g0", "g1"), key=lambda name: POLICY_BY_NAME[name].raw_id
        )
        self.assertEqual(selected["selected"], expected)

    def test_confirmation_recomputes_development_cells_and_plan(self):
        observations = [
            *fixture_observations("raw"),
            *fixture_observations("bundle"),
        ]
        by_key = {observation.task.key: observation for observation in observations}
        tasks = development_tasks()
        cells = [
            {
                **task.manifest(stage="development"),
                **observation_evidence(by_key[task.key]),
            }
            for task in tasks
        ]
        raw = analyze_mode("raw", observations)
        bundle = analyze_mode("bundle", observations)
        recommendation = recommended_training_parent(raw)
        inventory = {"inventory_sha256": "1" * 64}
        descriptions = {"description_sha256": "2" * 64}
        isolation = {
            "training_performed": False,
            "self_play_generated": False,
        }
        run_manifest = {
            "source_commit": "3" * 40,
            "manifest_sha256": "4" * 64,
            "runtime": {"runtime": "fixture"},
            "policy_inventory": inventory,
            "runner_descriptions": descriptions,
            "isolation": isolation,
        }
        report_sha256 = "5" * 64
        development = {
            "contract_id": DEVELOPMENT_REPORT_CONTRACT_ID,
            "schema_version": 1,
            "verdict": "VALID",
            "source_commit": run_manifest["source_commit"],
            "started_at": "2026-08-06T00:00:00+00:00",
            "finished_at": "2026-08-06T00:00:01+00:00",
            "elapsed_seconds": 1.0,
            "run_manifest_sha256": run_manifest["manifest_sha256"],
            "runtime": run_manifest["runtime"],
            "runner": {"sha256": "6" * 64, "protocol": {"fixture": 1}},
            "identity_checks": {
                "pre_inventory_sha256": inventory["inventory_sha256"],
                "post_inventory_sha256": inventory["inventory_sha256"],
                "pre_description_sha256": descriptions["description_sha256"],
                "post_description_sha256": descriptions["description_sha256"],
                "unchanged": True,
            },
            "policy_identity": {
                "inventory": inventory,
                "runner_descriptions": descriptions,
            },
            "evaluation": {
                "evaluation_set": DEVELOPMENT_EVALUATION_SET,
                "root_start": DEVELOPMENT_ROOT_START,
                "root_count": DEVELOPMENT_ROOT_COUNT,
                "games_per_comparison": DEVELOPMENT_ROOT_COUNT * 2,
                "comparison_count": len(tasks),
                "game_count": len(tasks) * DEVELOPMENT_ROOT_COUNT * 2,
                "missing_comparisons": 0,
                "invalid_comparisons": 0,
                "cells": cells,
                "cell_evidence_sha256": semantic_sha256(cells),
            },
            "matrices": {"raw": raw, "bundle": bundle},
            "recommended_training_parent": recommendation,
            "interpretation_limits": {
                "complete_game_nash": False,
                "complete_game_exploitability": False,
                "nashconv": False,
                "selection_or_release_evidence": False,
                "restricted_population_only": True,
            },
            "isolation": isolation,
            "report_sha256": report_sha256,
        }
        plan = build_confirmation_plan(
            development_report_sha256=report_sha256,
            raw_analysis=raw,
            bundle_analysis=bundle,
        )

        def selected_observation(_report, task, **_kwargs):
            return by_key[task.key]

        with mock.patch(
            "tools.ai.run_population_crossplay._read_sealed", return_value={}
        ), mock.patch(
            "tools.ai.run_population_crossplay.validate_cell_report",
            side_effect=selected_observation,
        ):
            verified = _revalidate_development(
                output=Path("/fixture/output"),
                run_manifest=run_manifest,
                development=development,
                plan=plan,
                runner_sha256="6" * 64,
                expected_protocol={"fixture": 1},
            )
            self.assertEqual(verified, (raw, bundle))

            tampered = copy.deepcopy(development)
            tampered["matrices"]["raw"]["paired_score_matrix"][0][1] = 1.0
            with self.assertRaises(PopulationCrossplayError):
                _revalidate_development(
                    output=Path("/fixture/output"),
                    run_manifest=run_manifest,
                    development=tampered,
                    plan=plan,
                    runner_sha256="6" * 64,
                    expected_protocol={"fixture": 1},
                )

    def test_confirmation_plan_is_mode_scoped_and_sealed(self):
        raw = analyze_mode(
            "raw",
            fixture_observations(
                "raw",
                {
                    ("g0", "g1"): (0.60, (0.60, 0.60)),
                    ("g1", "g2"): (0.60, (0.60, 0.60)),
                    ("g0", "g2"): (0.40, (0.40, 0.40)),
                    ("g3", "frozen-v6"): (0.56, (0.51, 0.52)),
                    ("g0", "g4"): (0.56, (0.56, 0.56)),
                },
            ),
        )
        bundle = analyze_mode(
            "bundle",
            fixture_observations(
                "bundle",
                {("g0", "g4"): (0.44, (0.44, 0.44))},
            ),
        )
        plan = build_confirmation_plan(
            development_report_sha256="a" * 64,
            raw_analysis=raw,
            bundle_analysis=bundle,
        )
        tasks = confirmation_tasks(plan)
        self.assertEqual(
            plan["suspected_cycles"]["raw"][0]["nodes"],
            ["g0", "g1", "g2", "g0"],
        )
        self.assertIn(ComparisonTask("raw", "g0", "g1"), tasks)
        self.assertIn(ComparisonTask("raw", "g3", "frozen-v6"), tasks)
        self.assertIn(ComparisonTask("raw", "g0", "g4"), tasks)
        self.assertIn(ComparisonTask("bundle", "g4", "g0"), tasks)
        tampered = copy.deepcopy(plan)
        tampered["tasks"][0]["candidate"] = "g4"
        with self.assertRaises(PopulationCrossplayError):
            confirmation_tasks(tampered)

        confirmed = [
            PairObservation(
                mode=task.mode,
                candidate=task.candidate,
                opponent=task.opponent,
                paired_mean=0.60,
                paired_interval=(0.51, 0.69),
                seat_means=(0.60, 0.60),
            )
            for task in tasks
        ]
        result = analyze_confirmation(plan, confirmed)
        self.assertTrue(result["payoff_aware_opponent_sampler_allowed"])

        resealed = copy.deepcopy(plan)
        resealed["root_start"] += 1
        resealed.pop("plan_sha256")
        resealed["plan_sha256"] = semantic_sha256(resealed)
        with self.assertRaises(PopulationCrossplayError):
            confirmation_tasks(resealed)

    def test_confirmation_does_not_invent_a_cycle_from_other_reasons(self):
        raw = analyze_mode(
            "raw",
            fixture_observations(
                "raw",
                {
                    ("g0", "g1"): (0.56, (0.50, 0.50)),
                    ("g1", "g2"): (0.56, (0.50, 0.50)),
                    ("g0", "g2"): (0.44, (0.50, 0.50)),
                },
            ),
        )
        bundle = analyze_mode(
            "bundle",
            fixture_observations(
                "bundle",
                {
                    ("g0", "g1"): (0.44, (0.50, 0.50)),
                    ("g1", "g2"): (0.44, (0.50, 0.50)),
                    ("g0", "g2"): (0.56, (0.50, 0.50)),
                },
            ),
        )
        self.assertFalse(raw["suspected_simple_cycles"])
        self.assertFalse(bundle["suspected_simple_cycles"])
        plan = build_confirmation_plan(
            development_report_sha256="b" * 64,
            raw_analysis=raw,
            bundle_analysis=bundle,
        )
        tasks = confirmation_tasks(plan)
        self.assertEqual(len(tasks), 6)
        confirmed = [
            PairObservation(
                mode=task.mode,
                candidate=task.candidate,
                opponent=task.opponent,
                paired_mean=0.60,
                paired_interval=(0.51, 0.69),
                seat_means=(0.60, 0.60),
            )
            for task in tasks
        ]
        result = analyze_confirmation(plan, confirmed)
        self.assertFalse(result["payoff_aware_opponent_sampler_allowed"])
        self.assertEqual(
            result["t1_opponent_distribution"],
            "retain-existing-opponent-distribution",
        )
        self.assertEqual(
            result["confirmed_simple_cycles"], {"raw": [], "bundle": []}
        )

    def test_cell_report_is_recomputed_instead_of_trusting_cached_summary(self):
        frozen = POLICY_BY_NAME["g0"]
        token, _ = task_endpoint("g0", "raw")
        policy_map = policies(
            {
                str(token): policy(
                    str(token),
                    "torchscript_logits_stochastic",
                    frozen.raw_id,
                )
            }
        )
        raw = payload(
            candidate_token=str(token),
            opponent_token="greedy:v1",
            evaluation_set=DEVELOPMENT_EVALUATION_SET,
            root_start=DEVELOPMENT_ROOT_START,
            root_count=DEVELOPMENT_ROOT_COUNT,
            policy_map=policy_map,
        )
        raw["candidate_artifact_sha256"] = frozen.model_sha256
        raw["opponent_artifact_sha256"] = None
        summary = summarize_runner_output(raw)
        report = {
            "runner_sha256": "7" * 64,
            "manifest_sha256": "8" * 64,
            **raw,
            "summary": summary,
        }
        report["report_sha256"] = semantic_sha256(report)
        observation = validate_cell_report(
            report,
            ComparisonTask("raw", "g0", "greedy:v1"),
            stage="development",
            expected_runner_sha256="7" * 64,
        )
        self.assertEqual(observation.paired_mean, summary["paired_mean_score"])

        forged = copy.deepcopy(report)
        forged["summary"]["paired_mean_score"] = 1.0
        forged.pop("report_sha256")
        forged["report_sha256"] = semantic_sha256(forged)
        with self.assertRaises(PopulationCrossplayError):
            validate_cell_report(
                forged,
                ComparisonTask("raw", "g0", "greedy:v1"),
                stage="development",
                expected_runner_sha256="7" * 64,
            )


if __name__ == "__main__":
    unittest.main()
