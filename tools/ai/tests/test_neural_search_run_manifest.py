import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.run_manifest import (
    RUNTIME_IMAGE_ID,
    RunManifestError,
    create_rapid_run_manifest,
)
from tools.ai.neural_search.bundle import (
    BELIEF_PROPOSAL_CONTRACT,
    RNG_CONTRACT,
    TARGET_CONTRACT,
)
from tools.ai.neural_search.compile_gate import (
    CompileGateError,
    selected_precision,
)
from tools.ai.neural_search.split import semantic_sha256


def sealed(value, field):
    result = dict(value)
    result[field] = semantic_sha256(result)
    return result


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class NeuralSearchRunManifestTest(unittest.TestCase):
    def test_compile_gate_uses_the_sealed_selected_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "precision.json"
            value = sealed(
                {
                    "selected_precision": "bfloat16",
                    "bf16_qualified": True,
                },
                "report_sha256",
            )
            write(path, value)
            self.assertEqual(selected_precision(path), "bfloat16")

            value["bf16_qualified"] = False
            value["report_sha256"] = semantic_sha256(
                {
                    key: item
                    for key, item in value.items()
                    if key != "report_sha256"
                }
            )
            write(path, value)
            with self.assertRaisesRegex(CompileGateError, "inconsistent"):
                selected_precision(path)

    def test_binds_first_phase_gates_data_and_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_commit = "a" * 40
            preflight = {
                "source": {"commit": source_commit},
                "image": {"id": RUNTIME_IMAGE_ID},
                "open_spiel": {
                    "num_distinct_actions": 4512,
                    "information_state_tensor_size": 18134,
                },
                "torch": {"cuda_available": True, "bf16_supported": True},
                "ctest": {
                    "failed": 0,
                    "excluded_project_tests": ["duel_mccfr_subgame_test"],
                },
                "evaluation_runner": {"sha256": "1" * 64},
            }
            precision = sealed(
                {
                    "selected_precision": "float32_tf32",
                    "bf16_qualified": False,
                },
                "report_sha256",
            )
            compile_report = sealed(
                {
                    "selected_execution": "eager",
                    "compile_qualified": False,
                    "precision": "float32_tf32",
                },
                "report_sha256",
            )
            actors = sealed(
                {
                    "actor_counts": [8, 12, 16],
                    "probe_mode": "minimum-duration-complete-waves",
                    "minimum_probe_seconds": 300.0,
                    "fixed_waves_per_probe": None,
                    "selected_actor_count": 16,
                    "rows": [
                        {
                            "actor_count": actor_count,
                            "games_per_second": actor_count / 100,
                            "stable": True,
                            "maximum_wave_queue_wait_p95_ms": 2.0,
                        }
                        for actor_count in (8, 12, 16)
                    ],
                },
                "report_sha256",
            )
            resume = sealed(
                {
                    "passed": True,
                    "checkpoint_seconds": 0.5,
                    "resume_seconds": 0.5,
                    "queue_wait_p95_ms": 2.0,
                },
                "report_sha256",
            )
            split = sealed(
                {
                    "train": {"groups": 457},
                    "recovery_supervised_heldout": {
                        "groups": 64,
                        "sample_payloads_read": False,
                    },
                    "selection": {"sample_payloads_read": False},
                    "cross_partition_group_leakage": 0,
                },
                "manifest_sha256",
            )
            corpus = sealed(
                {
                    "source": {
                        "split_manifest_sha256": split["manifest_sha256"],
                        "audit_manifest_sha256": "2" * 64,
                        "dataset_sha256": "3" * 64,
                    },
                    "partition": {
                        "groups": 457,
                        "heldout_sample_payloads_opened": False,
                    },
                },
                "manifest_sha256",
            )
            paths = {
                name: write(root / f"{name}.json", value)
                for name, value in {
                    "preflight": preflight,
                    "precision": precision,
                    "compile": compile_report,
                    "actors": actors,
                    "resume": resume,
                    "split": split,
                    "corpus": corpus,
                }.items()
            }
            manifest = create_rapid_run_manifest(
                source_commit=source_commit,
                started_at="2026-08-03T00:00:00+00:00",
                prepared_at="2026-08-03T00:25:00+00:00",
                preflight_path=paths["preflight"],
                precision_path=paths["precision"],
                compile_path=paths["compile"],
                actor_sweep_path=paths["actors"],
                resume_smoke_path=paths["resume"],
                split_path=paths["split"],
                corpus_path=paths["corpus"],
            )
            self.assertEqual(manifest["contract_id"], "rapid-da-is-exit-v2")
            self.assertEqual(manifest["schedule"]["total_generations"], 4)
            self.assertEqual(manifest["schedule"]["total_self_play_games"], 1_024)
            self.assertEqual(manifest["schedule"]["total_learner_updates"], 256)
            self.assertEqual(
                manifest["schedule"]["milestone_generations"],
                {"g0": 0, "g2": 2, "g4": 4},
            )
            self.assertEqual(
                manifest["schedule"]["rapid_trend"],
                {"root_start": 50_000, "root_count": 32},
            )
            self.assertEqual(
                manifest["schedule"]["rapid_confirmation"],
                {
                    "root_start": 50_128,
                    "root_count": 64,
                    "read_once_after_g4_freeze": True,
                },
            )
            self.assertEqual(manifest["wall_clock"]["maximum_seconds"], 18_900)
            self.assertEqual(manifest["runtime"]["selected_actor_count"], 16)
            self.assertEqual(
                manifest["runtime"]["selected_actor_games_per_second"], 0.16
            )
            self.assertEqual(manifest["data"]["train_groups"], 457)
            self.assertEqual(
                manifest["belief_proposal"], BELIEF_PROPOSAL_CONTRACT
            )
            self.assertEqual(manifest["rng"], RNG_CONTRACT)
            self.assertEqual(manifest["targets"], TARGET_CONTRACT)
            self.assertEqual(
                len(manifest["contracts"]["rules_contract_sha256"]), 64
            )
            self.assertEqual(len(manifest["manifest_sha256"]), 64)

            with self.assertRaisesRegex(RunManifestError, "30-minute window"):
                create_rapid_run_manifest(
                    source_commit=source_commit,
                    started_at="2026-08-03T00:00:00+00:00",
                    prepared_at="2026-08-03T00:31:00+00:00",
                    preflight_path=paths["preflight"],
                    precision_path=paths["precision"],
                    compile_path=paths["compile"],
                    actor_sweep_path=paths["actors"],
                    resume_smoke_path=paths["resume"],
                    split_path=paths["split"],
                    corpus_path=paths["corpus"],
                )

            actors["rows"][0]["maximum_wave_queue_wait_p95_ms"] = 51
            actors["report_sha256"] = semantic_sha256(
                {key: value for key, value in actors.items() if key != "report_sha256"}
            )
            write(paths["actors"], actors)
            with self.assertRaisesRegex(RunManifestError, "did not qualify"):
                create_rapid_run_manifest(
                    source_commit=source_commit,
                    started_at="2026-08-03T00:00:00+00:00",
                    prepared_at="2026-08-03T00:25:00+00:00",
                    preflight_path=paths["preflight"],
                    precision_path=paths["precision"],
                    compile_path=paths["compile"],
                    actor_sweep_path=paths["actors"],
                    resume_smoke_path=paths["resume"],
                    split_path=paths["split"],
                    corpus_path=paths["corpus"],
                )


if __name__ == "__main__":
    unittest.main()
