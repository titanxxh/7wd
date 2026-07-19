import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools.ai.run_ppo_stretch import (
    StretchError,
    checkpoint_records,
    history_contains,
    load_or_initialize_state,
    next_target,
    protected_paths,
    prune_segment,
    run_checked,
    run_stretch,
    runtime_python,
    training_command,
    validate_parity,
    validate_validation,
)


def write_checkpoint(output, update, decisions, digest=None, history=()):
    checkpoint = output / "checkpoints" / f"update-{update:06d}"
    checkpoint.mkdir(parents=True)
    checkpoint_id = digest or f"{update:064x}"
    manifest = {
        "checkpoint_id": checkpoint_id,
        "update": update,
        "current_policy_decisions": decisions,
        "history_pool": {
            "previous_champion": None,
            "milestones": [
                {
                    "checkpoint_id": item,
                    "relative_checkpoint": "checkpoints/update-000001",
                }
                for item in history
            ],
        },
    }
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    return checkpoint


class PpoStretchTest(unittest.TestCase):
    def test_checkpoint_records_are_sorted_and_targets_stop_at_50m(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_checkpoint(output, 12, 10_030_000)
            write_checkpoint(output, 11, 10_005_276)
            records = checkpoint_records(output)
        self.assertEqual([record.update for record in records], [11, 12])
        self.assertEqual(next_target(10_005_276), 11_000_000)
        self.assertEqual(next_target(49_990_000), 50_000_000)
        self.assertEqual(next_target(50_000_000), 50_000_000)

    def test_checkpoint_records_reject_invalid_manifest_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = write_checkpoint(output, 11, 10_005_276)
            manifest = json.loads((checkpoint / "manifest.json").read_text())
            manifest["update"] = 12
            (checkpoint / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(StretchError, "update"):
                checkpoint_records(output)

    def test_prune_segment_only_removes_unprotected_intermediate_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            old = write_checkpoint(output, 397, 10_005_276)
            first = write_checkpoint(output, 398, 10_030_082)
            protected = write_checkpoint(output, 399, 10_055_000)
            final = write_checkpoint(output, 400, 11_001_000)
            final_record = checkpoint_records(output)[-1]
            removed = prune_segment(
                output,
                397,
                final_record,
                {protected.resolve()},
            )
            self.assertEqual(removed, ["checkpoints/update-000398"])
            self.assertTrue(old.is_dir())
            self.assertFalse(first.exists())
            self.assertTrue(protected.is_dir())
            self.assertTrue(final.is_dir())

    def test_protected_paths_include_initial_milestones_final_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            initial = write_checkpoint(output, 397, 10_005_276)
            history = write_checkpoint(output, 398, 10_030_082)
            milestone = write_checkpoint(output, 399, 10_055_000)
            final = write_checkpoint(output, 400, 11_001_000)
            manifest_path = final / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["history_pool"]["milestones"] = [
                {
                    "checkpoint_id": "a" * 64,
                    "relative_checkpoint": history.relative_to(output).as_posix(),
                }
            ]
            manifest_path.write_text(json.dumps(manifest))
            state = {
                "configuration": {
                    "initial_checkpoint": initial.relative_to(output).as_posix(),
                },
                "milestones": [milestone.relative_to(output).as_posix()],
            }
            final_record = checkpoint_records(output)[-1]
            self.assertEqual(
                protected_paths(output, state, final_record),
                {
                    initial.resolve(),
                    history.resolve(),
                    milestone.resolve(),
                    final.resolve(),
                },
            )

    def test_state_reloads_atomically_and_rejects_configuration_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            training_root = root / "source"
            build_dir = root / "build"
            (training_root / "tools/ai").mkdir(parents=True)
            (build_dir / "open_spiel-build/python").mkdir(parents=True)
            (training_root / "tools/ai/train_ppo.py").write_text("")
            (training_root / "tools/ai/evaluate_ppo.py").write_text("")
            (build_dir / "open_spiel-build/python/pyspiel.so").write_text("")
            (build_dir / "duel_evaluation_runner").write_text("")
            checkpoint = write_checkpoint(output, 397, 10_005_276)
            report = output / "milestone-10m-vs-uniform-validation.json"
            report.write_text("{}")
            state = load_or_initialize_state(
                output,
                training_root,
                build_dir,
                checkpoint,
                report,
            )
            reloaded = load_or_initialize_state(
                output,
                training_root,
                build_dir,
                checkpoint,
                report,
            )
            self.assertEqual(reloaded, state)
            self.assertEqual(state["phase"], "training")
            self.assertEqual(state["segment_target"], 11_000_000)
            self.assertEqual(
                list(output.glob(".stretch-state.json.*")),
                [],
            )
            changed_build = root / "changed-build"
            changed_build.mkdir()
            with self.assertRaisesRegex(StretchError, "configuration"):
                load_or_initialize_state(
                    output,
                    training_root,
                    changed_build,
                    checkpoint,
                    report,
                )

    def test_parity_requires_exact_checkpoint_and_validation_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = write_checkpoint(output, 400, 11_001_000)
            record = checkpoint_records(output)[0]
            report = output / "parity.json"
            value = {
                "checkpoint_id": record.checkpoint_id,
                "state_count": 10_000,
                "max_probability_error": 0.0,
                "max_value_error": 0.0,
                "illegal_probability_mass": 0.0,
                "action_ordering_exact": True,
                "validation_roots": [30000, 30255],
            }
            report.write_text(json.dumps(value))
            validate_parity(record, report)
            value["checkpoint_id"] = "f" * 64
            report.write_text(json.dumps(value))
            with self.assertRaisesRegex(StretchError, "parity"):
                validate_parity(record, report)

    def test_training_command_adds_each_evaluated_milestone_once(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            without_history = write_checkpoint(output, 397, 10_005_276)
            milestone_id = json.loads(
                (without_history / "manifest.json").read_text()
            )["checkpoint_id"]
            with_history = write_checkpoint(
                output,
                398,
                10_030_082,
                history=(milestone_id,),
            )
            records = checkpoint_records(output)
            self.assertFalse(history_contains(records[0], milestone_id))
            self.assertTrue(history_contains(records[1], milestone_id))
            common = (
                Path("/venv/python"),
                Path("/source"),
                Path("/build"),
                output,
                11_000_000,
                without_history,
                Path("/validation.json"),
            )
            first = training_command(*common, resume=records[0])
            resumed = training_command(*common, resume=records[1])
            self.assertIn("--add-evaluated-milestone", first)
            self.assertNotIn("--add-evaluated-milestone", resumed)

    def test_validation_reuses_the_fixed_history_policy_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = write_checkpoint(
                output,
                400,
                11_001_000,
                digest="1" * 64,
            )
            policy = checkpoint / "policy.ts"
            policy.write_bytes(b"policy")
            policy_hash = hashlib.sha256(policy.read_bytes()).hexdigest()
            manifest_path = checkpoint / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"] = {"policy.ts": policy_hash}
            manifest["runtime"] = {
                "source": {"engine": "frozen"},
                "schemas": {"chance_scope_registry_sha256": "2" * 64},
                "gates": {"stage2": "passed"},
            }
            manifest_path.write_text(json.dumps(manifest))
            report = output / "validation.json"
            report.write_text(
                json.dumps(
                    {
                        "report_version": 1,
                        "evaluation_set": "Validation",
                        "validation_roots": [30000, 30255],
                        "candidate": {
                            "checkpoint_id": "1" * 64,
                            "policy_id": int("1" * 16, 16),
                            "policy_sha256": policy_hash,
                            "current_policy_decisions": 11_001_000,
                        },
                        "source": manifest["runtime"]["source"],
                        "schemas": manifest["runtime"]["schemas"],
                        "gates": manifest["runtime"]["gates"],
                        "runner": {
                            "chance_scope_registry_sha256": "2" * 64,
                        },
                        "summary": {
                            "pair_count": 256,
                            "game_count": 512,
                            "canonical_result_sha256": "3" * 64,
                        },
                    }
                )
            )
            record = checkpoint_records(output)[0]
            loaded = []
            validate_validation(
                output,
                record,
                report,
                policy_loader=lambda path: loaded.append(path),
            )
            self.assertEqual(loaded, [policy])

    def test_failed_command_is_recorded_before_raising(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            state = {"version": 1, "phase": "training"}
            command = [sys.executable, "-c", "raise SystemExit(7)"]
            with self.assertRaisesRegex(StretchError, "exit code 7"):
                run_checked(command, output, state)
            saved = json.loads((output / "stretch-state.json").read_text())
            self.assertEqual(saved["phase"], "failed")
            self.assertEqual(saved["returncode"], 7)
            self.assertEqual(saved["failed_command"], command)

    def test_runtime_python_preserves_virtualenv_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            self.assertEqual(runtime_python(python), python.absolute())

    def test_stretch_revalidates_an_already_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            training_root = root / "source"
            build_dir = root / "build"
            (training_root / "tools/ai").mkdir(parents=True)
            (build_dir / "open_spiel-build/python").mkdir(parents=True)
            (training_root / "tools/ai/train_ppo.py").write_text("")
            (training_root / "tools/ai/evaluate_ppo.py").write_text("")
            (build_dir / "open_spiel-build/python/pyspiel.so").write_text("")
            (build_dir / "duel_evaluation_runner").write_text("")
            checkpoint = write_checkpoint(output, 2000, 50_000_000)
            report = output / "milestone-50m-vs-uniform-validation.json"
            report.write_text("{}")
            with (
                patch("tools.ai.run_ppo_stretch.validate_parity") as parity,
                patch("tools.ai.run_ppo_stretch.validate_validation") as validation,
                redirect_stdout(io.StringIO()),
            ):
                state = run_stretch(
                    training_root,
                    build_dir,
                    output,
                    checkpoint,
                    report,
                )
            parity.assert_called_once()
            validation.assert_called_once()
            self.assertEqual(state["phase"], "complete")
            self.assertEqual(state["current_checkpoint"], checkpoint.relative_to(output).as_posix())


if __name__ == "__main__":
    unittest.main()
