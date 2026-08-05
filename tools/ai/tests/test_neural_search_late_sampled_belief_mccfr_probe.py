from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.ai import probe_late_sampled_belief_mccfr as probe
from tools.ai.neural_search import late_sampled_belief_mccfr as contract


def _context() -> probe.RootContext:
    return probe.RootContext(
        descriptor=SimpleNamespace(
            partition="update",
            generation=1,
            pair_index=54,
            source_game={"seat_swap": 1},
        ),
        actor=0,
        age=3,
        decision_index=80,
        branching_index=40,
        chosen_action=10,
        actions=(10, 20),
        visits=(128, 128),
        source_behavior=(0.5, 0.5),
        information_string_sha256="i" * 64,
        information_tensor_sha256="t" * 64,
        legal_actions_sha256="l" * 64,
        source_behavior_sha256="b" * 64,
        conditional_root="update:g1:p54",
        worlds=tuple(f"world-{index}" for index in range(contract.WORLD_SUPPORT)),
        world_sha256=tuple(f"{index:064x}" for index in range(contract.WORLD_SUPPORT)),
        world_support_sha256="w" * 64,
    )


def _runner_output() -> str:
    return json.dumps(
        {
            "contract_id": contract.RUNNER_OUTPUT_CONTRACT_ID,
            "schema_version": contract.SCHEMA_VERSION,
            "root_actor": 0,
            "legal_actions": [10, 20],
            "world_support": contract.WORLD_SUPPORT,
            "conditional_root": "update:g1:p54",
            "cached_node_count": 0,
            "root_information_hash": 123,
            "runs": [
                {
                    "seed": seed,
                    "checkpoints": [
                        {
                            "iteration": checkpoint,
                            "probabilities": [0.5, 0.5],
                        }
                        for checkpoint in contract.CHECKPOINTS
                    ],
                }
                for seed in contract.SOLVER_SEEDS
            ],
            "metrics": {
                "elapsed_seconds": 0.25,
                "peak_rss_kib": 1024,
                "seed_workers": contract.SEED_WORKERS,
                "solver_seeds": list(contract.SOLVER_SEEDS),
                "checkpoints": list(contract.CHECKPOINTS),
                "average_type": "simple",
                "algorithm": "external-sampling-mccfr",
            },
        }
    )


def _write_array(path: Path, value: np.ndarray) -> dict[str, object]:
    value.tofile(path)
    path.chmod(0o600)
    payload = path.read_bytes()
    return {
        "file": path.name,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


class LateSampledBeliefMCCFRProbeTest(unittest.TestCase):
    def test_runner_input_excludes_source_behavior_and_deletes_scratch(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "root.json"

            def run(arguments, **kwargs):
                self.assertEqual(kwargs["timeout"], 123)
                payload = json.loads(
                    Path(arguments[arguments.index("--input") + 1]).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(len(payload), 9)
                self.assertNotIn("source_behavior", payload)
                self.assertNotIn("visits", payload)
                self.assertEqual(payload["worlds"], list(_context().worlds))
                self.assertEqual(
                    arguments[:-2], ["/unused/build/duel_mccfr_probe_runner"]
                )
                return subprocess.CompletedProcess(
                    arguments, 0, stdout=_runner_output(), stderr=""
                )

            with patch.object(probe.subprocess, "run", side_effect=run):
                result = probe._runner_root(
                    context=_context(),
                    scratch_path=scratch,
                    build_root=Path("/unused/build"),
                    timeout_seconds=123,
                )
            self.assertFalse(scratch.exists())
        self.assertEqual(result["checkpoint_tv"], 0.0)
        self.assertEqual(result["seed_tv"], 0.0)
        self.assertEqual(result["teacher_policy"], [0.5, 0.5])

    def test_timeout_is_fail_closed_and_deletes_scratch(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "root.json"
            with patch.object(
                probe.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["runner"], 3),
            ):
                with self.assertRaises(probe.LateSampledBeliefMCCFRProbeError):
                    probe._runner_root(
                        context=_context(),
                        scratch_path=scratch,
                        build_root=Path("/unused/build"),
                        timeout_seconds=3,
                    )
            self.assertFalse(scratch.exists())

    def test_policy_source_loader_never_opens_terminal_return(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {
                "information_state": _write_array(
                    root / "information.bin",
                    np.zeros((1, probe.INFORMATION_STATE_SIZE), dtype="<i2"),
                ),
                "actor": _write_array(root / "actor.bin", np.asarray([0], dtype="i1")),
                "visit_offsets": _write_array(
                    root / "offsets.bin", np.asarray([0, 2], dtype="<i8")
                ),
                "visit_actions": _write_array(
                    root / "actions.bin", np.asarray([10, 20], dtype="<i4")
                ),
                "visit_counts": _write_array(
                    root / "counts.bin", np.asarray([128, 128], dtype="<u2")
                ),
                "terminal_return": {
                    "file": "must-not-exist.bin",
                    "bytes": 4,
                    "sha256": "forbidden",
                },
            }
            manifest = {
                "training_shard": {
                    "rows": 1,
                    "visit_entries": 2,
                    "files": files,
                    "games": [],
                }
            }
            source = probe.PolicySourceGeneration(1, manifest, root=root)
            self.assertEqual(
                source.information.shape, (1, probe.INFORMATION_STATE_SIZE)
            )
            self.assertFalse((root / "must-not-exist.bin").exists())

    def test_invalid_reproducibility_or_runtime_is_invalid_not_no_go(self):
        for arguments in (
            dict(
                reproducible=False,
                integrity=True,
                within_deadline=True,
                first_progress_within_deadline=True,
            ),
            dict(
                reproducible=True,
                integrity=True,
                within_deadline=False,
                first_progress_within_deadline=True,
            ),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(probe.LateSampledBeliefMCCFRProbeError):
                    probe._require_valid_qualification(**arguments)

    def test_first_root_deadline_fails_immediately_at_boundary(self):
        probe._require_first_progress(
            repetition=1,
            root_index=0,
            elapsed_seconds=contract.FIRST_PROGRESS_DEADLINE_SECONDS - 0.001,
        )
        probe._require_first_progress(
            repetition=2,
            root_index=0,
            elapsed_seconds=contract.FIRST_PROGRESS_DEADLINE_SECONDS,
        )
        with self.assertRaises(probe.LateSampledBeliefMCCFRProbeError):
            probe._require_first_progress(
                repetition=1,
                root_index=0,
                elapsed_seconds=contract.FIRST_PROGRESS_DEADLINE_SECONDS,
            )

    def test_first_runner_timeout_is_capped_by_first_progress_budget(self):
        with patch.object(probe.time, "monotonic", return_value=100.0):
            self.assertEqual(
                probe._runner_timeout(
                    formal_started=50.0,
                    repetition=1,
                    root_index=0,
                ),
                10,
            )
            self.assertEqual(
                probe._runner_timeout(
                    formal_started=50.0,
                    repetition=2,
                    root_index=0,
                ),
                550,
            )
        with patch.object(probe.time, "monotonic", return_value=109.5):
            with self.assertRaises(probe.LateSampledBeliefMCCFRProbeError):
                probe._runner_timeout(
                    formal_started=50.0,
                    repetition=1,
                    root_index=0,
                )

    def test_parallel_root_execution_preserves_frozen_output_order(self):
        descriptors = tuple(
            SimpleNamespace(
                partition=partition,
                generation=generation,
                pair_index=pair_index,
                source_game={"seat_swap": index % 2},
            )
            for index, (partition, generation, pair_index) in enumerate(
                contract.EXPECTED_SELECTED_IDENTITIES
            )
        )

        class State:
            def serialize(self):
                return "initial"

        class Game:
            def new_initial_state(self):
                return State()

            def deserialize_state(self, value):
                self.value = value
                return State()

        fake_pyspiel = SimpleNamespace(load_game=lambda name: Game())

        def context(*, descriptor, **kwargs):
            index = descriptors.index(descriptor)
            return dataclasses.replace(
                _context(), descriptor=descriptor, actor=index % 2
            )

        def runner(*, context, **kwargs):
            return {
                "partition": context.descriptor.partition,
                "generation": context.descriptor.generation,
                "pair_index": context.descriptor.pair_index,
                "actor": context.actor,
                "cached_node_count": 0,
                "runner": {
                    "seed_workers": contract.SEED_WORKERS,
                    "elapsed_seconds": 0.01,
                    "peak_rss_kib": 100,
                },
            }

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.dict(sys.modules, {"pyspiel": fake_pyspiel}),
                patch.object(
                    probe,
                    "_load_policy_sources",
                    return_value=(
                        {generation: object() for generation in contract.GENERATIONS},
                        {
                            str(generation): f"g{generation}"
                            for generation in contract.GENERATIONS
                        },
                    ),
                ),
                patch.object(probe, "_root_context", side_effect=context),
                patch.object(probe, "_runner_root", side_effect=runner),
            ):
                with redirect_stdout(io.StringIO()):
                    result = probe._run_once(
                        repetition=1,
                        pair_descriptors=descriptors,
                        formal_started=time.monotonic(),
                        scratch_root=Path(directory),
                        build_root=Path("/unused/build"),
                    )
        self.assertEqual(
            [
                (root["partition"], root["generation"], root["pair_index"])
                for root in result["roots"]
            ],
            list(contract.EXPECTED_SELECTED_IDENTITIES),
        )
        self.assertEqual(result["recipe"]["seed_workers"], 3)
        self.assertEqual(result["recipe"]["root_workers"], 4)


if __name__ == "__main__":
    unittest.main()
