import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.ai.neural_search.elo_gap_policy import (
    MappedEloGapIndex,
    build_elo_gap_index,
    build_skill_partitions,
    elo_development_gates,
    select_elo_endpoint,
)
from tools.ai.neural_search.outcome_values import OutcomeValueBatch
from tools.ai.neural_search.split import semantic_sha256
from tools.ai.neural_search.trajectory_td_policy import trajectory_fold


def _canonical_sha256(value):
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


class _FakeOutcome:
    def __init__(self):
        self.manifest = {
            "manifest_sha256": "outcome-test",
            "source": {"selected_capture_identity_sha256": "capture-test"},
            "games": [
                {
                    "game_id": "game-update",
                    "group_id": "group-update",
                    "partition": "update",
                    "row_start": 0,
                    "decisions": 1,
                    "winner_seat": 0,
                },
                {
                    "game_id": "game-control",
                    "group_id": "group-control",
                    "partition": "control",
                    "row_start": 1,
                    "decisions": 1,
                    "winner_seat": 0,
                },
                {
                    "game_id": "game-audit",
                    "group_id": "group-audit",
                    "partition": "audit",
                    "row_start": 2,
                    "decisions": 1,
                    "winner_seat": 1,
                },
            ],
        }
        self.target = np.asarray((1.0, 1.0, 1.0), dtype=np.float32)
        self.actor = np.asarray((0, 0, 1), dtype=np.int64)
        self.age = np.asarray((1, 2, 3), dtype=np.int64)

    def batch_rows(self, rows):
        return OutcomeValueBatch(
            self.target[rows], self.actor[rows], self.age[rows]
        )


def _metric(*, skill=0.001, outcome=0.0001, kl=0.001, changed=0.03):
    def view(gain):
        return {
            "outcome_gain": gain,
            "nll_delta": 0.001,
            "accuracy_delta": -0.001,
            "kl": kl,
            "argmax_changed": changed,
            "actor": {
                "0": {"outcome_gain": gain},
                "1": {"outcome_gain": gain},
            },
            "age": {
                str(age): {"outcome_gain": gain} for age in range(4)
            },
        }

    return {
        "rows": 10,
        "skill": {"macro": view(skill), "micro": view(skill)},
        "outcome": {"macro": view(outcome), "micro": view(outcome)},
    }


class EloGapPolicyTest(unittest.TestCase):
    def _build_index(self, root):
        root = Path(root)
        capture_root = root / "captures"
        capture_root.mkdir(mode=0o700)
        evidence_records = []
        csv_rows = []
        for ordinal, game in enumerate(_FakeOutcome().manifest["games"], start=11):
            capture = {
                "players": [
                    {"source_id": ordinal * 10 + 1, "local_id": 1},
                    {"source_id": ordinal * 10 + 2, "local_id": 2},
                ]
            }
            payload = json.dumps(capture, sort_keys=True).encode()
            path = capture_root / f"{ordinal}.json"
            path.write_bytes(payload)
            path.chmod(0o600)
            evidence_records.append(
                {
                    "game_id": game["game_id"],
                    "group_id": game["group_id"],
                    "relative_path": path.name,
                    "table_id": ordinal,
                    "size": len(payload),
                    "file_sha256": hashlib.sha256(payload).hexdigest(),
                    "semantic_sha256": _canonical_sha256(capture),
                }
            )
            csv_rows.append(
                {
                    "table_id": ordinal,
                    "player_1_id": ordinal * 10 + 1,
                    "player_1_elo_before": 2000 + ordinal,
                    "player_2_id": ordinal * 10 + 2,
                    "player_2_elo_before": 1800 - ordinal,
                }
            )
        evidence = root / "evidence.json"
        evidence.write_text(
            json.dumps(
                {
                    "contract_id": "migrated-replay-evidence-v1",
                    "records": evidence_records,
                }
            )
        )
        evidence.chmod(0o600)
        games_csv = root / "games.csv"
        with games_csv.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        games_csv.chmod(0o600)
        output = root / "index"
        with mock.patch(
            "tools.ai.neural_search.elo_gap_policy.bga_canonical.engine_seat_map",
            return_value={1: 0, 2: 1},
        ):
            manifest = build_elo_gap_index(
                outcome=_FakeOutcome(),
                evidence_path=evidence,
                games_csv_path=games_csv,
                capture_root=capture_root,
                output=output,
                strict=False,
            )
        return output, manifest

    def test_sidecar_maps_private_source_ids_without_storing_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, manifest = self._build_index(temporary)
            mapped = MappedEloGapIndex(
                output, expected_outcome_sha256="outcome-test", verify_hashes=True
            )
            self.assertEqual(mapped.gap("game-update"), 222.0)
            self.assertTrue(manifest["privacy"]["source_player_id_stored"] is False)
            self.assertTrue(manifest["privacy"]["absolute_elo_stored"] is False)
            self.assertEqual((output / "manifest.json").stat().st_mode & 0o777, 0o600)
            self.assertEqual((output / "elo_gap_seat0.f64").stat().st_mode & 0o777, 0o600)
            self.assertEqual(
                manifest["manifest_sha256"],
                semantic_sha256(
                    {key: value for key, value in manifest.items() if key != "manifest_sha256"}
                ),
            )

    def test_two_sidecar_builds_are_byte_identical(self):
        with (
            tempfile.TemporaryDirectory() as first_root,
            tempfile.TemporaryDirectory() as second_root,
        ):
            first, first_manifest = self._build_index(first_root)
            second, second_manifest = self._build_index(second_root)
            self.assertEqual(first_manifest, second_manifest)
            self.assertEqual(
                (first / "elo_gap_seat0.f64").read_bytes(),
                (second / "elo_gap_seat0.f64").read_bytes(),
            )

    def test_skill_advantage_uses_update_macro_rms_for_all_partitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, _ = self._build_index(temporary)
            mapped = MappedEloGapIndex(
                output, expected_outcome_sha256="outcome-test", verify_hashes=True
            )
            fold = trajectory_fold("group-update")
            groups = tuple(int(index == fold) for index in range(5))
            with (
                mock.patch.dict(
                    "tools.ai.neural_search.trajectory_td_policy.PARTITION_COUNTS",
                    {
                        name: {"groups": 1, "games": 1, "samples": 1}
                        for name in ("update", "control", "audit")
                    },
                ),
                mock.patch.dict(
                    "tools.ai.neural_search.trajectory_td_policy.PARTITION_DIAGNOSTICS",
                    {
                        name: {
                            "mixed_winner_groups": 0,
                            "nonzero_fraction": 0.0,
                            "residual_rms": 0.0,
                        }
                        for name in ("update", "control", "audit")
                    },
                ),
                mock.patch.dict(
                    "tools.ai.neural_search.trajectory_td_policy.FOLD_COUNTS",
                    {"groups": groups, "games": groups, "rows": groups},
                ),
            ):
                partitions, rms = build_skill_partitions(_FakeOutcome(), mapped)
            self.assertAlmostEqual(rms, 222.0 / 400.0)
            self.assertAlmostEqual(float(partitions["update"].skill[0]), 1.0)
            self.assertGreater(float(partitions["control"].skill[0]), 1.0)
            self.assertLess(float(partitions["audit"].skill[0]), -1.0)
            self.assertTrue(
                all(np.max(np.abs(value.skill)) <= 2.0 for value in partitions.values())
            )

    def test_development_gates_include_skill_outcome_and_privacy(self):
        control = _metric()
        audit = _metric()
        gates = elo_development_gates(
            control,
            audit,
            value_frozen=True,
            parent_unchanged=True,
            sidecar_valid=True,
        )
        self.assertTrue(gates["passed"])
        audit["outcome"]["macro"]["outcome_gain"] = -0.001
        failed = elo_development_gates(
            control,
            audit,
            value_frozen=True,
            parent_unchanged=True,
            sidecar_valid=True,
        )
        self.assertFalse(failed["partition_outcome_protection"])
        self.assertFalse(failed["passed"])

    def test_endpoint_selection_uses_frozen_skill_then_outcome_order(self):
        endpoints = [
            {
                "updates": 8,
                "control": _metric(skill=0.0012, outcome=0.0001),
                "audit": _metric(skill=0.0008, outcome=0.0001),
                "gates": {"passed": True},
            },
            {
                "updates": 16,
                "control": _metric(skill=0.0009, outcome=0.0002),
                "audit": _metric(skill=0.0009, outcome=0.0002),
                "gates": {"passed": True},
            },
        ]
        self.assertEqual(select_elo_endpoint(endpoints)["updates"], 16)
        endpoints[1]["gates"]["passed"] = False
        self.assertEqual(select_elo_endpoint(endpoints)["updates"], 8)
        endpoints[0]["gates"]["passed"] = False
        self.assertIsNone(select_elo_endpoint(endpoints))


if __name__ == "__main__":
    unittest.main()
