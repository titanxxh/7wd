import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.ai.neural_search.demonstrations import (
    CORPUS_CONTRACT_ID,
    POLICY_FIELDS,
)
from tools.ai.neural_search.outcome_values import (
    AUDIT_CONTRACT_ID,
    BGA_SPLIT_CONTRACT_ID,
    CONTRACT_ID,
    EVIDENCE_CONTRACT_ID,
    MappedOutcomeValueIndex,
    OutcomeValueError,
    build_outcome_value_index,
    outcome_target,
)
from tools.ai.neural_search.split import semantic_sha256


def _private_json(path: Path, value, *, semantic_manifest=True):
    if semantic_manifest:
        value = dict(value)
        value["manifest_sha256"] = semantic_sha256(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return value


def _policy_row(game_id, decision_index, actor, age):
    row = {key: None for key in POLICY_FIELDS}
    row.update(
        {
            "game_id": game_id,
            "decision_index": decision_index,
            "actor": actor,
            "age": age,
        }
    )
    return row


class OutcomeValueTest(unittest.TestCase):
    def test_outcome_target_uses_actor_perspective(self):
        self.assertEqual(outcome_target(0, 0), 1)
        self.assertEqual(outcome_target(1, 0), -1)
        with self.assertRaises(OutcomeValueError):
            outcome_target(2, 0)

    def test_builds_separate_aligned_sidecar_and_maps_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture_root = root / "captures"
            audit_root = root / "audit"
            capture_root.mkdir(mode=0o700)
            audit_root.mkdir(mode=0o700)
            games = [
                ("game-a", "group-a", "update", 1, [(0, 0), (1, 3)]),
                ("game-b", "group-b", "control", 2, [(1, 1), (0, 2)]),
                ("game-c", "group-c", "audit", 1, [(1, 3), (0, 1)]),
            ]
            audit_descriptors = []
            evidence_records = []
            corpus_games = []
            row_start = 0
            for index, (game_id, group_id, _, winner_id, rows) in enumerate(games):
                policy_path = audit_root / "games" / f"{game_id}.jsonl"
                policy_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                policy_payload = "".join(
                    json.dumps(_policy_row(game_id, decision, actor, age), sort_keys=True)
                    + "\n"
                    for decision, (actor, age) in enumerate(rows)
                ).encode()
                policy_path.write_bytes(policy_payload)
                policy_path.chmod(0o600)
                capture = {
                    "result": {"victory": "civilian", "winner_id": winner_id},
                    "replay": {
                        "initial_states": {"1": {"startPlayerId": "1"}}
                    },
                }
                capture_payload = json.dumps(capture, sort_keys=True).encode()
                capture_name = f"{index + 1}.json"
                capture_path = capture_root / capture_name
                capture_path.write_bytes(capture_payload)
                capture_path.chmod(0o600)
                audit_descriptors.append(
                    {
                        "game_id": game_id,
                        "group_id": group_id,
                        "samples": len(rows),
                        "terminal": "civilian",
                        "dataset_file": f"games/{game_id}.jsonl",
                        "dataset_sha256": hashlib.sha256(policy_payload).hexdigest(),
                    }
                )
                evidence_records.append(
                    {
                        "game_id": game_id,
                        "group_id": group_id,
                        "relative_path": capture_name,
                        "size": len(capture_payload),
                        "file_sha256": hashlib.sha256(capture_payload).hexdigest(),
                        "semantic_sha256": semantic_sha256(capture),
                        "terminal": "civilian",
                    }
                )
                corpus_games.append(
                    {
                        "game_id": game_id,
                        "group_id": group_id,
                        "row_start": row_start,
                        "decisions": len(rows),
                    }
                )
                row_start += len(rows)

            audit = _private_json(
                audit_root / "manifest.json",
                {
                    "contract_id": AUDIT_CONTRACT_ID,
                    "dataset": {"games": audit_descriptors},
                },
            )
            evidence = _private_json(
                root / "evidence.json",
                {
                    "contract_id": EVIDENCE_CONTRACT_ID,
                    "capture_root": str(capture_root.resolve()),
                    "records": evidence_records,
                },
                semantic_manifest=False,
            )
            demonstration = _private_json(
                root / "demonstration.json",
                {
                    "contract_id": CORPUS_CONTRACT_ID,
                    "source": {"audit_manifest_sha256": audit["manifest_sha256"]},
                    "partition": {"groups": 3, "games": 3, "samples": 6},
                    "games": corpus_games,
                },
            )
            split = _private_json(
                root / "split.json",
                {
                    "contract_id": BGA_SPLIT_CONTRACT_ID,
                    "source_corpus_sha256": demonstration["manifest_sha256"],
                    "update": ["group-a"],
                    "control": ["group-b"],
                    "audit": ["group-c"],
                },
            )
            output = root / "outcome"
            with mock.patch(
                "tools.ai.neural_search.outcome_values.bga_canonical.engine_seat_map",
                return_value={1: 0, 2: 1},
            ):
                manifest = build_outcome_value_index(
                    audit_manifest_path=audit_root / "manifest.json",
                    evidence_manifest_path=root / "evidence.json",
                    demonstration_manifest_path=root / "demonstration.json",
                    bga_split_path=root / "split.json",
                    capture_root=capture_root,
                    output=output,
                    strict_frozen_counts=False,
                )
            self.assertEqual(manifest["contract_id"], CONTRACT_ID)
            self.assertEqual(manifest["counts"]["update"]["labels"], {
                "negative": 1,
                "positive": 1,
            })
            mapped = MappedOutcomeValueIndex(
                output,
                expected_demonstration_manifest_sha256=demonstration[
                    "manifest_sha256"
                ],
                verify_hashes=True,
            )
            references = mapped.sampler("control", stream="test").sample_batch(0, 8)
            batch = mapped.batch(references)
            row_batch = mapped.batch_rows([0, 5])
            self.assertTrue(np.all(np.isin(batch.target_return, (-1.0, 1.0))))
            self.assertTrue(np.all(np.isin(batch.actor, (0, 1))))
            self.assertTrue(np.all(np.isin(batch.age, (1, 2))))
            self.assertEqual(row_batch.actor.tolist(), [0, 0])
            self.assertEqual(row_batch.age.tolist(), [0, 1])
            self.assertEqual(os.stat(output / "target_return.i8").st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
