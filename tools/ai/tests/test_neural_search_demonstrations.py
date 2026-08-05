import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.demonstrations import (
    AUDIT_CONTRACT_ID,
    MappedDemonstrationCorpus,
    build_training_corpus,
)
from tools.ai.neural_search.split import RUN_SEED, SPLIT_CONTRACT_ID, semantic_sha256


def write_private_json(path, value):
    value["manifest_sha256"] = semantic_sha256(value)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    path.chmod(0o600)


def write_game(path, game_id, decisions):
    digest = hashlib.sha256()
    with path.open("wb") as target:
        for index in range(decisions):
            row = {
                "game_id": game_id,
                "decision_index": index * 2,
                "information_state": [index - 1] * 18134,
                "legal_action_ids": [3, 11, 4505],
                "expert_action_id": (3, 11, 4505)[index % 3],
                "actor": index % 2,
                "phase": 6,
                "age": 1,
                "action_family": "actionConstructBuilding",
            }
            line = (json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode()
            target.write(line)
            digest.update(line)
    path.chmod(0o600)
    return digest.hexdigest(), path.stat().st_size


class DemonstrationCorpusTest(unittest.TestCase):
    def test_builds_and_maps_only_training_games(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit_root = root / "audit"
            games_root = audit_root / "games"
            games_root.mkdir(parents=True)
            games_root.chmod(0o700)
            train_hash, train_bytes = write_game(games_root / "train.jsonl", "train", 3)
            heldout_hash, heldout_bytes = write_game(
                games_root / "heldout.jsonl", "heldout", 2
            )
            audit = {
                "contract_id": AUDIT_CONTRACT_ID,
                "dataset": {
                    "dataset_sha256": "2" * 64,
                    "games": [
                        {
                            "game_id": "train",
                            "group_id": "train-group",
                            "dataset_file": "games/train.jsonl",
                            "dataset_sha256": train_hash,
                            "dataset_bytes": train_bytes,
                            "samples": 3,
                        },
                        {
                            "game_id": "heldout",
                            "group_id": "heldout-group",
                            "dataset_file": "games/heldout.jsonl",
                            "dataset_sha256": heldout_hash,
                            "dataset_bytes": heldout_bytes,
                            "samples": 2,
                        },
                    ],
                },
            }
            write_private_json(audit_root / "manifest.json", audit)
            split = {
                "contract_id": SPLIT_CONTRACT_ID,
                "run_seed": RUN_SEED,
                "source": {
                    "audit_manifest_sha256": audit["manifest_sha256"],
                    "dataset_sha256": "2" * 64,
                },
                "train": {
                    "groups": 1,
                    "games": 1,
                    "samples": 3,
                    "group_ids": ["train-group"],
                    "game_ids": ["train"],
                },
                "recovery_supervised_heldout": {
                    "groups": 1,
                    "games": 1,
                    "samples": 2,
                    "group_ids": ["heldout-group"],
                    "game_ids": ["heldout"],
                },
            }
            split_path = root / "split.json"
            write_private_json(split_path, split)
            heldout_path = games_root / "heldout.jsonl"
            heldout_path.chmod(0)
            output = root / "index"

            manifest = build_training_corpus(
                audit_manifest_path=audit_root / "manifest.json",
                split_manifest_path=split_path,
                output=output,
                strict_frozen_counts=False,
            )
            corpus = MappedDemonstrationCorpus(output, verify_hashes=True)
            references = corpus.sampler().sample_batch(0, 8)
            batch = corpus.batch(references)
            observation_prefix = corpus.information_rows([0, 2], width=4)

            self.assertEqual(manifest["partition"]["samples"], 3)
            self.assertFalse(manifest["partition"]["heldout_sample_payloads_opened"])
            self.assertEqual(batch.information_state.shape, (8, 18134))
            self.assertEqual(batch.legal_mask.shape, (8, 4512))
            self.assertTrue(batch.legal_mask.all(axis=0)[[3, 11, 4505]].all())
            self.assertEqual(observation_prefix.shape, (2, 4))
            self.assertEqual(observation_prefix[:, 0].tolist(), [-1.0, 1.0])
            heldout_path.chmod(0o600)


if __name__ == "__main__":
    unittest.main()
