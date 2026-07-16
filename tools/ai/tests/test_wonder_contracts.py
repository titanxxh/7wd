import hashlib
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = ROOT / "tools/ai/wonder_contracts.json"
EXPECTED_HASH = "f3f9226a2972e36c1b6f71d7441b3b2830615ed19a6800a2d1c76b22baa7e024"


class WonderContractsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text())
        cls.rule_diff_source = (ROOT / "tools/ai/tests/test_rule_diff.py").read_text()

    def test_manifest_shape_is_complete(self):
        contracts = self.manifest["contracts"]
        self.assertEqual(self.manifest["version"], 1)
        self.assertEqual([entry["id"] for entry in contracts], [f"W{id:02d}" for id in range(1, 17)])
        self.assertEqual([entry["wonder_id"] for entry in contracts], list(range(1, 17)))
        self.assertEqual(
            [entry["id"] for entry in self.manifest["cross_contracts"]],
            [
                "W-SEVENTH",
                "W-THEOLOGY",
                "W-AGE-END",
                "W-DECREE-14",
                "W-IMMEDIATE-VICTORY",
                "W-REMOVAL",
                "W-SACRIFICE",
                "W-DRAFT",
                "W-PAYMENT-ENTRY",
                "W-TRANSFER",
            ],
        )

    def test_every_wonder_has_a_fixed_seed_and_diff_test(self):
        for entry in self.manifest["contracts"]:
            with self.subTest(contract=entry["id"]):
                self.assertIsInstance(entry["seed"], int)
                self.assertGreater(entry["seed"], 0)
                self.assertRegex(
                    self.rule_diff_source,
                    rf"def {re.escape(entry['diff_test'])}\(self\):",
                )

    def test_every_wonder_locks_its_printed_effects(self):
        expected = [
            (9, 0, 0, False),
            (3, 0, 2, False),
            (4, 0, 0, False),
            (0, 12, 0, True),
            (2, 0, 0, False),
            (4, 0, 0, False),
            (2, 0, 0, True),
            (3, 6, 0, True),
            (3, 0, 1, False),
            (6, 0, 0, True),
            (3, 3, 0, True),
            (3, 0, 1, False),
            (0, 6, 0, True),
            (3, 0, 0, False),
            (0, 0, 0, True),
            (2, 0, 0, False),
        ]
        actual = [
            (
                entry["victory_points"],
                entry["coin_reward"],
                entry["military"],
                entry["extra_turn"],
            )
            for entry in self.manifest["contracts"]
        ]
        self.assertEqual(actual, expected)
        self.assertTrue(all(entry["special"] for entry in self.manifest["contracts"]))

    def test_every_cpp_evidence_symbol_exists_and_is_executed(self):
        evidence = []
        for entry in self.manifest["contracts"]:
            evidence.extend((entry["cpp_file"], symbol) for symbol in entry["cpp_tests"])
        for entry in self.manifest["cross_contracts"]:
            evidence.extend(entry["evidence"])
        for relative_path, symbol in evidence:
            with self.subTest(path=relative_path, symbol=symbol):
                source = (ROOT / relative_path).read_text()
                self.assertRegex(source, rf"\bvoid\s+{re.escape(symbol)}\s*\(")
                self.assertGreaterEqual(len(re.findall(rf"\b{re.escape(symbol)}\s*\(", source)), 2)

    def test_canonical_manifest_hash_is_locked(self):
        payload = json.dumps(self.manifest, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), EXPECTED_HASH)


if __name__ == "__main__":
    unittest.main()
