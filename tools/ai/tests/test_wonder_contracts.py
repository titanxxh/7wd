import hashlib
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = ROOT / "tools/ai/wonder_contracts.json"
EXPECTED_HASH = "ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52"
EVIDENCE_FIELDS = ("rule_sources", "php_tests", "cpp_tests", "diff_tests")
REQUIRED_BRANCHES = {
    "W01": [
        "payment_trade",
        "sacrifice_location",
        "score",
        "no_extra_state",
        "removal_rebuild_score",
    ],
    "W02": [
        "directions",
        "military_interruptions",
        "immediate_victory",
        "strategy_exclusion",
        "removal_no_reverse",
    ],
    "W03": ["raw_choice", "excluded_resources_self", "construction_lifecycle"],
    "W04": [
        "payment_before_coins",
        "extra_turn",
        "age_end",
        "theology",
        "removal_coins",
    ],
    "W05": ["empty_discard", "legal_candidates", "invalid_candidate", "nested_effects"],
    "W06": [
        "chance_tape",
        "private_candidates",
        "invalid_candidate",
        "nested_effect",
        "small_box",
    ],
    "W07": [
        "manufactured_choice",
        "excluded_resources_self",
        "removal",
        "theology",
        "age_end",
    ],
    "W08": ["rewards_extra_turn", "age_end_theology", "removal_rebuild"],
    "W09": [
        "legal_target",
        "invalid_targets",
        "no_target",
        "effect_order",
        "immediate_victory",
    ],
    "W10": ["score_extra_turn", "theology", "age_end", "removal_rebuild"],
    "W11": ["treasury_bounds", "astarte", "bank_and_reward", "theology_age_end"],
    "W12": [
        "legal_target",
        "invalid_targets",
        "no_target",
        "effect_order",
        "immediate_victory",
    ],
    "W13": [
        "selection_construction_segments",
        "selection_acquisition_modes",
        "invalid_selection_candidate",
        "selection_visibility",
        "resume_draft",
        "construction_options",
        "prepared_then_unprepared",
        "usefulness_adjudication",
    ],
    "W14": [
        "optional_place_move",
        "selection_construction_segments",
        "chamber_bounds",
        "empty_reserve",
        "place_then_move",
        "strict_order",
        "control_decree_victory",
        "shared_skip_action",
    ],
    "W15": [
        "space_costs",
        "discount_stack",
        "zero_floor",
        "ownership_lifecycle",
        "removal",
    ],
    "W16": [
        "public_candidates",
        "candidate_counts_order",
        "invalid_candidates",
        "free_no_offering",
        "nested_divinities",
        "gate_excluded",
        "enki",
        "php_visibility",
        "empty_deck",
    ],
    "W-SEVENTH": ["box_eighth_before_nested"],
    "W-THEOLOGY": ["grants_non_extra", "no_double_extra"],
    "W-AGE-END": ["private_choice", "conspiracy", "divinity", "senate"],
    "W-DECREE-14": ["ages_and_controller", "free_and_terminal"],
    "W-IMMEDIATE-VICTORY": ["military", "scientific", "political"],
    "W-REMOVAL": ["anubis", "sabotage", "eighth_not_restored"],
    "W-SACRIFICE": ["foundation_reveal_atomic"],
    "W-DRAFT": ["snake_auto_last", "curia_resume", "knossos_resume"],
    "W-PAYMENT-ENTRY": ["normal", "architecture", "economy", "decree8", "isis"],
    "W-TRANSFER": ["ra", "extortion"],
}


class WonderContractsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text())

    def iter_entries(self):
        return [*self.manifest["contracts"], *self.manifest["cross_contracts"]]

    def iter_branches(self):
        for entry in self.iter_entries():
            for branch in entry["branches"]:
                yield entry["id"], branch

    def test_manifest_shape_is_complete(self):
        contracts = self.manifest["contracts"]
        self.assertEqual(self.manifest["version"], 2)
        for field in EVIDENCE_FIELDS:
            self.assertIsInstance(self.manifest["evidence"][field], dict)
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
        for entry in self.iter_entries():
            with self.subTest(contract=entry["id"]):
                self.assertEqual(
                    [branch["id"] for branch in entry["branches"]],
                    REQUIRED_BRANCHES[entry["id"]],
                )
                for branch in entry["branches"]:
                    self.assertIsInstance(branch["requirement"], str)
                    self.assertTrue(branch["requirement"])
        self.assertEqual(sum(len(REQUIRED_BRANCHES[id]) for id in REQUIRED_BRANCHES if id[1].isdigit()), 83)
        self.assertEqual(sum(len(REQUIRED_BRANCHES[id]) for id in REQUIRED_BRANCHES if not id[1].isdigit()), 26)

    def test_every_wonder_has_a_fixed_seed(self):
        for entry in self.manifest["contracts"]:
            with self.subTest(contract=entry["id"]):
                self.assertIsInstance(entry["seed"], int)
                self.assertGreater(entry["seed"], 0)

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

    def test_every_evidence_symbol_exists_and_is_executed(self):
        if self.manifest["version"] != 2:
            self.skipTest("branch evidence requires manifest version 2")
        for contract_id, branch in self.iter_branches():
            for field in EVIDENCE_FIELDS:
                for evidence_id in branch[field]:
                    relative_path, symbol = self.manifest["evidence"][field][evidence_id]
                    with self.subTest(
                        contract=contract_id,
                        branch=branch["id"],
                        field=field,
                        evidence=evidence_id,
                        path=relative_path,
                        symbol=symbol,
                    ):
                        source = (ROOT / relative_path).read_text()
                        if field == "rule_sources":
                            self.assertRegex(source, rf"\bfunction\s+{re.escape(symbol)}\s*\(")
                        elif field == "php_tests":
                            self.assertRegex(
                                source,
                                rf"\btest\(\s*(['\"]){re.escape(symbol)}\1\s*,",
                            )
                        elif field == "cpp_tests":
                            self.assertRegex(source, rf"\bvoid\s+{re.escape(symbol)}\s*\(")
                            self.assertGreaterEqual(
                                len(re.findall(rf"\b{re.escape(symbol)}\s*\(", source)),
                                2,
                            )
                        else:
                            self.assertRegex(source, rf"\bdef\s+{re.escape(symbol)}\s*\(self\):")

    def test_every_required_branch_has_four_way_evidence(self):
        if self.manifest["version"] != 2:
            self.skipTest("branch evidence requires manifest version 2")
        missing = [
            f"{contract_id}/{branch['id']}:{field}"
            for contract_id, branch in self.iter_branches()
            for field in EVIDENCE_FIELDS
            if not branch[field]
        ]
        if missing:
            self.fail(
                f"missing branch evidence ({len(missing)} fields):\n"
                + "\n".join(missing)
            )

    def test_canonical_manifest_hash_is_locked(self):
        payload = json.dumps(
            self.manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), EXPECTED_HASH)


if __name__ == "__main__":
    unittest.main()
