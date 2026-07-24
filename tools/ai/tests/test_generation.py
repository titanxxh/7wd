import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
EXPORTER = ROOT / "tools/ai/export_material.php"
GENERATOR = ROOT / "tools/ai/generate.py"
SCHEMA = ROOT / "tools/ai/action_schema.json"
WONDER_CONTRACTS = ROOT / "tools/ai/wonder_contracts.json"
EVIDENCE_FIELDS = ("rule_sources", "php_tests", "cpp_tests", "diff_tests")

EXPECTED_COUNTS = {
    "wonders": 16,
    "buildings": 91,
    "progress_tokens": 15,
    "divinities": 16,
    "conspiracies": 16,
    "decrees": 16,
    "mythology_tokens": 10,
    "offering_tokens": 3,
}
EXPECTED_CATEGORY_HASHES = {
    "wonders": "1802eef8041bf42a9c01ce1fde78c116e31ff67b4034c84d91ed2186fb441ca5",
    "buildings": "5ceb5364fa0ab5e6bfa4213c9011d2a080432b86807a88094138239fde0d376e",
    "progress_tokens": "9d36554577a1508078548ea8ba006fc5d5ff57f3417611e11fed427a0ea5fc57",
    "divinities": "19126f2601afad6b595ddea8b8d047e5fff92908315d18873881b5886c39f0fb",
    "conspiracies": "6a8d4bc10f0b79f19850521d4217840d322e2c2a57930a6aa1bafe2da5500043",
    "decrees": "cd3382da54dded09b896ebb9f827b90749534288273cb194bd1ac5f6ce2f2c14",
    "mythology_tokens": "b619acac69c581509be1fa4554ef8265d387408a3938f2df45fdf9a78fe0f215",
    "offering_tokens": "a07f297e0704e31e22ffd711c4a8790f91815318196495ebb3d015d39211379f",
}
EXPECTED_MATERIAL_HASH = "dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d"
EXPECTED_ACTION_HASH = "2694baad8e30578ec9bdeb834893d0ea9782eeb771f4f32a2e4ca25bc6e75398"
EXPECTED_WONDER_CONTRACT_HASH = "ad0ef371db4bbcee70a366bca22f68a767c439ffa9835ecbd8f5ef1d8bb08a52"
COMMON_FIELDS = {
    "id",
    "cost",
    "resourceChoice",
    "military",
    "victoryPoints",
    "coins",
    "scientificSymbol",
}
EXPECTED_FIELDS = {
    "wonders": COMMON_FIELDS
    | {
        "extraTurn",
        "opponentCoinLoss",
        "discardOpponentBuilding",
        "progressTokenFromBox",
    },
    "buildings": COMMON_FIELDS
    | {
        "age",
        "type",
        "subType",
        "resources",
        "fixedPriceResources",
        "linkedBuilding",
        "coinsPerBuildingOfType",
        "coinsPerWonder",
        "guildRewardWonders",
        "guildRewardCoinTriplets",
        "guildRewardBuildingTypes",
        "senateSection",
    },
    "progress_tokens": COMMON_FIELDS,
    "divinities": COMMON_FIELDS | {"type"},
    "conspiracies": COMMON_FIELDS,
    "decrees": COMMON_FIELDS,
    "mythology_tokens": COMMON_FIELDS | {"type"},
    "offering_tokens": COMMON_FIELDS | {"discount"},
}


def canonical_hash(value):
    encoded = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class GenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            ["php", str(EXPORTER)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        cls.export = json.loads(result.stdout)

    def test_material_snapshot(self):
        categories = self.export["categories"]
        self.assertEqual(
            {name: len(items) for name, items in categories.items()},
            EXPECTED_COUNTS,
        )
        self.assertEqual(sum(EXPECTED_COUNTS.values()), 183)

        for category, expected_count in EXPECTED_COUNTS.items():
            items = categories[category]
            self.assertEqual([item["id"] for item in items], list(range(1, expected_count + 1)))
            self.assertEqual(
                {frozenset(item) for item in items},
                {frozenset(EXPECTED_FIELDS[category])},
            )
            self.assertEqual(
                self.export["category_sha256"][category],
                canonical_hash(items),
            )
            self.assertEqual(
                self.export["category_sha256"][category],
                EXPECTED_CATEGORY_HASHES[category],
            )

        self.assertEqual(self.export["material_sha256"], canonical_hash(categories))
        self.assertEqual(self.export["material_sha256"], EXPECTED_MATERIAL_HASH)
        self.assertRegex(self.export["material_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("modules/php/Material.php", self.export["source_sha256"])
        for digest in self.export["source_sha256"].values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_unknown_public_field_is_rejected(self):
        probe = (
            f'require {json.dumps(str(EXPORTER))}; '
            "$item=(object)['id'=>1,'unexpected'=>2]; "
            "try { \\SwdAi\\select_rule_fields($item,['id'],[]); exit(2); } "
            "catch (UnexpectedValueException $error) { echo $error->getMessage(); }"
        )
        result = subprocess.run(
            ["php", "-r", probe],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unexpected", result.stdout)

    def test_excluded_runtime_fields_must_be_null(self):
        for field in ("chain", "neptuneMilitaryTokenNumber"):
            with self.subTest(field=field):
                probe = (
                    f'require {json.dumps(str(EXPORTER))}; '
                    f"$item=(object)['{field}'=>1]; "
                    f"try {{ \\SwdAi\\assert_null_fields($item,['{field}']); exit(2); }} "
                    "catch (UnexpectedValueException $error) { echo $error->getMessage(); }"
                )
                result = subprocess.run(
                    ["php", "-r", probe],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(field, result.stdout)

    def test_controller_schema_bijection_and_registry_size(self):
        schema = json.loads(SCHEMA.read_text())
        controller_source = (ROOT / "sevenwondersduel.action.php").read_text()
        controllers = re.findall(r"public function (action\w+)\(\)", controller_source)
        controllers.remove("actionAdminFunction")
        self.assertEqual(
            [family["controller"] for family in schema["families"]],
            controllers,
        )
        self.assertEqual(len(controllers), 41)

        result = subprocess.run(
            [sys.executable, str(GENERATOR), "--summary"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        summary = json.loads(result.stdout)
        self.assertEqual(summary["action_family_count"], 41)
        self.assertEqual(summary["action_count"], 4506)
        self.assertEqual(summary["material_count"], 183)
        self.assertEqual(summary["action_sha256"], EXPECTED_ACTION_HASH)
        self.assertEqual(summary["material_sha256"], EXPECTED_MATERIAL_HASH)
        self.assertEqual(
            summary["wonder_contract_sha256"], EXPECTED_WONDER_CONTRACT_HASH
        )
        self.assertRegex(summary["action_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(summary["material_sha256"], r"^[0-9a-f]{64}$")
        manifest = json.loads((ROOT / "cpp/generated/schema_manifest.json").read_text())
        self.assertEqual(manifest, summary)

    def test_generated_files_are_current(self):
        subprocess.run(
            [sys.executable, str(GENERATOR), "--check"],
            cwd=ROOT,
            check=True,
        )

    def test_wonder_contract_coverage_is_branch_complete(self):
        result = subprocess.run(
            [sys.executable, str(GENERATOR), "--summary"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        summary = json.loads(result.stdout)
        manifest = json.loads(WONDER_CONTRACTS.read_text())
        self.assertIn("wonder_contract_coverage", summary)

        def coverage(entries):
            branches = [branch for entry in entries for branch in entry["branches"]]
            return {
                "complete_contracts": sum(
                    all(all(branch[field] for field in EVIDENCE_FIELDS) for branch in entry["branches"])
                    for entry in entries
                ),
                "total_contracts": len(entries),
                "complete_branches": sum(
                    all(branch[field] for field in EVIDENCE_FIELDS) for branch in branches
                ),
                "total_branches": len(branches),
            }

        self.assertEqual(
            summary["wonder_contract_coverage"],
            {
                "wonders": coverage(manifest["contracts"]),
                "cross_contracts": coverage(manifest["cross_contracts"]),
            },
        )
        self.assertEqual(
            summary["wonder_contract_coverage"],
            {
                "wonders": {
                    "complete_contracts": 16,
                    "total_contracts": 16,
                    "complete_branches": 83,
                    "total_branches": 83,
                },
                "cross_contracts": {
                    "complete_contracts": 10,
                    "total_contracts": 10,
                    "complete_branches": 26,
                    "total_branches": 26,
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
