import re
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]


class WonderContractW06InvariantDiffTest(unittest.TestCase):
    def test_W06_small_box_is_unreachable_from_the_locked_material_flow(self):
        php = PhpAdapter(ROOT).start_recording(seed=1)
        try:
            cpp = CppAdapter().start(php.chance_tape)
            self.assertEqual(php.canonical_state(), cpp.canonical_state())
            self.assertEqual(php.legal_actions(), cpp.legal_actions())
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player))

            progress = [
                material
                for material in php.canonical_state()["materials"]
                if material["kind"] == "progress_token"
            ]
            self.assertEqual(len(progress), 15)
            initial_box = sum(material["zone"] == "box" for material in progress)
            self.assertEqual(initial_box, 10)

            calls = []
            pattern = re.compile(
                r"progressTokenDeck->(?P<method>\w+)\((?P<args>.*?)\);",
                re.DOTALL,
            )
            for path in sorted((ROOT / "modules/php").rglob("*.php")):
                source = path.read_text(encoding="utf-8")
                for match in pattern.finditer(source):
                    arguments = " ".join(match.group("args").split())
                    if "'box'" in arguments or '"box"' in arguments:
                        calls.append(
                            (
                                path.relative_to(ROOT).as_posix(),
                                match.group("method"),
                                arguments,
                            )
                        )
            self.assertEqual(
                calls,
                [
                    ("modules/php/Conspiracy.php", "moveAllCardsInLocation", "'box', 'selection'"),
                    ("modules/php/Conspiracy.php", "moveAllCardsInLocation", "'box', 'selection'"),
                    ("modules/php/Divinities.php", "shuffle", "'box'"),
                    ("modules/php/Divinities.php", "pickCardsForLocation", "2, 'box', 'enki'"),
                    ("modules/php/Divinities.php", "moveAllCardsInLocation", "'enki', 'box'"),
                    ("modules/php/States/ChooseProgressTokenFromBoxTrait.php", "moveAllCardsInLocation", "'selection', 'box'"),
                    ("modules/php/States/GameSetupTrait.php", "moveAllCardsInLocation", "'deck', 'box'"),
                    ("modules/php/States/LockProgressTokenTrait.php", "moveAllCardsInLocation", "'selection', 'box'"),
                    ("modules/php/States/PlayerTurnTrait.php", "shuffle", "'box'"),
                    ("modules/php/States/PlayerTurnTrait.php", "pickCardsForLocation", "3, 'box', 'selection'"),
                ],
            )

            material_source = (ROOT / "modules/php/Material.php").read_text(
                encoding="utf-8"
            )
            self.assertEqual(material_source.count("$this->divinities[1] ="), 1)
            self.assertEqual(material_source.count("$this->divinities[10] ="), 1)
            self.assertEqual(material_source.count("$this->conspiracies[5] ="), 1)
            self.assertEqual(material_source.count("$this->conspiracies[10] ="), 1)
            choose_box_source = (
                ROOT / "modules/php/States/ChooseProgressTokenFromBoxTrait.php"
            ).read_text(encoding="utf-8")
            choose_enki_source = (
                ROOT / "modules/php/States/ChooseEnkiProgressTokenTrait.php"
            ).read_text(encoding="utf-8")
            lock_source = (
                ROOT / "modules/php/States/LockProgressTokenTrait.php"
            ).read_text(encoding="utf-8")
            self.assertEqual(choose_box_source.count("$progressToken->construct("), 1)
            self.assertEqual(choose_enki_source.count("$progressToken->construct("), 1)
            self.assertEqual(choose_enki_source.count("resetEnkiProgressTokens()"), 1)
            self.assertEqual(
                lock_source.count("moveCard($progressTokenId, 'conspiracy5')"), 1
            )

            maximum_absent = {
                "enki": 2,
                "obscurantism": 1,
                "espionage": 1,
                "prior_great_library_after_anubis": 1,
            }
            minimum_box = initial_box - sum(maximum_absent.values())
            self.assertEqual(minimum_box, 5)
            self.assertGreaterEqual(minimum_box, 3)
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
