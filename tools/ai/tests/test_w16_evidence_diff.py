import re
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]


class W16EvidenceDiffTest(unittest.TestCase):
    def capture_boundary(self, adapter):
        return {
            "chance_cursor": adapter.chance_cursor,
            "state": adapter.canonical_state(),
            "legal_actions": sorted(adapter.legal_actions()),
            "observations": [adapter.observe(player) for player in range(2)],
        }

    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, f"{message} before {action}")
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, f"{message} after {action}")
        while php.canonical_state()["phase"] == "choose_payment_plan":
            payment = sorted(php.legal_actions())[0]
            self.assert_synced(php, cpp, f"{message} before {payment}")
            events = php.apply_action(payment)
            cpp.apply_action(payment, events)
            self.assert_synced(php, cpp, f"{message} after {payment}")

    def assert_rejected_atomically(self, php, cpp, action):
        php_before = self.capture_boundary(php)
        cpp_before = self.capture_boundary(cpp)
        php_error = php.reject_action(action)
        cpp_error = cpp.reject_action(action)
        self.assertEqual(php_error, cpp_error)
        self.assertEqual(self.capture_boundary(php), php_before)
        self.assertEqual(self.capture_boundary(cpp), cpp_before)
        self.assert_synced(php, cpp, f"after rejecting {action}")

    def start_pair(self, seed):
        php = PhpAdapter(ROOT).start_recording(seed)
        cpp = CppAdapter().start(php.chance_tape)
        self.assert_synced(php, cpp, f"seed={seed} bootstrap")
        return php, cpp

    def mythology_decks(self, state):
        decks = {mythology_type: [] for mythology_type in range(1, 6)}
        for material in state["materials"]:
            if (
                material["kind"] == "divinity"
                and material["id"] <= 15
                and material["zone"] == "deck"
            ):
                decks[(material["id"] - 1) // 3 + 1].append(material["id"])
        return decks

    def reach_w16_deck_choice(
        self,
        seed,
        *,
        wait_for_single=False,
        targets=False,
        preserve_divinity=None,
    ):
        php, cpp = self.start_pair(seed)
        built_targets = set()
        for step in range(100):
            state = php.canonical_state()
            if state["phase"] == "choose_divinity_deck":
                return php, cpp
            self.assertEqual(state["terminal"]["reason"], "ongoing")
            legal = sorted(php.legal_actions())
            if state["phase"] == "select_wonder":
                action = next(
                    (candidate for candidate in legal
                     if candidate == "select_wonder(wonderId=16)"),
                    legal[0],
                )
            elif state["phase"] == "player_turn":
                action = None
                wonder = next(
                    material for material in state["materials"]
                    if material["kind"] == "wonder" and material["id"] == 16
                )
                if targets and wonder["owner"] is not None and state["actor"] != wonder["owner"]:
                    for building_id in (15, 2):
                        candidate = f"construct_building(buildingId={building_id})"
                        if building_id not in built_targets and candidate in legal:
                            action = candidate
                            built_targets.add(building_id)
                            break
                construct = next(
                    (candidate for candidate in legal
                     if candidate.startswith("construct_wonder(")
                     and "wonderId=16" in candidate),
                    None,
                )
                counts = [len(cards) for cards in self.mythology_decks(state).values()]
                ready = (not wait_for_single or 1 in counts) and (
                    not targets or built_targets == {2, 15}
                )
                if action is None and construct is not None and ready:
                    action = construct
                if action is None:
                    action = next(
                        (candidate for candidate in legal
                         if candidate.startswith("discard_building(")),
                        legal[0],
                    )
            elif state["phase"] == "choose_and_place_divinity" and preserve_divinity:
                action = next(
                    (candidate for candidate in legal
                     if f"divinityId={preserve_divinity}," not in candidate),
                    legal[0],
                )
            else:
                action = legal[0]
            self.apply_synced(php, cpp, action, f"seed={seed} step={step}")
        php.close()
        self.fail(f"seed={seed} did not reach W16 deck choice")

    def choose_divinity(self, php, cpp, divinity_id):
        mythology_type = (divinity_id - 1) // 3 + 1
        deck_action = f"choose_divinity_deck(type={mythology_type})"
        self.assertIn(deck_action, php.legal_actions())
        self.apply_synced(php, cpp, deck_action, f"Divinity {divinity_id}")
        prefix = f"choose_divinity_from_deck(divinityId={divinity_id},"
        action = next(
            candidate for candidate in sorted(php.legal_actions())
            if candidate.startswith(prefix)
        )
        self.apply_synced(php, cpp, action, f"Divinity {divinity_id}")

    def test_w16_candidate_counts_order_and_gate_exclusion_match(self):
        for expected_count in (1, 2, 3):
            with self.subTest(candidate_count=expected_count):
                php, cpp = self.reach_w16_deck_choice(5, wait_for_single=True)
                try:
                    decks = self.mythology_decks(php.canonical_state())
                    mythology_type = next(
                        candidate for candidate, cards in decks.items()
                        if len(cards) == expected_count
                    )
                    if expected_count == 1:
                        self.assert_rejected_atomically(
                            php, cpp, "choose_divinity_deck(type=6)"
                        )
                    self.apply_synced(
                        php,
                        cpp,
                        f"choose_divinity_deck(type={mythology_type})",
                        f"candidate_count={expected_count}",
                    )
                    state = php.canonical_state()
                    candidates = [
                        material for material in state["materials"]
                        if material["kind"] == "divinity"
                        and material["zone"] == "selection"
                    ]
                    self.assertEqual(len(candidates), expected_count)
                    self.assertNotIn(16, [material["id"] for material in candidates])
                    self.assertEqual(
                        len(php.legal_actions()), {1: 1, 2: 2, 3: 6}[expected_count]
                    )
                    if expected_count == 3:
                        top_id = candidates[0]["id"]
                        self.assert_rejected_atomically(
                            php,
                            cpp,
                            "choose_divinity_from_deck("
                            f"divinityId=16,divinityIdToTop={top_id})",
                        )
                    action = sorted(php.legal_actions())[0]
                    match = re.fullmatch(
                        r"choose_divinity_from_deck\(divinityId=(\d+),"
                        r"divinityIdToTop=(\d+|_)\)",
                        action,
                    )
                    self.assertIsNotNone(match)
                    selected_id = int(match.group(1))
                    selected_ids = {material["id"] for material in candidates}
                    self.apply_synced(php, cpp, action)
                    if expected_count == 3:
                        top_id = int(match.group(2))
                        other_id = next(
                            material_id for material_id in selected_ids
                            if material_id not in {selected_id, top_id}
                        )
                        after = php.canonical_state()
                        top = next(
                            material for material in after["materials"]
                            if material["kind"] == "divinity"
                            and material["id"] == top_id
                        )
                        other = next(
                            material for material in after["materials"]
                            if material["kind"] == "divinity"
                            and material["id"] == other_id
                        )
                        self.assertGreater(top["position"], other["position"])
                finally:
                    php.close()

    def test_w16_enki_selected_unselected_and_reward_return_match(self):
        php, cpp = self.reach_w16_deck_choice(1, preserve_divinity=1)
        try:
            self.apply_synced(php, cpp, "choose_divinity_deck(type=1)")
            rewards = {
                material["id"] for material in php.canonical_state()["materials"]
                if material["kind"] == "progress_token"
                and material["zone"] == "selection"
            }
            self.assertEqual(len(rewards), 2)
            unselected = next(
                action for action in sorted(php.legal_actions())
                if action.startswith("choose_divinity_from_deck(divinityId=2,")
            )
            self.apply_synced(php, cpp, unselected)
            after = php.canonical_state()
            for reward_id in rewards:
                reward = next(
                    material for material in after["materials"]
                    if material["kind"] == "progress_token"
                    and material["id"] == reward_id
                )
                self.assertEqual(reward["zone"], "box")
        finally:
            php.close()

        php, cpp = self.reach_w16_deck_choice(1, preserve_divinity=1)
        try:
            self.apply_synced(php, cpp, "choose_divinity_deck(type=1)")
            rewards = {
                material["id"] for material in php.canonical_state()["materials"]
                if material["kind"] == "progress_token"
                and material["zone"] == "selection"
            }
            selected = next(
                action for action in sorted(php.legal_actions())
                if action.startswith("choose_divinity_from_deck(divinityId=1,")
            )
            self.apply_synced(php, cpp, selected)
            self.assertEqual(
                php.canonical_state()["phase"], "choose_enki_progress_token"
            )
            invalid_id = next(
                progress_id for progress_id in range(1, 16)
                if f"choose_enki_progress_token(progressTokenId={progress_id})"
                not in php.legal_actions()
            )
            self.assert_rejected_atomically(
                php,
                cpp,
                f"choose_enki_progress_token(progressTokenId={invalid_id})",
            )
            actor = php.canonical_state()["actor"]
            choice = sorted(php.legal_actions())[0]
            chosen_id = int(re.search(r"=(\d+)\)", choice).group(1))
            self.apply_synced(php, cpp, choice)
            after = php.canonical_state()
            chosen = next(
                material for material in after["materials"]
                if material["kind"] == "progress_token"
                and material["id"] == chosen_id
            )
            self.assertEqual(chosen["zone"], "player_area")
            self.assertEqual(chosen["owner"], actor)
            for reward_id in rewards - {chosen_id}:
                returned = next(
                    material for material in after["materials"]
                    if material["kind"] == "progress_token"
                    and material["id"] == reward_id
                )
                self.assertEqual(returned["zone"], "box")
        finally:
            php.close()

    def test_w16_all_mythology_divinity_nested_chains_match(self):
        expected_phases = (
            "choose_enki_progress_token",
            "player_turn",
            "place_snake_token",
            "player_turn",
            "take_building",
            "player_turn",
            "player_turn",
            "choose_discarded_building",
            "discard_age_card",
            "deconstruct_wonder",
            "construct_wonder_with_discarded_building",
            "take_unconstructed_wonder",
            "player_turn",
            "place_minerva_token",
            "discard_military_token",
        )
        for divinity_id in range(1, 16):
            with self.subTest(divinity_id=divinity_id):
                seed = 4 if divinity_id == 7 else 1
                php, cpp = self.reach_w16_deck_choice(
                    seed,
                    targets=divinity_id in {3, 5},
                    preserve_divinity=divinity_id,
                )
                try:
                    self.apply_synced(
                        php,
                        cpp,
                        f"choose_divinity_deck(type={(divinity_id - 1) // 3 + 1})",
                    )
                    before = php.canonical_state()
                    actor = before["actor"]
                    coins = before["players"][actor]["coins"]
                    offerings = [
                        material for material in before["materials"]
                        if material["kind"] == "offering_token"
                    ]
                    prefix = f"choose_divinity_from_deck(divinityId={divinity_id},"
                    action = next(
                        candidate for candidate in sorted(php.legal_actions())
                        if candidate.startswith(prefix)
                    )
                    self.apply_synced(php, cpp, action)
                    after = php.canonical_state()
                    self.assertEqual(after["phase"], expected_phases[divinity_id - 1])
                    if divinity_id == 14:
                        conflict = after["tracks"]["conflict_position"]
                        self.assertEqual(
                            php.legal_actions(),
                            {
                                f"place_minerva_token(position={position})"
                                for position in range(-9, 10)
                                if position != conflict
                            },
                        )
                        self.assert_rejected_atomically(
                            php, cpp, f"place_minerva_token(position={conflict})"
                        )
                    selected = next(
                        material for material in after["materials"]
                        if material["kind"] == "divinity"
                        and material["id"] == divinity_id
                    )
                    self.assertEqual(selected["owner"], actor)
                    self.assertEqual(
                        after["players"][actor]["coins"],
                        coins + (12 if divinity_id == 6 else 0),
                    )
                    self.assertEqual(
                        [material for material in after["materials"]
                         if material["kind"] == "offering_token"],
                        offerings,
                    )
                    for nested_step in range(40):
                        phase = php.canonical_state()["phase"]
                        if phase == "player_turn" or php.canonical_state()["terminal"]["reason"] != "ongoing":
                            break
                        nested = sorted(php.legal_actions())[0]
                        self.apply_synced(
                            php,
                            cpp,
                            nested,
                            f"Divinity {divinity_id} nested step {nested_step}",
                        )
                    else:
                        self.fail(f"Divinity {divinity_id} nested chain did not settle")
                finally:
                    php.close()

    def test_w16_all_empty_decks_are_unreachable_under_material_budget(self):
        php, cpp = self.start_pair(1)
        try:
            state = php.canonical_state()
            mythology_cards = [
                material for material in state["materials"]
                if material["kind"] == "divinity" and material["id"] <= 15
            ]
            board_tokens = [
                material for material in state["materials"]
                if material["kind"] == "mythology_token"
                and material["zone"] == "board"
            ]
            gates = [
                material for material in state["materials"]
                if material["kind"] == "divinity" and material["id"] == 16
            ]
            self.assertEqual(len(mythology_cards), 15)
            self.assertEqual(len(board_tokens), 5)
            self.assertEqual(len(gates), 1)
            self.assertEqual(
                len(mythology_cards) - len(board_tokens) - len(gates), 9
            )

            mythology_source = (ROOT / "modules/php/MythologyToken.php").read_text()
            placement_source = (ROOT / "modules/php/Divinity.php").read_text()
            gate_source = (
                ROOT / "modules/php/States/ChooseDivinityFromTopCardsTrait.php"
            ).read_text()
            self.assertIn("public function take($player, $building)", mythology_source)
            self.assertIn("public function place($space)", placement_source)
            self.assertIn(
                "public function preEnterStateChooseDivinityFromTopCards()",
                gate_source,
            )
            self.assertIn(
                "public function actionChooseDivinityFromTopCards($divinityId)",
                gate_source,
            )
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
