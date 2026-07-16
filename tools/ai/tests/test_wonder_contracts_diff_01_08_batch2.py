import json
import subprocess
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter
from tools.ai.run_rule_diff import record_trace


ROOT = Path(__file__).resolve().parents[3]


def material(state, kind, material_id):
    return next(
        item
        for item in state["materials"]
        if item["kind"] == kind and item["id"] == material_id
    )


class WonderContractsDiff0108Batch2Test(unittest.TestCase):
    lifecycle_cache = {}

    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, message)
        while php.canonical_state()["phase"] == "choose_payment_plan":
            payment = sorted(php.legal_actions())[0]
            events = php.apply_action(payment)
            cpp.apply_action(payment, events)
            self.assert_synced(php, cpp, message)

    def start_pair(self, seed):
        php = PhpAdapter(ROOT).start_recording(seed)
        return php, CppAdapter().start(php.chance_tape)

    def wonder_trace(self, wonder_id, seed):
        result = subprocess.run(
            ["node", "tools/ai/wonder_trace.mjs", str(wonder_id), str(seed)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(result.stdout)

    def replay_entry(self, php, cpp, entry):
        action = php.canonical_action(entry["action"], entry["data"])
        self.apply_synced(
            php,
            cpp,
            action,
            f"state={entry['state']} action={entry['action']}",
        )
        return action

    def replay_wonder_prefix(self, php, cpp, wonder_id, seed, stop_phase=None):
        transition = None
        for entry in self.wonder_trace(wonder_id, seed)["history"]:
            if stop_phase is not None and php.canonical_state()["phase"] == stop_phase:
                break
            before = php.canonical_state()
            action = self.replay_entry(php, cpp, entry)
            after = php.canonical_state()
            if action.startswith("construct_wonder(") and action.endswith(
                f"wonderId={wonder_id})"
            ):
                transition = (action, before, after)
        return transition

    def assert_atomic_rejection(self, php, cpp, action, expected="illegal_action"):
        self.assert_synced(php, cpp)
        php_state = php.canonical_state()
        cpp_state = cpp.canonical_state()
        php_legal = php.legal_actions()
        cpp_legal = cpp.legal_actions()
        php_observations = [php.observe(player) for player in range(2)]
        cpp_observations = [cpp.observe(player) for player in range(2)]
        php_cursor = php.chance_cursor
        cpp_cursor = cpp.chance_cursor
        self.assertEqual(php.reject_action(action), expected)
        self.assertEqual(cpp.reject_action(action), expected)
        self.assertEqual(php.canonical_state(), php_state)
        self.assertEqual(cpp.canonical_state(), cpp_state)
        self.assertEqual(php.legal_actions(), php_legal)
        self.assertEqual(cpp.legal_actions(), cpp_legal)
        self.assertEqual(php.chance_cursor, php_cursor)
        self.assertEqual(cpp.chance_cursor, cpp_cursor)
        for player in range(2):
            self.assertEqual(php.observe(player), php_observations[player])
            self.assertEqual(cpp.observe(player), cpp_observations[player])
        self.assert_synced(php, cpp)

    def lifecycle_transitions(self, wonder_id, seed, seat):
        if wonder_id in self.lifecycle_cache:
            return self.lifecycle_cache[wonder_id]
        trace = record_trace(ROOT, seed, seat)
        php = PhpAdapter(ROOT).start_replaying(seed, trace["chance_tape"])
        cpp = CppAdapter().start(trace["chance_tape"])
        transitions = []
        try:
            for step, action in enumerate(trace["history"]):
                self.assert_synced(php, cpp, f"seed={seed} step={step}")
                before = php.canonical_state()
                events = php.apply_action(action)
                cpp.apply_action(action, events)
                self.assert_synced(php, cpp, f"seed={seed} step={step}")
                after = php.canonical_state()
                if f"wonderId={wonder_id})" in action and action.startswith(
                    ("construct_wonder(", "deconstruct_wonder(")
                ):
                    transitions.append((action, before, after))
            self.lifecycle_cache[wonder_id] = transitions
            return transitions
        finally:
            php.close()

    def exercise_building_after_wonder(self, wonder_id, seed, building_id):
        php, cpp = self.start_pair(seed)
        try:
            construction = self.replay_wonder_prefix(php, cpp, wonder_id, seed)
            self.assertIsNotNone(construction)
            owner = material(php.canonical_state(), "wonder", wonder_id)["owner"]
            target = f"construct_building(buildingId={building_id})"
            for step in range(120):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if (
                    state["phase"] == "player_turn"
                    and state["actor"] == owner
                    and target in legal
                ):
                    coins = state["players"][owner]["coins"]
                    self.apply_synced(php, cpp, target, f"target={building_id}")
                    return coins - php.canonical_state()["players"][owner]["coins"], construction
                if state["phase"] == "player_turn":
                    choices = [
                        action
                        for action in legal
                        if action.startswith("discard_building(")
                        and f"buildingId={building_id})" not in action
                    ]
                    if not choices:
                        choices = [
                            action
                            for action in legal
                            if action.startswith("construct_building(")
                            and f"buildingId={building_id})" not in action
                        ]
                    action = (choices or legal)[0]
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"seek={building_id} step={step}")
            self.fail(f"building {building_id} was not reached after W{wonder_id:02d}")
        finally:
            php.close()

    def record_age_end_wonder(self, wonder_id, seed):
        php, cpp = self.start_pair(seed)
        try:
            for step in range(100):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "select_wonder":
                    target = [
                        action
                        for action in legal
                        if f"wonderId={wonder_id}" in action
                    ]
                    if state["actor"] == 0 and target:
                        action = target[0]
                    else:
                        action = next(
                            (
                                candidate
                                for candidate in legal
                                if f"wonderId={wonder_id}" not in candidate
                            ),
                            legal[0],
                        )
                elif state["phase"] == "player_turn":
                    remaining = sum(
                        item["kind"] == "building"
                        and item["zone"] == "draft_pool"
                        and item["position"] // 1000 == 1
                        for item in state["materials"]
                    )
                    target = [
                        action
                        for action in legal
                        if action.startswith("construct_wonder(")
                        and action.endswith(f"wonderId={wonder_id})")
                    ]
                    if remaining == 1:
                        self.assertEqual(state["actor"], 0)
                        self.assertTrue(target)
                        before = state
                        self.apply_synced(php, cpp, target[0], f"age-end W{wonder_id:02d}")
                        return before, php.canonical_state()
                    action = next(
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    )
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"age-end step={step}")
            self.fail(f"W{wonder_id:02d} did not reach the last Age-I card")
        finally:
            php.close()

    def assert_exactly_one_theology_turn(self, php, cpp, wonder_id, owner):
        for _ in range(12):
            if php.canonical_state()["phase"] == "player_turn":
                break
            self.apply_synced(php, cpp, sorted(php.legal_actions())[0])
        state = php.canonical_state()
        self.assertEqual(state["phase"], "player_turn")
        self.assertEqual(state["actor"], owner)
        self.assertEqual(material(state, "progress_token", 9)["owner"], owner)
        discard = next(
            action
            for action in sorted(php.legal_actions())
            if action.startswith("discard_building(")
        )
        self.apply_synced(php, cpp, discard, f"consume W{wonder_id:02d} extra turn")
        for _ in range(12):
            state = php.canonical_state()
            if state["phase"] == "player_turn":
                self.assertEqual(state["actor"], 1 - owner)
                return
            self.apply_synced(php, cpp, sorted(php.legal_actions())[0])
        self.fail("extra-turn continuation did not return to player_turn")

    def play_science_theology_wonder(self, wonder_id=4, seed=6):
        php, cpp = self.start_pair(seed)
        science = {
            13: 6,
            37: 6,
            14: 5,
            35: 5,
            15: 4,
            36: 4,
            16: 7,
            34: 7,
            52: 3,
            54: 3,
            53: 1,
            55: 1,
        }
        try:
            for entry in self.wonder_trace(wonder_id, seed)["history"]:
                if entry["state"] == "playerTurn":
                    break
                self.replay_entry(php, cpp, entry)
            owner = material(php.canonical_state(), "wonder", wonder_id)["owner"]
            for step in range(160):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                owned_buildings = {
                    item["id"]
                    for item in state["materials"]
                    if item["kind"] == "building"
                    and item["zone"] == "player_area"
                    and item["owner"] == owner
                }
                owned_tokens = {
                    item["id"]
                    for item in state["materials"]
                    if item["kind"] == "progress_token" and item["owner"] == owner
                }
                if state["phase"] == "player_turn" and state["actor"] == owner:
                    target = next(
                        (
                            action
                            for action in legal
                            if action.startswith("construct_wonder(")
                            and action.endswith(f"wonderId={wonder_id})")
                        ),
                        None,
                    )
                    if 9 in owned_tokens and target:
                        self.apply_synced(php, cpp, target, "Theology wonder")
                        self.assert_exactly_one_theology_turn(
                            php, cpp, wonder_id, owner
                        )
                        return
                    symbols = {
                        science[building]
                        for building in owned_buildings
                        if building in science
                    }
                    candidates = []
                    for action in legal:
                        if action.startswith("construct_building("):
                            building = int(action.split("buildingId=")[1][:-1])
                            if building in science:
                                candidates.append(
                                    (science[building] in symbols, building, action)
                                )
                    action = (
                        max(candidates)[2]
                        if candidates
                        else next(
                            candidate
                            for candidate in legal
                            if candidate.startswith("discard_building(")
                        )
                    )
                elif state["phase"] == "player_turn":
                    action = next(
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    )
                elif state["phase"] == "choose_progress_token":
                    action = next(
                        candidate for candidate in legal if "progressTokenId=9" in candidate
                    )
                elif state["phase"] == "select_start_player":
                    action = next(
                        (
                            candidate
                            for candidate in legal
                            if f"playerId={owner}" in candidate
                        ),
                        legal[0],
                    )
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"Theology step={step}")
            self.fail("Theology was not acquired before the target wonder")
        finally:
            php.close()

    def play_box_theology_wonder(self, wonder_id, seed):
        php, cpp = self.start_pair(seed)
        selected = set()
        stage = 0
        try:
            for step in range(100):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "select_wonder":
                    preferred = []
                    if state["actor"] == 0:
                        for target_id in (6, wonder_id):
                            if target_id not in selected:
                                preferred.extend(
                                    candidate
                                    for candidate in legal
                                    if f"wonderId={target_id}" in candidate
                                )
                    action = next(
                        iter(preferred),
                        next(
                            (
                                candidate
                                for candidate in legal
                                if all(
                                    f"wonderId={target_id}" not in candidate
                                    for target_id in (6, wonder_id)
                                )
                            ),
                            legal[0],
                        ),
                    )
                    if "wonderId=6" in action:
                        selected.add(6)
                    if f"wonderId={wonder_id}" in action:
                        selected.add(wonder_id)
                elif state["phase"] == "player_turn":
                    if state["actor"] == 0 and stage == 0:
                        library = next(
                            (
                                candidate
                                for candidate in legal
                                if candidate.startswith("construct_wonder(")
                                and candidate.endswith("wonderId=6)")
                            ),
                            None,
                        )
                        if library is not None:
                            action = library
                            stage = 1
                        else:
                            action = next(
                                candidate
                                for candidate in legal
                                if candidate.startswith("discard_building(")
                            )
                    elif state["actor"] == 0 and stage == 2:
                        target = next(
                            (
                                candidate
                                for candidate in legal
                                if candidate.startswith("construct_wonder(")
                                and candidate.endswith(f"wonderId={wonder_id})")
                            ),
                            None,
                        )
                        if target is not None:
                            self.apply_synced(php, cpp, target)
                            self.assert_exactly_one_theology_turn(
                                php, cpp, wonder_id, 0
                            )
                            return
                        action = next(
                            candidate
                            for candidate in legal
                            if candidate.startswith("discard_building(")
                        )
                    else:
                        action = next(
                            candidate
                            for candidate in legal
                            if candidate.startswith("discard_building(")
                        )
                elif state["phase"] == "choose_progress_token_from_box":
                    action = next(
                        candidate
                        for candidate in legal
                        if "progressTokenId=9" in candidate
                    )
                    stage = 2
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"box Theology step={step}")
            self.fail(f"W{wonder_id:02d} was not reached after Theology")
        finally:
            php.close()

    def replay_discard_choice(self, seed, building_id):
        php, cpp = self.start_pair(seed)
        try:
            for entry in self.wonder_trace(5, seed)["history"]:
                if php.canonical_state()["phase"] == "choose_discarded_building":
                    break
                self.replay_entry(php, cpp, entry)
            self.assertEqual(php.canonical_state()["phase"], "choose_discarded_building")
            before = php.canonical_state()
            action = f"choose_discarded_building(buildingId={building_id})"
            self.assertIn(action, php.legal_actions())
            self.apply_synced(php, cpp, action)
            return before, php.canonical_state()
        finally:
            php.close()

    def test_W01_removal_rebuild_score_matches_from_legal_fixed_prefix(self):
        wonder_id = 1
        seed = 10
        php, cpp = self.start_pair(seed)
        try:
            self.replay_wonder_prefix(php, cpp, wonder_id, seed)
            owner = material(php.canonical_state(), "wonder", wonder_id)["owner"]
            built_score = php.canonical_state()["players"][owner]["score_total"]
            removed = False
            for step in range(100):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "deconstruct_wonder":
                    action = f"deconstruct_wonder(wonderId={wonder_id})"
                    self.assertIn(action, legal)
                    self.apply_synced(php, cpp, action)
                    self.assertEqual(
                        php.canonical_state()["players"][owner]["score_total"],
                        built_score - 9,
                    )
                    removed = True
                    continue
                if state["phase"] == "player_turn":
                    target = next(
                        (
                            action
                            for action in legal
                            if action.startswith("construct_wonder(")
                            and action.endswith(f"wonderId={wonder_id})")
                        ),
                        None,
                    )
                    anubis = next(
                        (
                            action
                            for action in legal
                            if action.startswith("activate_divinity(")
                            and "divinityId=10" in action
                        ),
                        None,
                    )
                    if removed and state["actor"] == owner and target:
                        self.apply_synced(php, cpp, target)
                        self.assertEqual(
                            php.canonical_state()["players"][owner]["score_total"],
                            built_score,
                        )
                        return
                    action = anubis or next(
                        (
                            candidate
                            for candidate in legal
                            if candidate.startswith("discard_building(")
                        ),
                        legal[0],
                    )
                elif state["phase"] == "choose_and_place_divinity":
                    action = next(
                        (
                            candidate
                            for candidate in legal
                            if "divinityId=10" in candidate
                        ),
                        legal[0],
                    )
                elif state["phase"] == "select_start_player":
                    action = next(
                        (
                            candidate
                            for candidate in legal
                            if f"playerId={owner}" in candidate
                        ),
                        legal[0],
                    )
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"W01 lifecycle step={step}")
            self.fail("W01 did not reach legal Anubis removal and rebuild")
        finally:
            php.close()

    def test_W03_raw_choice_matches_for_each_resource_and_one_unit_limit(self):
        for seed, building_id, expected_cost in (
            (5, 9, 0),
            (10, 10, 0),
            (5, 23, 0),
            (5, 29, 2),
        ):
            with self.subTest(seed=seed, building=building_id):
                cost, _ = self.exercise_building_after_wonder(3, seed, building_id)
                self.assertEqual(cost, expected_cost)

    def test_W03_excluded_resources_and_self_payment_match(self):
        for building_id in (14, 16):
            with self.subTest(building=building_id):
                cost, construction = self.exercise_building_after_wonder(
                    3, 5, building_id
                )
                self.assertEqual(cost, 2)
                _, before, after = construction
                owner = material(after, "wonder", 3)["owner"]
                self.assertGreater(
                    before["players"][owner]["coins"]
                    - after["players"][owner]["coins"],
                    0,
                )

    def test_W03_construction_lifecycle_matches_legal_anubis_trace(self):
        transitions = self.lifecycle_transitions(3, 10002, 0)
        self.assertEqual(len(transitions), 3)
        first, removed, rebuilt = transitions
        owner = material(first[2], "wonder", 3)["owner"]
        self.assertIn("constructed", material(first[2], "wonder", 3)["flags"])
        self.assertNotIn("constructed", material(removed[2], "wonder", 3)["flags"])
        self.assertIn("constructed", material(rebuilt[2], "wonder", 3)["flags"])
        self.assertEqual(
            removed[1]["players"][owner]["score_total"]
            - removed[2]["players"][owner]["score_total"],
            4,
        )

    def test_W04_age_end_drops_extra_turn_on_legal_last_card(self):
        before, after = self.record_age_end_wonder(4, 2)
        self.assertEqual(before["tracks"]["age"], 1)
        self.assertEqual(after["tracks"]["age"], 2)
        self.assertEqual(after["phase"], "select_start_player")
        self.assertEqual(after["actor"], before["actor"])

    def test_W04_theology_does_not_stack_on_legal_science_prefix(self):
        self.play_science_theology_wonder()

    def test_W04_removal_preserves_coins_on_legal_anubis_trace(self):
        transitions = self.lifecycle_transitions(4, 10006, 1)
        self.assertEqual(len(transitions), 3)
        removed = transitions[1]
        self.assertEqual(
            [player["coins"] for player in removed[1]["players"]],
            [player["coins"] for player in removed[2]["players"]],
        )

    def test_W05_empty_discard_skips_choice_from_legal_build_only_prefix(self):
        php, cpp = self.start_pair(4)
        built = set()
        try:
            for step in range(80):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "select_wonder":
                    preferred = []
                    if state["actor"] == 0:
                        for wonder_id in (4, 5):
                            preferred.extend(
                                action
                                for action in legal
                                if f"wonderId={wonder_id}" in action
                            )
                    action = (preferred or legal)[0]
                elif state["phase"] == "player_turn":
                    discard_count = sum(
                        item["kind"] == "building" and item["zone"] == "discard"
                        for item in state["materials"]
                    )
                    self.assertEqual(discard_count, 0)
                    w5 = [
                        candidate
                        for candidate in legal
                        if candidate.startswith("construct_wonder(")
                        and candidate.endswith("wonderId=5)")
                    ]
                    w4 = [
                        candidate
                        for candidate in legal
                        if candidate.startswith("construct_wonder(")
                        and candidate.endswith("wonderId=4)")
                    ]
                    tavern = [
                        candidate
                        for candidate in legal
                        if candidate == "construct_building(buildingId=17)"
                    ]
                    buildings = [
                        candidate
                        for candidate in legal
                        if candidate.startswith("construct_building(")
                    ]
                    if state["actor"] == 0 and w5:
                        before = state
                        self.apply_synced(php, cpp, w5[0])
                        after = php.canonical_state()
                        self.assertEqual(after["phase"], "player_turn")
                        self.assertNotEqual(after["actor"], before["actor"])
                        self.assertIn(
                            "constructed", material(after, "wonder", 5)["flags"]
                        )
                        self.assertEqual(
                            after["players"][0]["score_total"]
                            - before["players"][0]["score_total"],
                            2,
                        )
                        return
                    if state["actor"] == 0 and w4 and 4 not in built:
                        action = w4[0]
                        built.add(4)
                    elif state["actor"] == 0 and tavern:
                        action = tavern[0]
                    else:
                        self.assertTrue(buildings)
                        action = buildings[0]
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"empty discard step={step}")
            self.fail("W05 did not reach the empty-discard construction")
        finally:
            php.close()

    def test_W05_invalid_candidate_rejects_atomically_from_legal_choice(self):
        php, cpp = self.start_pair(4)
        try:
            for entry in self.wonder_trace(5, 4)["history"]:
                if php.canonical_state()["phase"] == "choose_discarded_building":
                    break
                self.replay_entry(php, cpp, entry)
            legal = php.legal_actions()
            invalid = next(
                entry.text
                for entry in php._action_entries()
                if entry.kind == "choose_discarded_building" and entry.text not in legal
            )
            self.assert_atomic_rejection(php, cpp, invalid)
        finally:
            php.close()

    def test_W05_nested_effect_families_match_from_legal_discard_choices(self):
        before, after = self.replay_discard_choice(4, 3)
        actor = before["actor"]
        self.assertEqual(after["players"][actor]["coins"], before["players"][actor]["coins"])
        self.assertEqual(
            sum(after["players"][actor]["produced_resources"])
            - sum(before["players"][actor]["produced_resources"]),
            1,
        )

        before, after = self.replay_discard_choice(29, 9)
        actor = before["actor"]
        direction = 1 if actor == before["tracks"]["game_start_player"] else -1
        self.assertEqual(
            after["tracks"]["conflict_position"]
            - before["tracks"]["conflict_position"],
            direction,
        )

        before, after = self.replay_discard_choice(4, 14)
        actor = before["actor"]
        self.assertEqual(
            after["players"][actor]["science_symbols"]
            - before["players"][actor]["science_symbols"],
            1,
        )

        before, after = self.replay_discard_choice(29, 75)
        self.assertTrue(after["phase"].startswith("senate_actions_"))
        self.assertEqual(
            after["players"][before["actor"]]["coins"],
            before["players"][before["actor"]]["coins"],
        )

        before, after = self.replay_discard_choice(4, 86)
        self.assertEqual(after["phase"], "choose_conspirator_action")
        self.assertEqual(
            after["players"][before["actor"]]["coins"],
            before["players"][before["actor"]]["coins"],
        )

    def test_W06_invalid_candidate_rejects_atomically_from_legal_choice(self):
        php, cpp = self.start_pair(1)
        try:
            self.replay_wonder_prefix(
                php, cpp, 6, 1, stop_phase="choose_progress_token_from_box"
            )
            legal = php.legal_actions()
            invalid = next(
                entry.text
                for entry in php._action_entries()
                if entry.kind == "choose_progress_token_from_box"
                and entry.text not in legal
            )
            self.assert_atomic_rejection(php, cpp, invalid)
        finally:
            php.close()

    def test_W06_law_nested_effect_matches_from_legal_choice(self):
        php, cpp = self.start_pair(1)
        try:
            self.replay_wonder_prefix(
                php, cpp, 6, 1, stop_phase="choose_progress_token_from_box"
            )
            before = php.canonical_state()
            action = "choose_progress_token_from_box(progressTokenId=4)"
            self.assertIn(action, php.legal_actions())
            self.apply_synced(php, cpp, action)
            after = php.canonical_state()
            actor = before["actor"]
            self.assertEqual(material(after, "progress_token", 4)["owner"], actor)
            self.assertEqual(
                after["players"][actor]["science_symbols"]
                - before["players"][actor]["science_symbols"],
                1,
            )
        finally:
            php.close()

    def test_W07_manufactured_choice_matches_and_covers_only_one_unit(self):
        for seed, building_id, expected_cost in (
            (10, 14, 0),
            (10, 16, 0),
            (10, 40, 4),
        ):
            with self.subTest(seed=seed, building=building_id):
                cost, _ = self.exercise_building_after_wonder(7, seed, building_id)
                self.assertEqual(cost, expected_cost)

    def test_W07_excluded_raw_resources_and_self_payment_match(self):
        for seed, building_id in ((3, 9), (7, 10), (14, 23)):
            with self.subTest(seed=seed, building=building_id):
                cost, construction = self.exercise_building_after_wonder(
                    7, seed, building_id
                )
                self.assertEqual(cost, 2)
                _, before, after = construction
                owner = material(after, "wonder", 7)["owner"]
                self.assertGreater(
                    before["players"][owner]["coins"]
                    - after["players"][owner]["coins"],
                    0,
                )

    def test_W07_removal_and_rebuild_match_legal_anubis_trace(self):
        transitions = self.lifecycle_transitions(7, 10003, 0)
        self.assertEqual(len(transitions), 3)
        self.assertIn("constructed", material(transitions[0][2], "wonder", 7)["flags"])
        self.assertNotIn("constructed", material(transitions[1][2], "wonder", 7)["flags"])
        self.assertIn("constructed", material(transitions[2][2], "wonder", 7)["flags"])

    def test_W07_theology_does_not_stack_from_legal_box_choice(self):
        self.play_box_theology_wonder(7, 11)

    def test_W07_age_end_drops_extra_turn_on_legal_last_card(self):
        before, after = self.record_age_end_wonder(7, 3)
        self.assertEqual(before["tracks"]["age"], 1)
        self.assertEqual(after["tracks"]["age"], 2)
        self.assertEqual(after["phase"], "select_start_player")
        self.assertEqual(after["actor"], before["actor"])

    def test_W08_age_end_and_theology_match_on_legal_fixed_prefixes(self):
        self.play_box_theology_wonder(8, 18)
        before, after = self.record_age_end_wonder(8, 2)
        self.assertEqual(before["tracks"]["age"], 1)
        self.assertEqual(after["tracks"]["age"], 2)
        self.assertEqual(after["phase"], "select_start_player")
        self.assertEqual(after["actor"], before["actor"])

    def test_W08_removal_rebuild_reapplies_coins_and_points_on_legal_trace(self):
        transitions = self.lifecycle_transitions(8, 10008, 0)
        self.assertEqual(len(transitions), 3)
        first, removed, rebuilt = transitions
        owner = material(first[2], "wonder", 8)["owner"]
        self.assertEqual(
            removed[1]["players"][owner]["coins"],
            removed[2]["players"][owner]["coins"],
        )
        for transition in (first, rebuilt):
            self.assertEqual(
                transition[2]["players"][owner]["score_total"]
                - transition[1]["players"][owner]["score_total"],
                3,
            )
            self.assertEqual(
                transition[1]["players"][owner]["coins"]
                - transition[2]["players"][owner]["coins"],
                2,
            )


if __name__ == "__main__":
    unittest.main()
