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


class WonderContractsDiff1011Test(unittest.TestCase):
    trace_cache = {}

    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, message)
        self.assertIn(action, php.legal_actions(), message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, message)

    def apply_with_payment(self, php, cpp, action, message=""):
        self.apply_synced(php, cpp, action, message)
        while php.canonical_state()["phase"] == "choose_payment_plan":
            self.apply_synced(
                php,
                cpp,
                sorted(php.legal_actions())[0],
                message,
            )

    def start_pair(self, seed):
        php = PhpAdapter(ROOT).start_recording(seed)
        return php, CppAdapter().start(php.chance_tape)

    def trace(self, seed, seat):
        key = (seed, seat)
        if key not in self.trace_cache:
            self.trace_cache[key] = record_trace(ROOT, seed, seat)
        return self.trace_cache[key]

    def replay_w11_record_prefix(self, seed, seat, substitutions=None):
        trace = self.trace(seed, seat)
        php = PhpAdapter(ROOT).start_replaying(seed, trace["chance_tape"])
        cpp = CppAdapter().start(trace["chance_tape"])
        substitutions = substitutions or {}
        try:
            for step, recorded in enumerate(trace["history"]):
                action = substitutions.get(step, recorded)
                before = php.canonical_state()
                self.apply_synced(php, cpp, action, f"seed={seed} step={step}")
                if action.startswith("construct_wonder(") and action.endswith(
                    "wonderId=11)"
                ):
                    return before, php.canonical_state()
            self.fail(f"seed {seed} did not construct W11")
        finally:
            php.close()

    def replay_w11_exact_one_prefix(self):
        seed = 10007
        trace = self.trace(seed, 1)
        php = PhpAdapter(ROOT).start_replaying(seed, trace["chance_tape"])
        cpp = CppAdapter().start(trace["chance_tape"])
        try:
            for step, action in enumerate(trace["history"][:31]):
                self.apply_synced(php, cpp, action, f"seed={seed} step={step}")
            actions = (
                "construct_building(buildingId=3)",
                "discard_building(buildingId=10)",
                "choose_and_place_divinity(divinityId=11,space=4)",
                "construct_building(buildingId=6)",
            )
            for step, action in enumerate(actions, start=31):
                self.apply_synced(php, cpp, action, f"seed={seed} branch={step}")
            before = php.canonical_state()
            self.apply_synced(
                php,
                cpp,
                "construct_wonder(buildingId=17,wonderId=11)",
                f"seed={seed} exact-one",
            )
            return before, php.canonical_state()
        finally:
            php.close()

    def assert_w11_treasury_boundary(self, before, after, coins):
        owner = before["actor"]
        opponent = 1 - owner
        self.assertEqual(material(after, "wonder", 11)["owner"], owner)
        self.assertIn("constructed", material(after, "wonder", 11)["flags"])
        self.assertEqual(before["players"][opponent]["coins"], coins)
        self.assertEqual(after["players"][opponent]["coins"], max(0, coins - 3))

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
                        self.apply_with_payment(
                            php,
                            cpp,
                            target[0],
                            f"age-end W{wonder_id:02d}",
                        )
                        return before, php.canonical_state()
                    action = next(
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    )
                else:
                    action = legal[0]
                self.apply_with_payment(
                    php,
                    cpp,
                    action,
                    f"age-end W{wonder_id:02d} step={step}",
                )
            self.fail(f"W{wonder_id:02d} did not reach the last Age-I card")
        finally:
            php.close()

    def assert_exactly_one_theology_turn(self, php, cpp, wonder_id, owner):
        for _ in range(12):
            if php.canonical_state()["phase"] == "player_turn":
                break
            self.apply_with_payment(php, cpp, sorted(php.legal_actions())[0])
        state = php.canonical_state()
        self.assertEqual(state["phase"], "player_turn")
        self.assertEqual(state["actor"], owner)
        self.assertEqual(material(state, "progress_token", 9)["owner"], owner)
        discard = next(
            action
            for action in sorted(php.legal_actions())
            if action.startswith("discard_building(")
        )
        self.apply_with_payment(
            php,
            cpp,
            discard,
            f"consume W{wonder_id:02d} extra turn",
        )
        for _ in range(12):
            state = php.canonical_state()
            if state["phase"] == "player_turn":
                self.assertEqual(state["actor"], 1 - owner)
                return
            self.apply_with_payment(php, cpp, sorted(php.legal_actions())[0])
        self.fail(f"W{wonder_id:02d} extra turn did not return to the opponent")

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
                            remaining = sum(
                                item["kind"] == "building"
                                and item["zone"] == "draft_pool"
                                and item["position"] // 1000
                                == state["tracks"]["age"]
                                for item in state["materials"]
                            )
                            self.assertGreater(remaining, 2)
                            self.apply_with_payment(
                                php,
                                cpp,
                                target,
                                f"Theology W{wonder_id:02d}",
                            )
                            self.assert_exactly_one_theology_turn(
                                php,
                                cpp,
                                wonder_id,
                                0,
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
                self.apply_with_payment(
                    php,
                    cpp,
                    action,
                    f"box Theology W{wonder_id:02d} step={step}",
                )
            self.fail(f"W{wonder_id:02d} was not reached after Theology")
        finally:
            php.close()

    def assert_age_end_transition(self, wonder_id, before, after):
        self.assertEqual(before["tracks"]["age"], 1)
        self.assertEqual(after["tracks"]["age"], 2)
        self.assertEqual(after["phase"], "select_start_player")
        self.assertEqual(after["actor"], before["actor"])
        self.assertIn("constructed", material(after, "wonder", wonder_id)["flags"])

    def test_W10_theology_grants_only_one_usable_extra_turn(self):
        self.play_box_theology_wonder(10, 10015)

    def test_W10_age_end_drops_extra_turn_on_legal_last_card(self):
        before, after = self.record_age_end_wonder(10, 10007)
        self.assert_age_end_transition(10, before, after)

    def test_W11_treasury_bounds_zero_from_legal_fixed_prefix(self):
        before, after = self.replay_w11_record_prefix(
            10013,
            1,
            {57: "place_influence(chamber=1)"},
        )
        self.assert_w11_treasury_boundary(before, after, 0)

    def test_W11_treasury_bounds_one_from_legal_fixed_prefix(self):
        before, after = self.replay_w11_exact_one_prefix()
        self.assert_w11_treasury_boundary(before, after, 1)

    def test_W11_treasury_bounds_two_from_legal_fixed_prefix(self):
        before, after = self.replay_w11_record_prefix(10006, 1)
        self.assert_w11_treasury_boundary(before, after, 2)

    def test_W11_treasury_bounds_three_plus_from_legal_fixed_prefix(self):
        before, after = self.replay_w11_record_prefix(10007, 1)
        self.assert_w11_treasury_boundary(before, after, 3)

    def test_W11_astarte_keeps_protected_coins_while_treasury_is_lost(self):
        before, after = self.replay_w11_record_prefix(
            10013,
            1,
            {
                57: "place_influence(chamber=1)",
                76: "discard_building(buildingId=30)",
            },
        )
        owner = before["actor"]
        opponent = 1 - owner
        self.assertEqual(material(before, "divinity", 4)["owner"], opponent)
        self.assertEqual(before["players"][opponent]["coins"], 16)
        self.assertEqual(after["players"][opponent]["coins"], 13)
        self.assertEqual(before["players"][opponent]["astarte_coins"], 7)
        self.assertEqual(after["players"][opponent]["astarte_coins"], 7)

    def test_W11_theology_grants_only_one_usable_extra_turn(self):
        self.play_box_theology_wonder(11, 10015)

    def test_W11_age_end_drops_extra_turn_on_legal_last_card(self):
        before, after = self.record_age_end_wonder(11, 10006)
        self.assert_age_end_transition(11, before, after)


if __name__ == "__main__":
    unittest.main()
