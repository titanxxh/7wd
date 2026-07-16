import copy
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter, profile_trace


ROOT = Path(__file__).resolve().parents[3]


class WonderContractsDiff15Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = profile_trace(ROOT, "coverage", seed=1)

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

    def replay_prefix(self, length):
        php = PhpAdapter(ROOT).start_recording(seed=1)
        cpp = CppAdapter().start(php.chance_tape)
        try:
            for step, entry in enumerate(self.trace["history"][:length]):
                action = php.canonical_action(entry["action"], entry["data"])
                self.apply_synced(php, cpp, action, f"prefix step={step}")
            return php, cpp
        except Exception:
            php.close()
            raise

    def fork_pair(self, php, cpp):
        php_fork = PhpAdapter(ROOT)
        php_fork.response = copy.deepcopy(php.response)
        php_fork.knowledge = copy.deepcopy(php.knowledge)
        php_fork._pending_payment = copy.deepcopy(php._pending_payment)
        php_fork._legal_cache = None
        cpp_fork = CppAdapter()
        cpp_fork.game = cpp.game
        cpp_fork.state = cpp.state.clone()
        cpp_fork.chance_cursor = cpp.chance_cursor
        return php_fork, cpp_fork

    def material(self, state, kind, material_id):
        return next(
            item
            for item in state["materials"]
            if item["kind"] == kind and item["id"] == material_id
        )

    def pantheon_by_space(self, state):
        return {
            item["position"]: item["id"]
            for item in state["materials"]
            if item["kind"] == "divinity" and item["zone"] == "pantheon"
        }

    def assert_activation_costs(self, php, cpp, expected):
        state = php.canonical_state()
        actor = state["actor"]
        by_space = self.pantheon_by_space(state)
        self.assertEqual(set(by_space), set(range(1, 7)))
        for space, cost in enumerate(expected, 1):
            with self.subTest(actor=actor, space=space):
                php_fork, cpp_fork = self.fork_pair(php, cpp)
                try:
                    before = php_fork.canonical_state()["players"][actor]["coins"]
                    action = (
                        "activate_divinity("
                        f"divinityId={by_space[space]},offeringTokenIds=[]"
                        ")"
                    )
                    self.assertIn(action, php_fork.legal_actions())
                    self.apply_synced(php_fork, cpp_fork, action)
                    after = php_fork.canonical_state()["players"][actor]["coins"]
                    self.assertEqual(before - after, cost)
                finally:
                    php_fork.close()

    def test_space_costs_match_for_all_six_spaces_and_both_players(self):
        php, cpp = self.replay_prefix(49)
        try:
            state = php.canonical_state()
            sanctuary = self.material(state, "wonder", 15)
            self.assertEqual(state["tracks"]["game_start_player"], 0)
            self.assertEqual(state["actor"], 1)
            self.assertEqual(sanctuary["owner"], 0)
            self.assertIn("constructed", sanctuary["flags"])
            self.assertEqual(
                self.pantheon_by_space(state),
                {1: 7, 2: 14, 3: 4, 4: 1, 5: 10, 6: 16},
            )
            self.assert_activation_costs(php, cpp, [3, 4, 5, 6, 7, 16])

            discard = next(
                action
                for action in sorted(php.legal_actions())
                if action.startswith("discard_building(")
            )
            self.apply_synced(php, cpp, discard)
            self.assertEqual(php.canonical_state()["actor"], 0)
            self.assert_activation_costs(php, cpp, [6, 5, 4, 3, 2, 4])
        finally:
            php.close()

    def test_gate_sanctuary_and_offering_discounts_stack_in_engine_order(self):
        php, cpp = self.replay_prefix(60)
        try:
            state = php.canonical_state()
            actor = state["actor"]
            self.assertEqual(actor, 0)
            self.assertEqual(self.pantheon_by_space(state)[6], 16)
            self.assertEqual(self.material(state, "offering_token", 1)["owner"], actor)
            before = state["players"][actor]["coins"]
            self.apply_synced(
                php,
                cpp,
                "activate_divinity(divinityId=16,offeringTokenIds=[1])",
            )
            after = php.canonical_state()
            self.assertEqual(before - after["players"][actor]["coins"], 2)
            self.assertEqual(
                self.material(after, "offering_token", 1)["zone"],
                "discard",
            )
            self.assertEqual(self.material(after, "divinity", 16)["owner"], actor)
        finally:
            php.close()

    def test_zero_cost_and_overdiscount_never_change_treasury(self):
        php, cpp = self.replay_prefix(60)
        try:
            state = php.canonical_state()
            actor = state["actor"]
            before = state["players"][actor]["coins"]
            self.apply_synced(
                php,
                cpp,
                "activate_divinity(divinityId=10,offeringTokenIds=[1])",
            )
            after = php.canonical_state()
            self.assertEqual(after["players"][actor]["coins"], before)
            self.assertEqual(after["phase"], "deconstruct_wonder")
            self.assertEqual(
                self.material(after, "offering_token", 1)["zone"],
                "discard",
            )
        finally:
            php.close()

        php, cpp = self.replay_prefix(49)
        try:
            state = php.canonical_state()
            actor = state["actor"]
            before = state["players"][actor]["coins"]
            self.assertEqual(self.material(state, "offering_token", 3)["owner"], actor)
            self.apply_synced(
                php,
                cpp,
                "activate_divinity(divinityId=7,offeringTokenIds=[3])",
            )
            after = php.canonical_state()
            self.assertEqual(after["players"][actor]["coins"], before)
            self.assertEqual(
                self.material(after, "offering_token", 3)["zone"],
                "discard",
            )
        finally:
            php.close()

    def test_removal_loses_the_discount_on_the_next_legal_activation(self):
        php, cpp = self.replay_prefix(60)
        try:
            before = php.canonical_state()
            self.assertIn("constructed", self.material(before, "wonder", 15)["flags"])
            self.assertEqual(
                self.material(before, "building", 22)["zone"],
                "wonder_foundation",
            )
            self.apply_synced(
                php,
                cpp,
                "activate_divinity(divinityId=10,offeringTokenIds=[1])",
            )
            self.apply_synced(php, cpp, "deconstruct_wonder(wonderId=15)")
            removed = php.canonical_state()
            self.assertNotIn(
                "constructed",
                self.material(removed, "wonder", 15)["flags"],
            )
            self.assertEqual(self.material(removed, "building", 22)["zone"], "discard")
            self.assertEqual(removed["actor"], 1)

            discard = next(
                action
                for action in sorted(php.legal_actions())
                if action.startswith("discard_building(")
            )
            self.apply_synced(php, cpp, discard)
            state = php.canonical_state()
            actor = state["actor"]
            self.assertEqual(actor, 0)
            self.assertEqual(self.pantheon_by_space(state)[6], 16)
            coins = state["players"][actor]["coins"]
            self.apply_synced(
                php,
                cpp,
                "activate_divinity(divinityId=16,offeringTokenIds=[])",
            )
            self.assertEqual(
                coins - php.canonical_state()["players"][actor]["coins"],
                6,
            )
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
