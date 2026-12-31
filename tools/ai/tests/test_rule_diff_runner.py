import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.ai.rule_diff import CppAdapter, PhpAdapter, material_index
from tools.ai.run_rule_diff import ROOT, RuleDiffFailure, SeededPolicy, first_difference, run_case, write_failure_artifact, write_success_corpus


class RuleDiffRunnerTest(unittest.TestCase):
    def test_success_corpus_is_atomic_and_contains_only_replay_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_success_corpus(
                Path(directory),
                seed=10000,
                policy_seat=1,
                cpp_history=[4, 8, 15, 16, 23, 42],
                scope_registry_hash="a" * 64,
            )
            payload = json.loads(path.read_text())

            self.assertEqual(
                payload,
                {
                    "schema_version": 1,
                    "seed": 10000,
                    "policy_seed": 110000,
                    "policy_seat": 1,
                    "chance_scope_registry_sha256": "a" * 64,
                    "cpp_history": [4, 8, 15, 16, 23, 42],
                },
            )
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_successful_case_exports_verified_cpp_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = run_case(
                ROOT,
                10000,
                0,
                root / "failures",
                root / "corpus",
            )
            payload = json.loads(
                (root / "corpus" / "seed-10000-seat-0.json").read_text()
            )

            self.assertNotIn("cpp_history", result)
            self.assertGreater(len(payload["cpp_history"]), result["actions"])
            self.assertTrue(all(isinstance(action, int) for action in payload["cpp_history"]))
            self.assertEqual(list((root / "corpus").glob("*.tmp")), [])

    def test_turn_of_events_required_and_optional_states_match(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10002, 0, Path(directory))

        self.assertEqual(result["terminal"], "military")

    def test_sabotage_preserves_public_wonder_knowledge(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10002, 1, Path(directory))

        self.assertEqual(result["terminal"], "civilian")

    def test_enki_revealed_progress_tokens_remain_public(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10003, 0, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10003, 0))

    def test_treason_private_candidates_are_visible_to_the_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10003, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10003, 1))

    def test_validation_does_not_mutate_later_conspiracy_action_states(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10004, 0, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10004, 0))

    def test_wonder_target_choice_precedes_military_token_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10005, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10005, 1))

    def test_face_up_decree_does_not_retrigger_without_control_change(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10006, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10006, 1))

    def _play_prefix(self, seed, seat, steps, *, fixed_actions=None):
        php = PhpAdapter(ROOT).start_recording(seed=seed)
        self.addCleanup(php.close)
        cpp = CppAdapter().start(php.chance_tape)
        policy = SeededPolicy(seed + 100000, seat)
        for step in range(steps):
            if fixed_actions and step in fixed_actions:
                action = fixed_actions[step]
                self.assertIn(action, php.legal_actions())
            else:
                action = policy.choose(php.canonical_state()["actor"], php.legal_actions())
            cpp.apply_action(action, php.apply_action(action))
        self.assertEqual(php.canonical_state(), cpp.canonical_state())
        return php, cpp, policy

    def test_moved_decree_waits_until_the_chamber_is_controlled(self):
        # Both legal prefixes move a hidden decree into chamber 1, slot 2.
        # In the second game the destination is already controlled by seat 1.
        for seed, seat, decree, source, moved_at, revealed_at in (
            (10016, 0, 2, 6, 15, 37),
            (10041, 1, 9, 2, 64, 64),
        ):
            with self.subTest(seed=seed, seat=seat):
                php, cpp, policy = self._play_prefix(seed, seat, moved_at - 1)
                index = material_index("decree", decree)
                before = php.canonical_state()
                self.assertEqual(before["materials"][index]["known_to"], 0)
                for turn in range(moved_at, revealed_at + 1):
                    action = policy.choose(php.canonical_state()["actor"], php.legal_actions())
                    if turn == moved_at:
                        self.assertEqual(action, f"move_decree(chamberFrom={source},chamberTo=1)")
                    elif turn == revealed_at:
                        self.assertEqual(action, "move_influence(chamberFrom=2,chamberTo=1)")
                    cpp.apply_action(action, php.apply_action(action))
                    state = php.canonical_state()
                    self.assertEqual(state, cpp.canonical_state())
                    visible = turn == revealed_at
                    left, right = state["senate_influence"]
                    self.assertEqual(left[0] != right[0], visible)
                    card = state["materials"][index]
                    self.assertEqual(card["position"], 12)
                    self.assertEqual(card["known_to"], 3 if visible else 0)
                    self.assertEqual("face_up" in card["flags"], visible)
                    for player in range(2):
                        view = php.observe(player)
                        self.assertEqual(view, cpp.observe(player))
                        identities = [m["identity"] for m in view["materials"]]
                        self.assertEqual(f"decree:{decree}" in identities, visible)
                    if decree == 9:
                        self.assertGreater(right[0], left[0])
                        self.assertEqual(
                            state["tracks"]["conflict_position"],
                            before["tracks"]["conflict_position"] - 1,
                        )

    def test_forced_placement_preserves_both_remaining_politician_actions(self):
        # Pin the capital choice so Minerva's legal set does not shift the
        # seeded continuation that reaches the two pending Senate actions.
        php, cpp, _ = self._play_prefix(
            10207, 0, 112, fixed_actions={80: "place_minerva_token(position=9)"}
        )

        center = "senate_actions_center"
        for phase, pending, action in (
            ("place_influence_forced", [center, center, "turn_end"], "place_influence(chamber=6)"),
            (center, [center, "turn_end"], "move_influence(chamberFrom=6,chamberTo=5)"),
            (center, ["turn_end"], "move_influence(chamberFrom=3,chamberTo=2)"),
        ):
            state = php.canonical_state()
            self.assertEqual((state["phase"], state["pending"]), (phase, pending))
            self.assertEqual(state, cpp.canonical_state())
            self.assertEqual(php.legal_actions(), cpp.legal_actions())
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player))
            if phase == "place_influence_forced":
                for adapter in (php, cpp):
                    self.assertEqual(adapter.reject_action("skip_move_influence()"), "illegal_action")
                    self.assertEqual(adapter.canonical_state(), state)
            cpp.apply_action(action, php.apply_action(action))
        self.assertEqual(php.canonical_state(), cpp.canonical_state())
        self.assertEqual(php.canonical_state()["phase"], "player_turn")

    def test_divine_theater_two_card_choice_has_no_redundant_order_action(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10007, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10007, 1))

    def test_wonder_effect_resolves_before_decree_fourteen_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10013, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10013, 1))

    def test_obscurantism_excludes_progress_tokens_outside_its_legal_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10015, 0, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10015, 0))

    def test_property_fraud_rejects_senator_cards(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10021, 0, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10021, 0))

    def test_coercion_rejects_cards_outside_the_two_players_cities(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10019, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10019, 1))

    def test_turn_of_events_resumes_revealing_after_mythology_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10033, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10033, 1))

    def test_military_decree_moved_into_control_matches_through_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10041, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10041, 1))

    def test_single_remaining_mythology_divinity_can_be_placed(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10066, 1, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10066, 1))

    def test_internal_player_switch_is_not_exposed_as_pending_gameplay(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_case(ROOT, 10128, 0, Path(directory))

        self.assertEqual((result["seed"], result["policy_seat"]), (10128, 0))

    def test_first_difference_reports_escaped_json_pointer(self):
        difference = first_difference(
            {"a/b~c": [1, {"value": 2}]},
            {"a/b~c": [1, {"value": 3}]},
        )
        self.assertEqual(difference, ("/a~1b~0c/1/value", 2, 3))

    def test_seeded_policy_swaps_logical_streams_between_seats(self):
        actions = ["a", "b", "c", "d"]
        seat_zero = SeededPolicy(100001, 0)
        seat_one = SeededPolicy(100001, 1)
        self.assertEqual(seat_zero.choose(0, actions), seat_one.choose(1, actions))
        self.assertEqual(seat_zero.choose(1, actions), seat_one.choose(0, actions))
        self.assertEqual(seat_zero.choose(0, actions), seat_one.choose(1, actions))

    def test_failure_artifact_contains_exact_replay_contract(self):
        failure = RuleDiffFailure("state", "/players/0/coins", 7, 8, 3, "player_turn", 0)
        with patch.dict("os.environ", {"PYTHONPATH": "/tmp/pyspiel"}):
            with tempfile.TemporaryDirectory() as directory:
                path = write_failure_artifact(
                    Path(directory),
                    seed=10000,
                    policy_seat=1,
                    failure=failure,
                    chance_tape=[{"semantic_scope_id": 0}],
                    chance_cursor=1,
                    history=["select_wonder(wonderId=1)"],
                    scope_registry_hash="abc",
                )
                payload = json.loads(path.read_text())
        self.assertEqual(payload["json_pointer"], "/players/0/coins")
        self.assertEqual(payload["seed"], 10000)
        self.assertEqual(payload["policy_seat"], 1)
        self.assertEqual(
            payload["replay_command"],
            f"env PYTHONPATH=/tmp/pyspiel {sys.executable} tools/ai/run_rule_diff.py --seed 10000 --seat 1",
        )


if __name__ == "__main__":
    unittest.main()
