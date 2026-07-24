import json
import re
import subprocess
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter
from tools.ai.run_rule_diff import record_trace


ROOT = Path(__file__).resolve().parents[3]


def apply_recorded(php, history, action):
    if action not in php.legal_actions():
        raise AssertionError(f"illegal recorded action: {action}")
    php.apply_action(action)
    history.append(action)


def wonder_trace(seed):
    result = subprocess.run(
        ["node", "tools/ai/wonder_trace.mjs", "6", str(seed)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def record_progress_wonder(seed, token_id, target_wonder=None):
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    try:
        for entry in wonder_trace(seed)["history"]:
            action = php.canonical_action(entry["action"], entry["data"])
            apply_recorded(php, history, action)
            if entry["action"] == "actionConstructWonder" and entry["data"]["wonderId"] == 6:
                break

        apply_recorded(
            php,
            history,
            f"choose_progress_token_from_box(progressTokenId={token_id})",
        )
        if target_wonder is not None:
            for _ in range(40):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                candidates = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action.endswith(f"wonderId={target_wonder})")
                ]
                if candidates:
                    apply_recorded(php, history, candidates[0])
                    break
                preferred = [
                    action for action in legal if action.startswith("discard_building(")
                ]
                apply_recorded(php, history, (preferred or legal)[0])
            else:
                raise AssertionError(f"wonder {target_wonder} was not reachable")
            legal = sorted(php.legal_actions())
            discard = [
                action for action in legal if action.startswith("discard_building(")
            ]
            if not discard:
                raise AssertionError(
                    f"W{target_wonder:02d} did not resume a player turn"
                )
            apply_recorded(php, history, discard[0])
        return {
            "seed": seed,
            "chance_tape": list(php.chance_tape),
            "history": history,
        }
    finally:
        php.close()


def record_age_end_wonder(wonder_id):
    seed = 1
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    try:
        for entry in wonder_trace(seed)["history"]:
            if entry["state"] == "playerTurn":
                break
            apply_recorded(
                php,
                history,
                php.canonical_action(entry["action"], entry["data"]),
            )

        for _ in range(80):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if state["phase"] == "player_turn":
                remaining = sum(
                    material["kind"] == "building"
                    and material["zone"] == "draft_pool"
                    and material["position"] // 1000 == state["tracks"]["age"]
                    for material in state["materials"]
                )
                target = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action.endswith(f"wonderId={wonder_id})")
                ]
                if remaining == 1:
                    if not target:
                        raise AssertionError(
                            f"last Age-I card is not a legal foundation for W{wonder_id:02d}"
                        )
                    apply_recorded(php, history, target[0])
                    break
                legal = [
                    action for action in legal if action.startswith("discard_building(")
                ]
            apply_recorded(php, history, legal[0])
        else:
            raise AssertionError(f"W{wonder_id:02d} did not reach the last Age-I card")

        for _ in range(24):
            state = php.canonical_state()
            if state["phase"] == "select_start_player" and state["tracks"]["age"] == 2:
                break
            apply_recorded(php, history, sorted(php.legal_actions())[0])
        else:
            raise AssertionError(f"W{wonder_id:02d} did not finish its nested age-end chain")
        return {
            "seed": seed,
            "chance_tape": list(php.chance_tape),
            "history": history,
        }
    finally:
        php.close()


def replay(trace):
    php = PhpAdapter(ROOT).start_replaying(trace["seed"], trace["chance_tape"])
    cpp = CppAdapter().start(trace["chance_tape"])
    transitions = []
    try:
        for action in trace["history"]:
            before = php.canonical_state()
            if before != cpp.canonical_state():
                raise AssertionError(f"state differs before {action}")
            if php.legal_actions() != cpp.legal_actions():
                raise AssertionError(f"legal actions differ before {action}")
            for player in range(2):
                if php.observe(player) != cpp.observe(player):
                    raise AssertionError(f"player {player} observation differs before {action}")
            events = php.apply_action(action)
            cpp.apply_action(action, events)
            after = php.canonical_state()
            if after != cpp.canonical_state():
                raise AssertionError(f"state differs after {action}")
            transitions.append((action, before, after))
        if php.chance_cursor != cpp.chance_cursor:
            raise AssertionError("chance cursors differ")
        return transitions
    finally:
        php.close()


def material(state, kind, material_id):
    return next(
        item
        for item in state["materials"]
        if item["kind"] == kind and item["id"] == material_id
    )


def wonder_id(action):
    match = re.search(r"wonderId=(\d+)", action)
    if not match:
        raise AssertionError(f"action has no wonder id: {action}")
    return int(match.group(1))


class WonderCrossContractsDiffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.theology_non_extra = replay(record_progress_wonder(11, 9, 1))
        cls.theology_extra = replay(record_progress_wonder(11, 9, 10))
        cls.architecture = replay(record_progress_wonder(8, 2, 1))
        cls.economy = replay(record_progress_wonder(6, 3, 2))
        cls.age_end = {
            wonder: replay(record_age_end_wonder(wonder)) for wonder in (6, 13, 16)
        }
        cls.seed_10002 = replay(
            {"seed": 10002, **record_trace(ROOT, 10002, 0)}
        )
        cls.seed_10001 = replay(
            {"seed": 10001, **record_trace(ROOT, 10001, 1)}
        )

    def transition(self, transitions, prefix, suffix=None):
        return next(
            (action, before, after)
            for action, before, after in transitions
            if action.startswith(prefix) and (suffix is None or action.endswith(suffix))
        )

    def boxed_eighth(self, transitions):
        for action, before, after in transitions:
            if not action.startswith("construct_wonder("):
                continue
            constructed = sum(
                "constructed" in item["flags"]
                for item in before["materials"]
                if item["kind"] == "wonder"
            )
            if constructed != 6:
                continue
            moved = [
                item["id"]
                for item in before["materials"]
                if item["kind"] == "wonder"
                and item["zone"] == "player_area"
                and material(after, "wonder", item["id"])["zone"] == "box"
            ]
            self.assertEqual(len(moved), 1, action)
            return moved[0]
        self.fail("trace never constructed a seventh wonder")

    def test_seventh_wonder_boxes_the_eighth_from_legal_isis_path(self):
        action, before, after = self.transition(
            self.seed_10002, "construct_wonder(", "wonderId=13)"
        )
        self.assertEqual(
            sum("constructed" in material["flags"] for material in before["materials"] if material["kind"] == "wonder"),
            6,
        )
        self.assertEqual(before["phase"], "construct_wonder_with_discarded_building")
        moved = [
            item["id"]
            for item in before["materials"]
            if item["kind"] == "wonder"
            and item["id"] != 13
            and item["zone"] == "player_area"
            and material(after, "wonder", item["id"])["zone"] == "box"
        ]
        self.assertEqual(len(moved), 1, action)
        index = next(
            index
            for index, transition in enumerate(self.seed_10002)
            if transition[0] == action
        )
        self.assertFalse(
            any(
                candidate.startswith("construct_wonder(")
                and candidate.endswith(f"wonderId={moved[0]})")
                for candidate, _, _ in self.seed_10002[index + 1 :]
            )
        )

    def test_theology_grants_one_extra_turn_to_non_extra_wonder(self):
        _, before, after = self.transition(
            self.theology_non_extra, "construct_wonder(", "wonderId=1)"
        )
        actor = before["actor"]
        self.assertEqual(material(before, "progress_token", 9)["owner"], actor)
        self.assertEqual(after["actor"], actor)
        self.assertIn("constructed", material(after, "wonder", 1)["flags"])
        index = next(
            index
            for index, (action, _, _) in enumerate(self.theology_non_extra)
            if action.startswith("construct_wonder(") and action.endswith("wonderId=1)")
        )
        action, _, consumed = self.theology_non_extra[index + 1]
        self.assertTrue(action.startswith("discard_building("), action)
        self.assertEqual(consumed["actor"], 1 - actor)

    def test_theology_does_not_stack_a_second_extra_turn(self):
        _, before, after = self.transition(
            self.theology_extra, "construct_wonder(", "wonderId=10)"
        )
        actor = before["actor"]
        self.assertEqual(material(before, "progress_token", 9)["owner"], actor)
        self.assertEqual(after["actor"], actor)
        index = next(
            index
            for index, (action, _, _) in enumerate(self.theology_extra)
            if action.startswith("construct_wonder(") and action.endswith("wonderId=10)")
        )
        action, _, consumed = self.theology_extra[index + 1]
        self.assertTrue(action.startswith("discard_building("), action)
        self.assertEqual(consumed["actor"], 1 - actor)

    def assert_age_end_nested(self, wonder, phase):
        transitions = self.age_end[wonder]
        _, before, after = self.transition(
            transitions, "construct_wonder(", f"wonderId={wonder})"
        )
        self.assertEqual(before["tracks"]["age"], 1)
        self.assertEqual(after["phase"], phase)
        self.assertEqual(after["actor"], before["actor"])
        final = transitions[-1][2]
        self.assertEqual(final["tracks"]["age"], 2)
        self.assertEqual(final["phase"], "select_start_player")

    def test_age_end_waits_for_private_choice_then_drops_extra_turn(self):
        self.assert_age_end_nested(6, "choose_progress_token_from_box")

    def test_age_end_waits_for_conspiracy_then_drops_extra_turn(self):
        self.assert_age_end_nested(13, "trigger_unprepared_conspiracy")

    def test_age_end_waits_for_divinity_then_drops_extra_turn(self):
        self.assert_age_end_nested(16, "choose_divinity_deck")

    def test_architecture_discounted_payment_enters_wonder_effect_chain(self):
        _, before, after = self.transition(
            self.architecture, "construct_wonder(", "wonderId=1)"
        )
        actor = before["actor"]
        self.assertEqual(material(before, "progress_token", 2)["owner"], actor)
        self.assertEqual(
            before["players"][actor]["coins"] - after["players"][actor]["coins"],
            4,
        )
        self.assertIn("constructed", material(after, "wonder", 1)["flags"])
        foundation = next(
            item
            for item in after["materials"]
            if item["kind"] == "building"
            and item["zone"] == "wonder_foundation"
            and item["position"] == 1
        )
        self.assertEqual(foundation["owner"], actor)

    def test_economy_trade_transfer_enters_wonder_effect_chain(self):
        _, before, after = self.transition(
            self.economy, "construct_wonder(", "wonderId=2)"
        )
        actor = before["actor"]
        economy_owner = material(before, "progress_token", 3)["owner"]
        self.assertEqual(economy_owner, 1 - actor)
        self.assertEqual(
            after["players"][economy_owner]["coins"] - before["players"][economy_owner]["coins"],
            8,
        )
        self.assertEqual(
            before["players"][actor]["coins"] - after["players"][actor]["coins"],
            8,
        )
        self.assertIn("constructed", material(after, "wonder", 2)["flags"])

    def test_anubis_removes_only_foundation_and_allows_rebuild(self):
        action, before, after = self.transition(self.seed_10002, "deconstruct_wonder(")
        removed = wonder_id(action)
        before_wonder = material(before, "wonder", removed)
        after_wonder = material(after, "wonder", removed)
        foundation = next(
            item
            for item in before["materials"]
            if item["kind"] == "building"
            and item["zone"] == "wonder_foundation"
            and item["position"] == removed
        )
        self.assertIn("constructed", before_wonder["flags"])
        self.assertEqual(after_wonder["zone"], "player_area")
        self.assertEqual(after_wonder["owner"], before_wonder["owner"])
        self.assertNotIn("constructed", after_wonder["flags"])
        self.assertEqual(material(after, "building", foundation["id"])["zone"], "discard")
        index = next(
            index
            for index, transition in enumerate(self.seed_10002)
            if transition[0] == action
        )
        _, _, rebuilt = next(
            transition
            for transition in self.seed_10002[index + 1 :]
            if transition[0].startswith("construct_wonder(")
            and transition[0].endswith(f"wonderId={removed})")
        )
        self.assertIn("constructed", material(rebuilt, "wonder", removed)["flags"])

    def test_sabotage_boxes_wonder_and_prevents_rebuild(self):
        action, _, after = self.transition(self.seed_10001, "destroy_constructed_wonder(")
        removed = wonder_id(action)
        self.assertEqual(material(after, "wonder", removed)["zone"], "box")
        index = next(
            index for index, transition in enumerate(self.seed_10001) if transition[0] == action
        )
        self.assertFalse(
            any(
                candidate.startswith("construct_wonder(")
                and candidate.endswith(f"wonderId={removed})")
                for candidate, _, _ in self.seed_10001[index + 1 :]
            )
        )

    def test_removal_never_restores_the_eighth_wonder(self):
        for transitions, prefix in (
            (self.seed_10002, "deconstruct_wonder("),
            (self.seed_10001, "destroy_constructed_wonder("),
        ):
            _, before, after = self.transition(transitions, prefix)
            eighth = self.boxed_eighth(transitions)
            self.assertEqual(material(before, "wonder", eighth)["zone"], "box")
            self.assertEqual(material(after, "wonder", eighth)["zone"], "box")


if __name__ == "__main__":
    unittest.main()
