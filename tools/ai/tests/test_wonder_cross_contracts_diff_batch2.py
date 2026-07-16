import unittest

from tools.ai.rule_diff import PhpAdapter
from tools.ai.run_rule_diff import record_trace
from tools.ai.tests.test_wonder_cross_contracts_diff import (
    ROOT,
    apply_recorded,
    material,
    replay,
    wonder_trace,
)


def record_age_end_senate():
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

        curia_built = False
        for _ in range(80):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if state["phase"] == "player_turn":
                remaining = sum(
                    item["kind"] == "building"
                    and item["zone"] == "draft_pool"
                    and item["position"] // 1000 == 1
                    for item in state["materials"]
                )
                curia = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action.endswith("wonderId=13)")
                ]
                knossos = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action.endswith("wonderId=14)")
                ]
                if remaining == 1:
                    if not curia_built or not knossos:
                        raise AssertionError("W14 was not legal on the final Age-I card")
                    apply_recorded(php, history, knossos[0])
                    break
                if not curia_built and curia:
                    apply_recorded(php, history, curia[0])
                    curia_built = True
                    continue
                discard = [
                    action for action in legal if action.startswith("discard_building(")
                ]
                if not discard:
                    raise AssertionError("discard-only parity path became unavailable")
                apply_recorded(php, history, discard[0])
                continue
            if state["phase"] == "trigger_unprepared_conspiracy":
                skip = next(
                    action
                    for action in legal
                    if action.startswith("skip_trigger_unprepared_conspiracy")
                )
                apply_recorded(php, history, skip)
                continue
            apply_recorded(php, history, legal[0])
        else:
            raise AssertionError("W14 did not reach the last Age-I card")

        if php.canonical_state()["phase"] != "place_influence":
            raise AssertionError("W14 did not enter Senate placement")
        skip = next(
            action
            for action in php.legal_actions()
            if action.startswith("skip_move_influence")
        )
        apply_recorded(php, history, skip)
        if php.canonical_state()["phase"] != "move_influence":
            raise AssertionError("W14 did not enter Senate movement")
        skip = next(
            action
            for action in php.legal_actions()
            if action.startswith("skip_move_influence")
        )
        apply_recorded(php, history, skip)
        state = php.canonical_state()
        if state["tracks"]["age"] != 2 or state["phase"] != "select_start_player":
            raise AssertionError("W14 Senate chain did not finish before Age II")
        return {
            "seed": seed,
            "chance_tape": list(php.chance_tape),
            "history": history,
        }
    finally:
        php.close()


class WonderCrossContractsDiffBatch2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.senate = replay(record_age_end_senate())
        cls.isis = replay(
            {"seed": 10002, **record_trace(ROOT, 10002, 0)}
        )

    def transition(self, transitions, prefix, suffix=None):
        return next(
            (action, before, after)
            for action, before, after in transitions
            if action.startswith(prefix) and (suffix is None or action.endswith(suffix))
        )

    def test_age_end_waits_for_senate_then_drops_extra_turn(self):
        _, before, after = self.transition(
            self.senate, "construct_wonder(", "wonderId=14)"
        )
        remaining = sum(
            item["kind"] == "building"
            and item["zone"] == "draft_pool"
            and item["position"] // 1000 == 1
            for item in before["materials"]
        )
        self.assertEqual(remaining, 1)
        self.assertEqual(after["phase"], "place_influence")
        self.assertEqual(after["actor"], before["actor"])
        final = self.senate[-1][2]
        self.assertEqual(final["tracks"]["age"], 2)
        self.assertEqual(final["phase"], "select_start_player")

    def test_isis_free_payment_enters_wonder_effect_chain(self):
        action, before, after = self.transition(
            self.isis, "construct_wonder(", "wonderId=13)"
        )
        actor = before["actor"]
        self.assertEqual(before["phase"], "construct_wonder_with_discarded_building")
        self.assertEqual(
            after["players"][actor]["coins"] - before["players"][actor]["coins"],
            6,
        )
        self.assertIn("constructed", material(after, "wonder", 13)["flags"])
        foundation = material(after, "building", 31)
        self.assertEqual(foundation["zone"], "wonder_foundation", action)
        self.assertEqual(foundation["position"], 13)
        self.assertEqual(after["actor"], actor)


if __name__ == "__main__":
    unittest.main()
