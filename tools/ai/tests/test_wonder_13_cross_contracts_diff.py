import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]
SEED_1_PREFIX = (
    "select_wonder(wonderId=16)",
    "select_wonder(wonderId=12)",
    "select_wonder(wonderId=15)",
    "select_wonder(wonderId=14)",
    "place_influence(chamber=1)",
    "select_wonder(wonderId=6)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=5)",
    "choose_conspire_remnant_position(top=0)",
)
SEED_38_PREFIX = (
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=1)",
    "choose_conspire_remnant_position(top=0)",
    "select_wonder(wonderId=1)",
    "select_wonder(wonderId=6)",
    "select_wonder(wonderId=5)",
    "select_wonder(wonderId=7)",
    "select_wonder(wonderId=16)",
)
SEED_21_PREFIX = (
    "select_wonder(wonderId=11)",
    "select_wonder(wonderId=12)",
    "select_wonder(wonderId=15)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId={conspiracy_id})",
    "choose_conspire_remnant_position(top=0)",
    "select_wonder(wonderId=16)",
    "select_wonder(wonderId=2)",
)
SEED_10002_C11_CHAIN = (
    "select_wonder(wonderId=16)",
    "select_wonder(wonderId=1)",
    "select_wonder(wonderId=4)",
    "select_wonder(wonderId=15)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=11)",
    "choose_conspire_remnant_position(top=0)",
    "select_wonder(wonderId=5)",
    "discard_building(buildingId=11)",
    "discard_building(buildingId=15)",
    "discard_building(buildingId=17)",
    "discard_building(buildingId=2)",
    "choose_and_place_divinity(divinityId=14,space=1)",
    "construct_wonder(buildingId=8,wonderId=13)",
    "trigger_conspiracy(conspiracyId=11)",
    "choose_and_place_divinity(divinityId=10,space=2)",
    "discard_available_card(buildingId=14)",
    "skip_discard_available_card()",
)


def action_argument(action, name, default=None):
    marker = f"{name}="
    if marker not in action:
        return default
    value = action.split(marker, 1)[1].split(",", 1)[0].split(")", 1)[0]
    return default if value == "_" else int(value)


def material(state, kind, material_id):
    return next(
        item
        for item in state["materials"]
        if item["kind"] == kind and item["id"] == material_id
    )


def conspiracy_materials(state):
    return [item for item in state["materials"] if item["kind"] == "conspiracy"]


def apply_recorded(php, history, action):
    legal = php.legal_actions()
    if action not in legal:
        raise AssertionError(
            f"illegal directed action in {php.canonical_state()['phase']}: {action}"
        )
    php.apply_action(action)
    history.append(action)


def trace_result(php, history, **metadata):
    return {
        "seed": metadata.pop("seed"),
        "chance_tape": list(php.chance_tape),
        "history": history,
        **metadata,
    }


def start_with_prefix(seed, prefix):
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    for action in prefix:
        apply_recorded(php, history, action)
    return php, history


def player_owner(state, kind, material_id):
    return material(state, kind, material_id)["owner"]


def discard_action(legal):
    discards = [action for action in legal if action.startswith("discard_building(")]
    if not discards:
        raise AssertionError("directed player turn has no discard action")
    return discards[0]


def record_automatic_selection():
    seed = 4
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    try:
        for action in (
            "select_wonder(wonderId=1)",
            "select_wonder(wonderId=5)",
            "select_wonder(wonderId=8)",
        ):
            apply_recorded(php, history, action)
        automatic_index = len(history) - 1
        if php.canonical_state()["phase"] != "choose_conspiracy":
            raise AssertionError("automatic W13 acquisition did not enter Curia selection")
        apply_recorded(php, history, "choose_conspiracy(conspiracyId=5)")
        apply_recorded(
            php,
            history,
            "choose_conspire_remnant_position(top=0)",
        )
        return trace_result(
            php,
            history,
            seed=seed,
            automatic_index=automatic_index,
        )
    finally:
        php.close()


def record_transfer_chain():
    seed = 38
    php, history = start_with_prefix(seed, SEED_38_PREFIX)
    owner = player_owner(php.canonical_state(), "wonder", 13)
    prepared = False
    ra_taken = False
    extortion_triggered = False
    ra_take_index = None
    extortion_take_index = None
    try:
        for _ in range(180):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if not legal:
                raise AssertionError(f"transfer trace ended early: {state['terminal']}")
            if state["phase"] == "player_turn":
                prepare = [
                    action
                    for action in legal
                    if action.startswith("prepare_conspiracy(")
                    and action_argument(action, "conspiracyId") == 1
                ]
                ra = [
                    action
                    for action in legal
                    if action.startswith("activate_divinity(")
                    and action_argument(action, "divinityId") == 12
                ]
                trigger = "trigger_conspiracy(conspiracyId=1)"
                if state["actor"] == owner and not prepared and prepare:
                    action = prepare[0]
                    prepared = True
                elif state["actor"] != owner and not ra_taken and ra:
                    action = ra[0]
                elif (
                    state["actor"] == owner
                    and ra_taken
                    and not extortion_triggered
                    and trigger in legal
                ):
                    action = trigger
                    extortion_triggered = True
                else:
                    action = discard_action(legal)
            elif state["phase"] == "choose_and_place_divinity":
                ra = [
                    action
                    for action in legal
                    if action_argument(action, "divinityId") == 12
                ]
                action = (ra or legal)[0]
            elif state["phase"] == "take_unconstructed_wonder":
                action = "take_unconstructed_wonder(wonderId=13)"
                if action not in legal:
                    raise AssertionError("W13 is not a legal transfer target")
                if not ra_taken:
                    ra_take_index = len(history)
                    ra_taken = True
                else:
                    extortion_take_index = len(history)
                    apply_recorded(php, history, action)
                    return trace_result(
                        php,
                        history,
                        seed=seed,
                        owner=owner,
                        manual_index=0,
                        ra_take_index=ra_take_index,
                        extortion_take_index=extortion_take_index,
                    )
            elif state["phase"] == "select_start_player":
                wanted = 1 - owner if not ra_taken else owner
                candidates = [
                    action for action in legal if f"playerId={wanted}" in action
                ]
                action = (candidates or legal)[0]
            elif state["phase"] == "move_influence":
                skips = [action for action in legal if action.startswith("skip_")]
                action = (skips or legal)[0]
            else:
                action = legal[0]
            apply_recorded(php, history, action)
        raise AssertionError("Ra and Extortion did not complete their legal transfers")
    finally:
        php.close()


def record_simple_construction(mode):
    seed = 1
    php, history = start_with_prefix(seed, SEED_1_PREFIX)
    owner = player_owner(php.canonical_state(), "wonder", 13)
    prepared = False
    built = False
    construct_index = None
    try:
        for _ in range(100):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if not legal:
                raise AssertionError(f"construction trace ended early: {state['terminal']}")
            if state["phase"] == "player_turn":
                prepare = [
                    action
                    for action in legal
                    if action.startswith("prepare_conspiracy(")
                    and action_argument(action, "conspiracyId") == 5
                ]
                construct = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action_argument(action, "wonderId") == 13
                ]
                if mode == "prepared" and state["actor"] == owner and not prepared and prepare:
                    action = prepare[0]
                    prepared = True
                elif state["actor"] == owner and construct:
                    action = construct[0]
                    built = True
                    construct_index = len(history)
                elif built:
                    return trace_result(
                        php,
                        history,
                        seed=seed,
                        owner=owner,
                        construct_index=construct_index,
                    )
                else:
                    action = discard_action(legal)
            elif state["phase"] == "trigger_unprepared_conspiracy":
                if mode == "skip":
                    action = "skip_trigger_unprepared_conspiracy()"
                elif mode == "trigger":
                    action = "trigger_conspiracy(conspiracyId=5)"
                else:
                    raise AssertionError("prepared C5 should skip the dedicated state")
            elif state["phase"] == "lock_progress_token":
                action = legal[0]
            else:
                action = legal[0]
            apply_recorded(php, history, action)
        raise AssertionError(f"W13 construction mode did not finish: {mode}")
    finally:
        php.close()


def record_two_conspiracies(trigger_prepared):
    seed = 38
    php, history = start_with_prefix(seed, SEED_38_PREFIX)
    owner = player_owner(php.canonical_state(), "wonder", 13)
    prepared = False
    acquired = False
    prepared_triggered = False
    built = False
    unprepared_triggered = False
    construct_index = None
    prepared_trigger_index = None
    unprepared_trigger_index = None
    try:
        for _ in range(180):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if not legal:
                raise AssertionError(f"two-conspiracy trace ended early: {state['terminal']}")
            if state["phase"] == "player_turn":
                prepare = [
                    action
                    for action in legal
                    if action.startswith("prepare_conspiracy(")
                    and action_argument(action, "conspiracyId") == 1
                ]
                conspirators = [
                    action
                    for action in legal
                    if action.startswith("construct_building(")
                    and 81 <= action_argument(action, "buildingId") <= 86
                ]
                construct = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action_argument(action, "wonderId") == 13
                ]
                trigger = "trigger_conspiracy(conspiracyId=1)"
                if state["actor"] == owner and not prepared and prepare:
                    action = prepare[0]
                    prepared = True
                elif state["actor"] == owner and prepared and not acquired and conspirators:
                    action = conspirators[0]
                elif (
                    trigger_prepared
                    and state["actor"] == owner
                    and acquired
                    and not prepared_triggered
                    and trigger in legal
                    and construct
                ):
                    action = trigger
                    prepared_triggered = True
                    prepared_trigger_index = len(history)
                elif state["actor"] == owner and acquired and not built and construct:
                    action = construct[0]
                    built = True
                    construct_index = len(history)
                elif built and (not trigger_prepared or unprepared_triggered):
                    return trace_result(
                        php,
                        history,
                        seed=seed,
                        owner=owner,
                        construct_index=construct_index,
                        prepared_trigger_index=prepared_trigger_index,
                        unprepared_trigger_index=unprepared_trigger_index,
                    )
                else:
                    action = discard_action(legal)
            elif state["phase"] == "choose_conspirator_action":
                action = "conspire()"
            elif state["phase"] == "choose_conspiracy":
                action = "choose_conspiracy(conspiracyId=4)"
                acquired = True
            elif state["phase"] == "choose_conspire_remnant_position":
                action = legal[0]
            elif state["phase"] == "take_unconstructed_wonder":
                candidates = [
                    action
                    for action in legal
                    if action_argument(action, "wonderId") != 13
                ]
                action = (candidates or legal)[0]
            elif state["phase"] == "trigger_unprepared_conspiracy":
                if trigger_prepared:
                    action = "trigger_conspiracy(conspiracyId=4)"
                    unprepared_triggered = True
                    unprepared_trigger_index = len(history)
                else:
                    action = "skip_trigger_unprepared_conspiracy()"
            elif state["phase"] in (
                "discard_available_card_required",
                "discard_available_card_optional",
            ):
                discards = [
                    action
                    for action in legal
                    if action.startswith("discard_available_card(")
                ]
                action = (discards or legal)[0]
            elif state["phase"] == "move_influence":
                skips = [action for action in legal if action.startswith("skip_")]
                action = (skips or legal)[0]
            elif state["phase"] == "select_start_player":
                wanted = [action for action in legal if f"playerId={owner}" in action]
                action = (wanted or legal)[0]
            else:
                action = legal[0]
            apply_recorded(php, history, action)
        raise AssertionError("two-conspiracy W13 path did not finish")
    finally:
        php.close()


def record_usefulness(conspiracy_id):
    seed = 21
    prefix = tuple(
        action.format(conspiracy_id=conspiracy_id) for action in SEED_21_PREFIX
    )
    php, history = start_with_prefix(seed, prefix)
    owner = player_owner(php.canonical_state(), "wonder", 13)
    construct_index = None
    trigger_index = None
    triggered = False
    try:
        for _ in range(100):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if not legal:
                raise AssertionError(f"usefulness trace ended early: {state['terminal']}")
            if state["phase"] == "player_turn":
                construct = [
                    action
                    for action in legal
                    if action.startswith("construct_wonder(")
                    and action_argument(action, "wonderId") == 13
                ]
                if not triggered and state["actor"] == owner and construct_index is None and construct:
                    action = construct[0]
                    construct_index = len(history)
                elif triggered:
                    return trace_result(
                        php,
                        history,
                        seed=seed,
                        owner=owner,
                        conspiracy_id=conspiracy_id,
                        construct_index=construct_index,
                        trigger_index=trigger_index,
                    )
                else:
                    action = discard_action(legal)
            elif state["phase"] == "trigger_unprepared_conspiracy":
                action = f"trigger_conspiracy(conspiracyId={conspiracy_id})"
                trigger_index = len(history)
                triggered = True
            else:
                action = legal[0]
            apply_recorded(php, history, action)
        raise AssertionError(f"C{conspiracy_id} usefulness path did not finish")
    finally:
        php.close()


def record_curia_reveal_discard_chain():
    php = PhpAdapter(ROOT).start_recording(10002)
    history = []
    try:
        for action in SEED_10002_C11_CHAIN:
            apply_recorded(php, history, action)
        return trace_result(
            php,
            history,
            seed=10002,
            trigger_index=14,
            divinity_index=15,
            required_discard_index=16,
            optional_skip_index=17,
        )
    finally:
        php.close()


def assert_boundary(php, cpp, context):
    php_state = php.canonical_state()
    if php.chance_cursor != cpp.chance_cursor:
        raise AssertionError(f"chance cursor differs {context}")
    if php_state != cpp.canonical_state():
        raise AssertionError(f"canonical state differs {context}")
    php_legal = php.legal_actions()
    if php_legal != cpp.legal_actions():
        raise AssertionError(f"legal actions differ {context}")
    for player in range(2):
        if php.observe(player) != cpp.observe(player):
            raise AssertionError(f"player {player} observation differs {context}")
    return php_state, php_legal


def replay(trace):
    php = PhpAdapter(ROOT).start_replaying(trace["seed"], trace["chance_tape"])
    cpp = CppAdapter().start(trace["chance_tape"])
    transitions = []
    try:
        for step, action in enumerate(trace["history"]):
            before, legal_before = assert_boundary(php, cpp, f"before step {step}")
            if action not in legal_before:
                raise AssertionError(f"recorded action is illegal at step {step}: {action}")
            events = php.apply_action(action)
            cpp.apply_action(action, events)
            after, legal_after = assert_boundary(php, cpp, f"after step {step}")
            transitions.append((action, before, after, legal_before, legal_after))
        final = assert_boundary(php, cpp, "at final boundary")
        if php.chance_cursor != len(trace["chance_tape"]):
            raise AssertionError("recorded chance tape was not fully consumed")
        return transitions, final
    finally:
        php.close()


class Wonder13CrossContractsDiffTest(unittest.TestCase):
    def test_W13_curia_reveal_precedes_C11_discard_match(self):
        trace = record_curia_reveal_discard_chain()
        transitions, (final_state, _) = replay(trace)

        after_trigger = transitions[trace["trigger_index"]][2]
        self.assertEqual(after_trigger["phase"], "choose_and_place_divinity")
        self.assertEqual(
            after_trigger["pending"],
            [
                "discard_available_card_optional",
                "discard_available_card_optional",
                "move_influence",
                "turn_end",
            ],
        )

        after_divinity = transitions[trace["divinity_index"]][2]
        self.assertEqual(after_divinity["phase"], "discard_available_card_required")
        required_legal = transitions[trace["divinity_index"]][4]
        self.assertIn(
            "discard_available_card(buildingId=14)",
            required_legal,
        )
        self.assertNotIn("skip_discard_available_card()", required_legal)

        after_required = transitions[trace["required_discard_index"]][2]
        self.assertEqual(after_required["phase"], "discard_available_card_optional")
        self.assertIn(
            "skip_discard_available_card()",
            transitions[trace["required_discard_index"]][4],
        )

        self.assertEqual(
            transitions[trace["optional_skip_index"]][2]["phase"],
            "player_turn",
        )
        self.assertEqual(final_state["phase"], "player_turn")

    def test_W13_selection_acquisition_modes_match(self):
        automatic_trace = record_automatic_selection()
        automatic, _ = replay(automatic_trace)
        action, before, after, _, _ = automatic[automatic_trace["automatic_index"]]
        self.assertEqual(action, "select_wonder(wonderId=8)")
        self.assertEqual(material(before, "wonder", 13)["zone"], "selection")
        self.assertEqual(material(after, "wonder", 13)["zone"], "player_area")
        self.assertEqual(material(after, "wonder", 13)["owner"], 0)
        self.assertEqual(after["phase"], "choose_conspiracy")
        self.assertNotIn("select_wonder(wonderId=13)", automatic_trace["history"])

        transfer_trace = record_transfer_chain()
        transfers, _ = replay(transfer_trace)
        manual = transfers[transfer_trace["manual_index"]]
        self.assertEqual(manual[0], "select_wonder(wonderId=13)")
        self.assertEqual(manual[2]["phase"], "choose_conspiracy")
        for key in ("ra_take_index", "extortion_take_index"):
            _, transfer_before, transfer_after, _, _ = transfers[transfer_trace[key]]
            self.assertEqual(
                conspiracy_materials(transfer_before),
                conspiracy_materials(transfer_after),
            )
            self.assertNotEqual(transfer_after["phase"], "choose_conspiracy")
            self.assertFalse(
                any(
                    item["kind"] == "conspiracy" and item["zone"] == "selection"
                    for item in transfer_after["materials"]
                )
            )
        ra = transfers[transfer_trace["ra_take_index"]]
        extortion = transfers[transfer_trace["extortion_take_index"]]
        self.assertNotEqual(
            material(ra[1], "wonder", 13)["owner"],
            material(ra[2], "wonder", 13)["owner"],
        )
        self.assertEqual(
            material(extortion[2], "wonder", 13)["owner"],
            transfer_trace["owner"],
        )

    def test_W13_construction_options_match(self):
        skip_trace = record_simple_construction("skip")
        skip, (skip_final, _) = replay(skip_trace)
        skip_construct = skip[skip_trace["construct_index"]]
        self.assertEqual(skip_construct[2]["phase"], "trigger_unprepared_conspiracy")
        self.assertEqual(
            skip_construct[4],
            {
                "skip_trigger_unprepared_conspiracy()",
                "trigger_conspiracy(conspiracyId=5)",
            },
        )
        self.assertIn("skip_trigger_unprepared_conspiracy()", skip_trace["history"])
        self.assertEqual(skip_final["phase"], "player_turn")

        trigger_trace = record_simple_construction("trigger")
        trigger, (trigger_final, _) = replay(trigger_trace)
        self.assertIn("trigger_conspiracy(conspiracyId=5)", trigger_trace["history"])
        self.assertTrue(
            any(action.startswith("lock_progress_token(") for action in trigger_trace["history"])
        )
        self.assertIn("triggered", material(trigger_final, "conspiracy", 5)["flags"])
        self.assertEqual(trigger_final["phase"], "player_turn")
        self.assertEqual(trigger[trigger_trace["construct_index"]][2]["phase"], "trigger_unprepared_conspiracy")

        prepared_trace = record_simple_construction("prepared")
        prepared, (prepared_final, _) = replay(prepared_trace)
        prepared_construct = prepared[prepared_trace["construct_index"]]
        self.assertIn("prepared", material(prepared_construct[1], "conspiracy", 5)["flags"])
        self.assertNotEqual(
            prepared_construct[2]["phase"],
            "trigger_unprepared_conspiracy",
        )
        self.assertFalse(
            any(state[2]["phase"] == "trigger_unprepared_conspiracy" for state in prepared)
        )
        self.assertEqual(prepared_final["phase"], "player_turn")
        self.assertEqual(prepared_final["actor"], prepared_trace["owner"])

        exclusion_trace = record_two_conspiracies(False)
        exclusion, _ = replay(exclusion_trace)
        exclusion_construct = exclusion[exclusion_trace["construct_index"]]
        self.assertIn("prepared", material(exclusion_construct[2], "conspiracy", 1)["flags"])
        self.assertNotIn("trigger_conspiracy(conspiracyId=1)", exclusion_construct[4])
        self.assertIn("trigger_conspiracy(conspiracyId=4)", exclusion_construct[4])

    def test_W13_prepared_then_unprepared_match(self):
        trace = record_two_conspiracies(True)
        transitions, (final_state, _) = replay(trace)
        prepared = trace["prepared_trigger_index"]
        constructed = trace["construct_index"]
        unprepared = trace["unprepared_trigger_index"]
        self.assertLess(prepared, constructed)
        self.assertLess(constructed, unprepared)
        self.assertEqual(
            [
                action
                for action in trace["history"][prepared : constructed + 1]
                if action.startswith(("construct_wonder(", "discard_building("))
            ],
            [trace["history"][constructed]],
        )
        construct_transition = transitions[constructed]
        self.assertIn("triggered", material(construct_transition[2], "conspiracy", 1)["flags"])
        self.assertNotIn("trigger_conspiracy(conspiracyId=1)", construct_transition[4])
        self.assertIn("trigger_conspiracy(conspiracyId=4)", construct_transition[4])
        self.assertIn("triggered", material(final_state, "conspiracy", 1)["flags"])
        self.assertIn("triggered", material(final_state, "conspiracy", 4)["flags"])
        self.assertEqual(final_state["phase"], "player_turn")
        self.assertEqual(final_state["actor"], trace["owner"])

    def test_W13_usefulness_adjudication_match(self):
        for conspiracy_id in (13, 16):
            with self.subTest(conspiracy_id=conspiracy_id):
                trace = record_usefulness(conspiracy_id)
                transitions, (final_state, _) = replay(trace)
                construction = transitions[trace["construct_index"]]
                dedicated_state = construction[2]
                dedicated_legal = construction[4]
                opponent = 1 - trace["owner"]
                self.assertIn(
                    f"trigger_conspiracy(conspiracyId={conspiracy_id})",
                    dedicated_legal,
                )
                self.assertIn("skip_trigger_unprepared_conspiracy()", dedicated_legal)
                if conspiracy_id == 13:
                    self.assertFalse(
                        any(
                            item["kind"] == "building"
                            and item["zone"] == "player_area"
                            and item["owner"] == opponent
                            for item in dedicated_state["materials"]
                        )
                    )
                else:
                    self.assertFalse(
                        any(
                            item["kind"] == "wonder"
                            and item["owner"] == opponent
                            and "constructed" in item["flags"]
                            for item in dedicated_state["materials"]
                        )
                    )
                self.assertIn(
                    "triggered",
                    material(final_state, "conspiracy", conspiracy_id)["flags"],
                )
                self.assertEqual(final_state["phase"], "player_turn")


if __name__ == "__main__":
    unittest.main()
