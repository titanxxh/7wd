"""Check visibility and search budgets with a real ONNX worker and PHP deal."""

import copy
import json
import os
import subprocess
import unittest
from unittest.mock import Mock

from serve import EXPERT, decide, load_session


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = load_session(os.environ.get("DINO_MODEL_DIR", "artifacts/local-play/models/dinoboard"))
        bootstrap = subprocess.check_output(
            ["php", "local/php/BgaRuntime.php"], text=True,
            input=json.dumps({"type": "bootstrap", "seed": 7, "chance": {"mode": "record"}, "rulesOnly": True}))
        chance = json.loads(bootstrap)["snapshot"]["chance"]
        cls.request = {
            "request_id": "replay",
            "game_action_registry_version": 1,
            "game_action_registry_sha256": "9bc81570c4362c352d2e6a39c7174bdbfc3b0b2d5213cdcaec062fcc388751f3",
            "chance_scope_registry_version": 1,
            "chance_scope_registry_sha256": "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0",
            "chance_tape": chance["tape"][:chance["cursor"]], "root_seed": 7,
            "ai_seat": 0, "decision_index": 7,
            "history": [
                "select_wonder(wonderId=2)", "select_wonder(wonderId=4)", "select_wonder(wonderId=11)",
                "select_wonder(wonderId=8)", "select_wonder(wonderId=7)", "select_wonder(wonderId=16)",
                "discard_building(buildingId=5)", "construct_building(buildingId=17)",
                "discard_building(buildingId=2)", "choose_and_place_divinity(divinityId=1,space=1)",
                "construct_building(buildingId=3)", "discard_building(buildingId=16)",
                "construct_building(buildingId=81)", "conspire()", "choose_conspiracy(conspiracyId=15)",
                "choose_conspire_remnant_position(top=0)",
            ],
        }

    def search(self, request):
        root = self.session.local_replay(request, [])
        self.assertTrue(root["next_atoms"])
        result = self.session.get_ai_action(**EXPERT)
        self.assertEqual(result["stats"]["simulations"], 100)
        return result["action"], result["stats"]

    def test_budget_per_choice_and_request(self):
        # Placing a divinity requires two searches, one for the slot and one for the card.
        placement = dict(self.request, decision_index=5, history=self.request["history"][:9])
        session = Mock(wraps=self.session)
        result = decide(session, dict(placement, simulations=1, world_cap=0))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["simulations"], 1)
        self.assertEqual(result["world_cap"], 0)
        self.assertEqual(result["search_count"], 2)
        self.assertEqual(result["total_simulations"], 2)
        result = decide(session, dict(placement, simulations=12, world_cap=8))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["world_cap"], 8)
        first = dict(self.request, decision_index=0, history=[])
        result = decide(session, first)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["simulations"], 100)
        self.assertEqual(result["world_cap"], 32)
        self.assertEqual(result["search_count"], 1)
        self.assertEqual(result["total_simulations"], 100)
        self.assertEqual([call.kwargs["world_cap"] for call in session.get_ai_action.call_args_list],
                         [0, 0, 8, 8, 32])
        validated = decide(self.session, dict(first, simulations=1000, world_cap=1000, validate_only=True))
        self.assertTrue(validated["ok"], validated)
        self.assertEqual(validated["simulations"], 1000)
        self.assertEqual(validated["world_cap"], 1000)
        self.assertEqual(validated["validation"], self.session.local_replay(dict(first, validate_only=True), []))

    def test_forced_move_skips_search(self):
        # The Mausoleum can bring back only the one discarded building.
        history = self.request["history"][:6] + [
            "discard_building(buildingId=2)", "construct_building(buildingId=3)",
            "construct_building(buildingId=5)", "choose_and_place_divinity(divinityId=1,space=1)",
            "construct_building(buildingId=9)", "construct_building(buildingId=17)",
            "construct_building(buildingId=12)", "construct_wonder(buildingId=16,wonderId=5)",
        ]
        result = decide(self.session, dict(self.request, history=history, decision_index=8,
                                           simulations=500, world_cap=1000))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["canonical_action"], "choose_discarded_building(buildingId=2)")
        self.assertEqual(result["simulations"], 500)
        self.assertEqual(result["world_cap"], 1000)
        self.assertEqual(result["search_count"], 0)
        self.assertEqual(result["total_simulations"], 0)

    def test_invalid_budget(self):
        for value in (0, -1, 1001, True, 1.0, "100", None):
            with self.subTest(simulations=value):
                result = decide(self.session, dict(self.request, simulations=value, validate_only=True))
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"]["code"], "invalid_request")

    def test_invalid_world_cap(self):
        for value in (-1, 1001, False, True, 1.0, "32", None):
            with self.subTest(world_cap=value):
                result = decide(self.session, dict(self.request, world_cap=value, validate_only=True))
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"]["code"], "invalid_request")

    def test_private_conspiracy(self):
        other = copy.deepcopy(self.request)
        other["history"][14] = "choose_conspiracy(conspiracyId=16)"
        self.assertEqual(self.search(self.request), self.search(other))

        # Positive control. Once it's the owner's turn, the card must matter.
        def owner(request):
            return dict(request, ai_seat=1, decision_index=9,
                        history=request["history"] + ["discard_building(buildingId=23)"])

        self.assertNotEqual(self.search(owner(self.request)), self.search(owner(other)))

    def test_unseen_layouts(self):
        other = copy.deepcopy(self.request)
        other["root_seed"] += 1
        for age in ("age2", "age3"):
            event, = (e for e in other["chance_tape"] if e["scope"]["location"] == age
                      and e["scope"]["reason"] == "setup_add_senators")
            event["outcome"].reverse()
        self.assertEqual(self.search(self.request), self.search(other))


if __name__ == "__main__":
    unittest.main()
