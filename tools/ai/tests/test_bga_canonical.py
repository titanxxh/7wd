import tempfile
import unittest
from pathlib import Path

from tools.ai.bga_canonical import (
    _anonymous_ids,
    _freeze_splits,
    _load_capture_paths,
    _progress_selection,
    _training_trajectory_hash,
    action_candidates,
    canonical_json,
    decision_stream,
    engine_seat_map,
    inspect_capture,
    semantic_hash,
)


def fixture():
    state = {
        "id": 5,
        "name": "selectWonder",
        "possibleactions": ["actionSelectWonder"],
        "active_player": 1,
        "args": {},
    }
    return {
        "kind": "seven-wonders-duel-bga-replay",
        "schema_version": 1,
        "players": [
            {"local_id": 1, "name": "private-a"},
            {"local_id": 2, "name": "private-b"},
        ],
        "integrity": {"gamelogs_sha256": "0" * 64},
        "result": {"victory": "civilian"},
        "replay": {
            "initial_states": {
                "1": {"gamestates": {"5": state}},
                "2": {"gamestates": {"5": state}},
            },
            "packets": [
                {
                    "packet_id": 1,
                    "move_id": 1,
                    "scope": "table",
                    "notifications": [{"type": "gameStateChange", "args": state}],
                },
                {
                    "packet_id": 2,
                    "move_id": 2,
                    "scope": "table",
                    "notifications": [
                        {"type": "wonderSelected", "args": {"wonderId": 7}},
                        {"type": "gameStateChange", "args": {**state, "active_player": 2}},
                    ],
                },
            ],
        },
    }


class BgaCanonicalTest(unittest.TestCase):
    def test_ordered_notification_maps_to_one_canonical_candidate(self):
        capture = fixture()
        decision = decision_stream(capture)[0]
        controller, candidates = action_candidates(decision, capture)

        self.assertEqual(controller, "actionSelectWonder")
        self.assertEqual(
            [candidate["canonical_action"] for candidate in candidates],
            ["select_wonder(wonderId=7)"],
        )
        self.assertEqual(
            semantic_hash({"decision": candidates[0]["action_id"]}),
            semantic_hash({"decision": candidates[0]["action_id"]}),
        )

    def test_inspection_uses_canonical_seat_and_omits_identity(self):
        result = canonical_json(inspect_capture(fixture()))

        self.assertIn('"actor":0', result)
        self.assertNotIn("private-a", result)
        self.assertNotIn("private-b", result)

    def test_engine_seat_uses_first_decision_not_replay_ui_actor(self):
        capture = fixture()
        capture["replay"]["initial_states"]["1"]["gamestate"] = {
            "active_player": 2,
        }

        self.assertEqual(
            engine_seat_map(capture, [{"active_seat": 1}]),
            {1: 0, 2: 1},
        )

    def test_enki_progress_selection_accepts_both_archive_shapes(self):
        decisions = (
            {
                "active_seat": 1,
                "views": {
                    1: {
                        "args": {
                            "divinitiesSituation": {
                                "spaces": {
                                    "5": {"enkiProgressTokenIds": [1, 13]}
                                }
                            }
                        }
                    }
                },
            },
            {
                "active_seat": 1,
                "views": {
                    1: {
                        "args": {
                            "_private": {
                                "enkiProgressTokenIds": [5, 14]
                            }
                        }
                    }
                },
            },
        )

        self.assertEqual(_progress_selection(decisions[0]), [1, 13])
        self.assertEqual(_progress_selection(decisions[1]), [5, 14])

    def test_corpus_split_is_anonymous_grouped_and_nested(self):
        salt = b"x" * 32
        first = _anonymous_ids(salt, 42, (9, 2))
        reversed_players = _anonymous_ids(salt, 42, (2, 9))
        self.assertEqual(first, reversed_players)
        self.assertNotEqual(first["game_id"], "42")

        games = [
            {
                "game_id": f"{index:064x}",
                "group_id": f"{index // 2:064x}",
            }
            for index in range(160)
        ]
        split = _freeze_splits(games, {games[0]["game_id"]})

        self.assertEqual(split["assignment"][games[0]["game_id"]], "bc_train")
        self.assertEqual(split["assignment"][games[1]["game_id"]], "bc_train")
        self.assertEqual(len(split["bc_holdout"]), 16)
        self.assertEqual(len(split["subsets"]["32"]), 32)
        self.assertEqual(len(split["subsets"]["128"]), 128)
        self.assertLessEqual(
            set(split["subsets"]["32"]),
            set(split["subsets"]["128"]),
        )
        self.assertLessEqual(
            set(split["subsets"]["128"]),
            set(split["subsets"]["all"]),
        )

    def test_training_trajectory_ignores_synthetic_payment_choice(self):
        expert = {
            "source_decision_index": 0,
            "subdecision": "actionConstructBuilding",
            "actor": 0,
            "information_state": (0, 1),
            "legal_action_ids": (1, 2),
            "expert_action_id": 1,
        }
        left = [
            expert,
            {
                **expert,
                "subdecision": "choose_payment_symbol",
                "expert_action_id": 3,
            },
        ]
        right = [
            expert,
            {
                **expert,
                "subdecision": "choose_payment_symbol",
                "expert_action_id": 4,
            },
        ]

        self.assertEqual(
            _training_trajectory_hash(left),
            _training_trajectory_hash(right),
        )

    def test_decree_layout_keeps_moved_reveal_on_its_setup_chamber(self):
        from tools.ai.bga_canonical import _decree_setup_layout

        initial = {
            "decreesSituation": [
                {"id": "11", "location_arg": "11"},
                {"id": 17, "location_arg": "21"},
                {"id": "7", "location_arg": "31"},
                {"id": 17, "location_arg": "41"},
                {"id": "6", "location_arg": "51"},
                {"id": 17, "location_arg": "61"},
            ]
        }

        def reveal(action, chambers):
            return {
                "effects": [
                    {
                        "type": "decreeReveal",
                        "args": {
                            "senateAction": {
                                "action": action,
                                "chambers": chambers,
                            }
                        },
                    }
                ]
            }

        decisions = [
            reveal("place", {"6": {"revealDecrees": [
                {"position": "61", "id": 14}]}}),
            reveal("place", {"4": {"revealDecrees": [
                {"position": "41", "id": 2}]}}),
            reveal("move_decree", {
                "2": {"revealDecrees": []},
                "6": {"revealDecrees": [{"position": "62", "id": "5"}]},
            }),
        ]

        layout = _decree_setup_layout(initial, decisions, reverse=False)

        self.assertEqual(layout[6], 14)
        self.assertEqual(layout[4], 2)
        self.assertEqual(layout[2], 5)
        self.assertEqual(layout[1], 11)
        self.assertEqual(layout[3], 7)
        self.assertEqual(layout[5], 6)

    def test_draft_constraints_use_effect_discards_of_hidden_cards(self):
        from tools.ai.bga_canonical import _draft_constraints

        decisions = [
            {
                "views": {},
                "effects": [
                    {
                        "type": "discardBuilding",
                        "args": {
                            "buildingId": 57,
                            "buildingRow": 2,
                            "buildingColumn": 9,
                            "draftpool": {"age": "3", "cards": []},
                        },
                    }
                ],
            }
        ]

        layouts, _, _, _, _ = _draft_constraints(decisions, reverse=False)

        self.assertEqual(layouts[3][(2, 9)], 57)

    def test_progress_selection_prefers_private_box_over_enki_spaces(self):
        from tools.ai.bga_canonical import _progress_selection

        decision = {
            "active_seat": 1,
            "views": {
                1: {
                    "args": {
                        "divinitiesSituation": {
                            "spaces": {
                                "4": {"enkiProgressTokenIds": [4, 12]},
                            }
                        },
                        "_private": {
                            "progressTokensFromBox": {
                                "6": {"id": "6", "location_arg": "0"},
                                "14": {"id": "14", "location_arg": "1"},
                                "3": {"id": "3", "location_arg": "2"},
                            }
                        },
                    }
                }
            },
        }

        self.assertEqual(_progress_selection(decision, scope=26), [6, 14, 3])
        self.assertEqual(_progress_selection(decision), [4, 12])

    def test_draft_constraints_keep_boxed_buildings_out_of_the_pyramid(self):
        from tools.ai.bga_canonical import _draft_constraints

        decisions = [
            {
                "views": {
                    1: {
                        "args": {
                            "_private": {
                                "buildingsFromBox": {
                                    "1": [13, 15, 21],
                                    "2": [36, 42, 46],
                                }
                            }
                        }
                    }
                },
                "effects": [],
            }
        ]

        _, _, _, selected_base, _ = _draft_constraints(decisions, reverse=False)

        self.assertFalse({13, 15, 21} & selected_base[1])
        self.assertFalse({36, 42, 46} & selected_base[2])

    def test_divinity_selection_matches_reversed_engine_order(self):
        from tools.ai.bga_canonical import _divinity_selection_matches

        shown = {
            "9": {"id": "9", "location_arg": "0"},
            "7": {"id": "7", "location_arg": "1"},
        }
        self.assertTrue(
            _divinity_selection_matches(shown, [(1, 7), (2, 9)])
        )
        self.assertFalse(
            _divinity_selection_matches(shown, [(1, 9), (2, 7)])
        )
        self.assertTrue(_divinity_selection_matches(shown, []))
        self.assertTrue(
            _divinity_selection_matches(shown, [(1, 3), (2, 4)])
        )
        single = {"9": {"id": "9", "location_arg": "0"}}
        self.assertTrue(
            _divinity_selection_matches(single, [(1, 9)])
        )

    def test_source_list_does_not_append_new_captures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "1.json").write_text("{}")
            (root / "2.json").write_text("{}")
            source_list = root / "sources.txt"

            first, _ = _load_capture_paths(root, source_list)
            (root / "3.json").write_text("{}")
            repeated, _ = _load_capture_paths(root, source_list)

        self.assertEqual([path.stem for path in first], ["1", "2"])
        self.assertEqual([path.stem for path in repeated], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
