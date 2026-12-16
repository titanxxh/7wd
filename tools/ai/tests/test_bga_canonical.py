import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.ai.bga_canonical import (
    GOLDEN_SOURCE_DIGESTS,
    SNAPSHOT_FILES,
    SNAPSHOT_SHA256,
    SOURCE_SNAPSHOTS,
    Quarantine,
    _anonymous_ids,
    _file_sha256,
    _freeze_splits,
    _golden_game_ids_for_corpus,
    _load_capture_paths,
    _load_source_snapshot,
    _progress_selection,
    _training_trajectory_hash,
    action_candidates,
    canonical_json,
    decision_stream,
    engine_seat_map,
    inspect_capture,
    semantic_hash,
    write_corpus_bundle,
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

    def test_training_trajectory_folds_totop_action_variants(self):
        from tools.ai.bga_canonical import _from_deck_action_folds

        folds = _from_deck_action_folds()
        self.assertEqual(len(folds), 45)
        self.assertEqual({folds[2298], folds[2299], folds[2300]}, {2298})

        expert = {
            "source_decision_index": 127,
            "subdecision": "actionChooseDivinityFromDeck",
            "actor": 0,
            "information_state": (0, 1),
            "legal_action_ids": (2299, 2300),
        }
        left = [{**expert, "expert_action_id": 2299}]
        right = [{**expert, "expert_action_id": 2300}]
        other = [{**expert, "expert_action_id": 2283, "legal_action_ids": (2283, 2299)}]

        self.assertEqual(
            _training_trajectory_hash(left),
            _training_trajectory_hash(right),
        )
        self.assertNotEqual(
            _training_trajectory_hash(left),
            _training_trajectory_hash(other),
        )

    def test_from_top_cards_shown_ids_map_to_action_classes(self):
        from tools.ai.bga_canonical import _from_top_cards_divinities

        top_cards = _from_top_cards_divinities()
        self.assertEqual(len(top_cards), 15)
        self.assertEqual(sorted(top_cards.values()), list(range(1, 16)))
        self.assertEqual(top_cards[2274], 15)

    def test_marginalized_tensor_masks_deck_divinity_order(self):
        from tools.ai.bga_canonical import (
            DECK_ZONE,
            FROM_DECK_EVENT_KIND,
            TENSOR_EVENT_OFFSET,
            TENSOR_HEADER_WIDTH,
            _marginalized_tensor,
        )

        def tensor(first, second, event_args, zone=DECK_ZONE, kind=FROM_DECK_EVENT_KIND):
            values = [0] * 18134
            base = TENSOR_HEADER_WIDTH
            values[base:base + 6] = [1, first, zone, 1, 2, 0]
            values[base + 6:base + 12] = [1, second, zone, 2, 2, 0]
            event = TENSOR_EVENT_OFFSET
            values[event:event + 14] = [1, 5, 4, kind, 2, *event_args, 0, 0, 0, 0, 0]
            return tuple(values)

        self.assertEqual(
            _marginalized_tensor(tensor(128, 129, (7, 8, 0, 0))),
            _marginalized_tensor(tensor(129, 128, (7, 9, 0, 0))),
        )
        self.assertNotEqual(
            _marginalized_tensor(tensor(128, 129, (7, 8, 0, 0))),
            _marginalized_tensor(tensor(128, 130, (7, 8, 0, 0))),
        )
        self.assertNotEqual(
            _marginalized_tensor(tensor(128, 129, (7, 8, 0, 0), zone=10)),
            _marginalized_tensor(tensor(129, 128, (7, 8, 0, 0), zone=10)),
        )
        self.assertNotEqual(
            _marginalized_tensor(tensor(128, 129, (7, 8, 0, 0), kind=5)),
            _marginalized_tensor(tensor(128, 129, (7, 9, 0, 0), kind=5)),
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

    def test_expert_alignment_exempts_tolerated_skip_decisions(self):
        from tools.ai.bga_canonical import Quarantine, _check_expert_alignment

        samples = [
            {"source_decision_index": 0},
            {"source_decision_index": 2},
        ]

        _check_expert_alignment(samples, 3, [1])
        with self.assertRaises(Quarantine):
            _check_expert_alignment(samples, 3, [])
        with self.assertRaises(Quarantine):
            _check_expert_alignment(samples, 4, [1])
        with self.assertRaises(Quarantine):
            _check_expert_alignment(
                [{"source_decision_index": 0}, {"source_decision_index": 1}],
                3,
                [1],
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

    def test_live_only_corpus_does_not_require_golden_sources(self):
        game_id = "1" * 64
        group_id = "2" * 64
        record = {
            "path": None,
            "table_id": 1,
            "game_id": game_id,
            "group_id": group_id,
            "group_known": True,
            "source_digest": "e" * 64,
            "source_pair": ("a" * 64, "b" * 64),
        }
        split = {
            "assignment": {game_id: "bc_train"},
            "bc_train": (game_id,),
            "bc_holdout": (),
            "train_group_ids": (group_id,),
            "holdout_group_ids": (),
            "golden_group_ids": (),
            "subsets": {"all": (game_id,)},
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture_path = root / "1.json"
            capture_path.write_text("{}", encoding="utf-8")
            record["path"] = capture_path
            with (
                patch(
                    "tools.ai.bga_canonical._load_corpus_salt",
                    return_value=b"x" * 32,
                ),
                patch(
                    "tools.ai.bga_canonical._load_source_snapshot",
                    return_value={
                        "hashes": {},
                        "metadata_rows": 1,
                        "targets": {1},
                    },
                ),
                patch(
                    "tools.ai.bga_canonical._load_capture_paths",
                    return_value=([capture_path], "source-list-sha256"),
                ),
                patch(
                    "tools.ai.bga_canonical._source_record",
                    return_value=record,
                ),
                patch(
                    "tools.ai.bga_canonical._source_integrity_gate",
                    return_value={
                        "verified_bytes": 1,
                        "legacy_revalidated": False,
                    },
                ),
                patch("tools.ai.bga_canonical._eligibility_gate"),
                patch(
                    "tools.ai.bga_canonical.convert_capture",
                    return_value=(
                        [],
                        {
                            "expert_decisions": 0,
                            "terminal": "civilian",
                            "trajectory_sha256": "f" * 64,
                            "completion_witnesses": 1,
                        },
                    ),
                ),
                patch(
                    "tools.ai.bga_canonical._freeze_splits",
                    return_value=split,
                ),
            ):
                manifest = write_corpus_bundle(
                    root,
                    root / "sources.txt",
                    root / "scratch",
                    root / "summary.json",
                    root / "games.csv",
                    root / "targets.txt",
                    root / "salt",
                    root / "output",
                )

        self.assertEqual(manifest["source_audit"]["canonical_admitted"], 1)
        self.assertEqual(manifest["split"]["golden_group_ids"], ())

    def test_requested_golden_source_must_still_be_admitted(self):
        digest = GOLDEN_SOURCE_DIGESTS[0]
        records = [{"source_digest": digest}]

        with self.assertRaisesRegex(
            Quarantine,
            "golden_source_not_admitted",
        ):
            _golden_game_ids_for_corpus(records, [])

        admitted = [{"game_id": "1" * 64, "source_digest": digest}]
        self.assertEqual(
            _golden_game_ids_for_corpus(records, admitted),
            {"1" * 64},
        )


    def _write_snapshot(self, root, rows, targets):
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_text(
            json.dumps({
                "filters": {
                    "game_id": "1266",
                    "pantheon_option_105": "1",
                    "agora_option_110": "1",
                    "table_status": "archive",
                    "abandoned": False,
                    "neutralized": False,
                },
            }),
            encoding="utf-8",
        )
        header = (
            "table_id,player_1_id,player_1_elo_before,player_2_id,"
            "player_2_elo_before,game_end_status\n"
        )
        (root / "games.csv").write_text(
            header + "".join(
                "{table_id},{p1},{e1},{p2},{e2},{status}\n".format(**row)
                for row in rows
            ),
            encoding="utf-8",
        )
        (root / "capture-targets-elo-gt-1800.txt").write_text(
            "".join(f"{value}\n" for value in targets),
            encoding="utf-8",
        )
        return {
            "id": root.name,
            "window": {"from": "2026-01-01T00:00:00.000Z", "to": "2026-02-01T00:00:00.000Z"},
            "sha256": {
                name: _file_sha256(root / name)
                for name in SNAPSHOT_FILES
            },
        }

    @staticmethod
    def _snapshot_row(table_id, elo_1=1900.0, elo_2=1950.0, status="normal_end"):
        return {
            "table_id": table_id,
            "p1": 11,
            "e1": elo_1,
            "p2": 22,
            "e2": elo_2,
            "status": status,
        }

    def test_registered_snapshots_merge_targets_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write_snapshot(
                root / "first",
                [self._snapshot_row(1), self._snapshot_row(2, elo_2=1700.0)],
                [1],
            )
            second = self._write_snapshot(
                root / "second",
                [self._snapshot_row(1), self._snapshot_row(3)],
                [1, 3],
            )
            with patch(
                "tools.ai.bga_canonical.SOURCE_SNAPSHOTS",
                (first, second),
            ):
                merged = _load_source_snapshot(
                    root / "first" / "summary.json",
                    root / "first" / "games.csv",
                    root / "first" / "capture-targets-elo-gt-1800.txt",
                    extra_snapshot_roots=[root / "second"],
                )

        self.assertEqual(merged["targets"], {1, 3})
        self.assertEqual(sorted(merged["metadata"]), [1, 2, 3])
        self.assertEqual(merged["metadata_rows"], 4)
        self.assertEqual(merged["hashes"], first["sha256"])
        self.assertEqual(
            [source["id"] for source in merged["sources"]],
            ["first", "second"],
        )

    def test_unregistered_snapshot_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write_snapshot(root / "first", [self._snapshot_row(1)], [1])
            self._write_snapshot(root / "rogue", [self._snapshot_row(9)], [9])
            with patch("tools.ai.bga_canonical.SOURCE_SNAPSHOTS", (first,)):
                with self.assertRaisesRegex(
                    Quarantine,
                    "source_snapshot_hash_mismatch",
                ):
                    _load_source_snapshot(
                        root / "first" / "summary.json",
                        root / "first" / "games.csv",
                        root / "first" / "capture-targets-elo-gt-1800.txt",
                        extra_snapshot_roots=[root / "rogue"],
                    )

    def test_same_snapshot_cannot_be_counted_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write_snapshot(root / "first", [self._snapshot_row(1)], [1])
            with patch("tools.ai.bga_canonical.SOURCE_SNAPSHOTS", (first,)):
                with self.assertRaisesRegex(
                    Quarantine,
                    "duplicate_source_snapshot",
                ):
                    _load_source_snapshot(
                        root / "first" / "summary.json",
                        root / "first" / "games.csv",
                        root / "first" / "capture-targets-elo-gt-1800.txt",
                        extra_snapshot_roots=[root / "first"],
                    )

    def test_conflicting_rows_for_one_table_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write_snapshot(root / "first", [self._snapshot_row(1)], [1])
            second = self._write_snapshot(
                root / "second",
                [self._snapshot_row(1, elo_1=1888.0)],
                [1],
            )
            with patch(
                "tools.ai.bga_canonical.SOURCE_SNAPSHOTS",
                (first, second),
            ):
                with self.assertRaisesRegex(
                    Quarantine,
                    "source_snapshot_row_conflict",
                ):
                    _load_source_snapshot(
                        root / "first" / "summary.json",
                        root / "first" / "games.csv",
                        root / "first" / "capture-targets-elo-gt-1800.txt",
                        extra_snapshot_roots=[root / "second"],
                    )

    def test_snapshot_registry_pins_the_shipped_source_windows(self):
        self.assertEqual(SOURCE_SNAPSHOTS[0]["sha256"], SNAPSHOT_SHA256)
        self.assertEqual(
            len({source["id"] for source in SOURCE_SNAPSHOTS}),
            len(SOURCE_SNAPSHOTS),
        )
        for source in SOURCE_SNAPSHOTS:
            self.assertEqual(sorted(source["sha256"]), sorted(SNAPSHOT_FILES))


if __name__ == "__main__":
    unittest.main()
