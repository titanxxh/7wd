import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
import stat
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from tools.ai.rule_diff import PhpAdapter


ROOT = Path(__file__).resolve().parents[2]
CAPTURE_KIND = "seven-wonders-duel-bga-replay"
CONVERTER_VERSION = 2
SOURCE_CONTRACT_ID = "bga-demonstration-source-v1"
SPLIT_VERSION = "unordered-matchup-hmac-prefix-90-10-v1"
ALLOWED_TERMINALS = {"civilian", "military", "scientific", "political", "draw"}
SNAPSHOT_FILES = (
    "summary.json",
    "games.csv",
    "capture-targets-elo-gt-1800.txt",
)
SOURCE_SNAPSHOTS = (
    {
        "id": "alltime-elo-top100-1y",
        "window": {
            "from": "2025-07-24T00:00:00.000Z",
            "to": "2026-07-24T04:15:07.494Z",
        },
        "sha256": {
            "summary.json": "6e27e61b7e436b2ea56c165b7814f93d3fe7c28e7b7e9d6612c9113ca9a02565",
            "games.csv": "5747c8527c0a6e486208df634bacd37c621ef3e091883addeb092cb716b53cac",
            "capture-targets-elo-gt-1800.txt": "943556e5a19c3a440553161e376d7cff52dc5cbf53d69f13a97543a9189ab3c9",
        },
    },
    {
        "id": "alltime-elo-top100-20260724-20260910",
        "window": {
            "from": "2026-07-24T00:00:00.000Z",
            "to": "2026-09-10T14:09:21.000Z",
        },
        "sha256": {
            "summary.json": "c91c4deb0b173e8ab9c912f96d5efff9965eb2df19c96fe9f2cf810175a5a42f",
            "games.csv": "609a744839240d2228bde1f363e9c70fb58d70316c33965eea8910cafd45e223",
            "capture-targets-elo-gt-1800.txt": "76a8647a8167f0e7bcbbba5fc30526e5dac3fd1aca906fb47b3cd806583b349a",
        },
    },
)
SNAPSHOT_SHA256 = SOURCE_SNAPSHOTS[0]["sha256"]
SOURCE_CONTRACT = {
    "id": SOURCE_CONTRACT_ID,
    "eligibility": {
        "elo": ">1800",
        "ruleset": ["base_game", "pantheon", "agora"],
        "table_status": "archive",
        "abandoned": False,
        "neutralized": False,
        "perspectives": [1, 2],
        "terminals": sorted(ALLOWED_TERMINALS),
    },
    "identity": "private-salt-hmac-sha256",
    "group": "unordered-player-pair",
    "split": SPLIT_VERSION,
}
GOLDEN_SOURCE_DIGESTS = (
    "13d490abecc723a107b7b55bbdc3ddbfff72862291d86fba3a21abd31af7ef2d",
    "23a0b1a4a87f23868e01f54b25fcd097c9386035638a02051a15170c8a535203",
    "a43bbba40e82405ee005ede170fcfd8fe0b78597bc1791f51552d3e2837e35b5",
    "d1b91f644c46a85b5e6e4b0cf791323923d1db36cc7f92e247f6950ce67bb2b0",
    "ffd4c7f463603817f9d98938ebbe093b298a613ba66145e428caf91d5e0f8b7d",
)
CONTROLLER_NOTIFICATIONS = {
    "actionSelectWonder": "wonderSelected",
    "actionConstructBuilding": "constructBuilding",
    "actionDiscardBuilding": "discardBuilding",
    "actionConstructWonder": "constructWonder",
    "actionChooseProgressToken": "progressTokenChosen",
    "actionChooseOpponentBuilding": "opponentDiscardBuilding",
    "actionChooseProgressTokenFromBox": "progressTokenChosen",
    "actionChooseDiscardedBuilding": "constructBuilding",
    "actionChooseAndPlaceDivinity": "placeDivinity",
    "actionActivateDivinity": "activateDivinity",
    "actionDeconstructWonder": "deconstructWonder",
    "actionChooseEnkiProgressToken": "progressTokenChosen",
    "actionPlaceSnakeToken": "placeSnakeToken",
    "actionDiscardAgeCard": "discardBuilding",
    "actionPlaceMinervaToken": "placeMinervaToken",
    "actionDiscardMilitaryToken": "discardMilitaryToken",
    "actionApplyMilitaryToken": "applyMilitaryToken",
    "actionChooseDivinityFromTopCards": "returnDivinities",
    "actionChooseDivinityFromDeck": "returnDivinities",
    "actionChooseConspiracy": "constructConspiracy",
    "actionChooseConspireRemnantPosition": "chooseConspireRemnantPosition",
    "actionPrepareConspiracy": "prepareConspiracy",
    "actionTriggerConspiracy": "triggerConspiracy",
    "actionPlaceInfluence": "placeInfluence",
    "actionMoveInfluence": "moveInfluence",
    "actionRemoveInfluence": "removeInfluence",
    "actionConstructBuildingFromBox": "constructBuilding",
    "actionDestroyConstructedWonder": "destroyConstructedWonder",
    "actionDiscardAvailableCard": "discardBuilding",
    "actionLockProgressToken": "lockProgressToken",
    "actionMoveDecree": "moveDecree",
    "actionSwapBuilding": "swapBuilding",
    "actionTakeBuilding": "takeBuilding",
    "actionTakeUnconstructedWonder": "takeUnconstructedWonder",
}
ARGUMENT_ALIASES = {
    "top": "onTop",
    "opponentBuildingId": "buildingOpponentId",
    "meBuildingId": "buildingPlayerId",
}
DRAFT_ROWS = (
    ((5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (1, 3, 5, 7, 9, 11, 13)),
    ((1, 3, 5, 7, 9, 11, 13), (2, 4, 6, 8, 10, 12), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9)),
    ((6, 8), (5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9), (6, 8)),
)


class Quarantine(ValueError):
    pass


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def semantic_hash(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _anonymous_ids(salt, table_id, player_ids):
    players = ":".join(str(value) for value in sorted(int(value) for value in player_ids))

    def digest(kind, value):
        message = f"{SOURCE_CONTRACT_ID}:{kind}:{value}".encode()
        return hmac.new(salt, message, hashlib.sha256).hexdigest()

    return {
        "game_id": digest("game", int(table_id)),
        "group_id": digest("group", players),
    }


def _freeze_splits(games, golden_game_ids):
    by_game = {game["game_id"]: game for game in games}
    if len(by_game) != len(games) or not golden_game_ids <= set(by_game):
        raise Quarantine("invalid_corpus_game_identity")
    groups = defaultdict(list)
    for game in games:
        groups[game["group_id"]].append(game["game_id"])
    golden_groups = {
        by_game[game_id]["group_id"] for game_id in golden_game_ids
    }
    candidates = [
        group_id for group_id in sorted(groups)
        if group_id not in golden_groups
    ]
    target = len(games) / 10
    cumulative = 0
    cuts = [(abs(target), 0, 0)]
    for cut, group_id in enumerate(candidates, 1):
        cumulative += len(groups[group_id])
        cuts.append((abs(cumulative - target), cumulative, cut))
    heldout_cut = min(cuts)[2]
    heldout_groups = set(candidates[:heldout_cut])
    assignment = {
        game_id: (
            "bc_holdout" if group_id in heldout_groups else "bc_train"
        )
        for group_id, game_ids in groups.items()
        for game_id in game_ids
    }

    def ordered_games(group_ids):
        return tuple(
            game_id
            for group_id in sorted(group_ids)
            for game_id in sorted(groups[group_id])
        )

    train_groups = set(groups) - heldout_groups
    train_games = ordered_games(train_groups)
    holdout_games = ordered_games(heldout_groups)
    subsets = {}
    for name, target_games in (("32", 32), ("128", 128)):
        selected = []
        for group_id in sorted(train_groups):
            selected.extend(sorted(groups[group_id]))
            if len(selected) >= target_games:
                break
        if len(selected) < target_games:
            raise Quarantine("insufficient_bc_train_games")
        subsets[name] = tuple(selected)
    subsets["all"] = train_games
    return {
        "assignment": assignment,
        "bc_train": train_games,
        "bc_holdout": holdout_games,
        "train_group_ids": tuple(sorted(train_groups)),
        "holdout_group_ids": tuple(sorted(heldout_groups)),
        "golden_group_ids": tuple(sorted(golden_groups)),
        "subsets": subsets,
    }


def _state(template, change):
    return {
        **template,
        **{key: value for key, value in change.items() if key != "args"},
        "args": change.get("args") or {},
    }


def _matching_player_state(queue, state_id):
    for index, note in enumerate(queue):
        if int(note["args"].get("id", -1)) == state_id:
            return queue.pop(index)
    return None


def decision_stream(capture):
    if capture.get("kind") != CAPTURE_KIND or capture.get("schema_version") != 1:
        raise Quarantine("unsupported_capture")
    initial_states = capture.get("replay", {}).get("initial_states", {})
    if set(initial_states) != {"1", "2"}:
        raise Quarantine("missing_two_views")
    templates = {
        int(key): value
        for key, value in initial_states["1"].get("gamestates", {}).items()
    }
    known_controllers = set(_registry()["families"])
    packets_by_move = defaultdict(list)
    for packet in sorted(capture["replay"]["packets"], key=lambda value: value["packet_id"]):
        packets_by_move[int(packet["move_id"])].append(packet)

    decisions = []
    current = None
    for move_id in sorted(packets_by_move):
        packets = packets_by_move[move_id]
        table_notes = [
            note
            for packet in packets
            if packet["scope"] == "table"
            for note in packet["notifications"]
        ]
        player_states = {
            seat: [
                note
                for packet in packets
                if packet["scope"] == "player" and int(packet["player_id"]) == seat
                for note in packet["notifications"]
                if note["type"] == "gameStateChange" and note["args"].get("id") is not None
            ]
            for seat in (1, 2)
        }
        private_args = {
            seat: [
                note["args"]
                for packet in packets
                if packet["scope"] == "player" and int(packet["player_id"]) == seat
                for note in packet["notifications"]
                if note["type"] == "gameStateChangePrivateArg"
            ]
            for seat in (1, 2)
        }
        private_effects = [
            note
            for packet in packets
            if packet["scope"] == "player"
            for note in packet["notifications"]
            if note["type"] not in ("gameStateChange", "gameStateChangePrivateArg")
        ]

        for note in table_notes:
            if note["type"] != "gameStateChange" or note["args"].get("id") is None:
                if current is not None:
                    current["effects"].append(note)
                continue
            state_id = int(note["args"]["id"])
            table_state = _state(templates.get(state_id, {}), note["args"])
            controllers = [
                controller
                for controller in table_state.get("possibleactions") or ()
                if controller in known_controllers
            ]
            if not controllers and state_id != 99:
                if current is not None:
                    current["effects"].append(note)
                continue

            views = {}
            for seat in (1, 2):
                player_note = _matching_player_state(player_states[seat], state_id)
                if player_note is not None:
                    views[seat] = _state(templates.get(state_id, {}), player_note["args"])
                else:
                    views[seat] = json.loads(json.dumps(table_state))
                    if controllers and private_args[seat]:
                        views[seat]["args"]["_private"] = private_args[seat].pop(0)

            if current is not None:
                current["next_state"] = table_state
                current["next_views"] = views
                current["private_effects"] = private_effects
                if move_id > current["move_id"]:
                    decisions.append(current)
                current = None
            if controllers:
                active = int(table_state["active_player"])
                current = {
                    "move_id": move_id,
                    "state": table_state,
                    "views": views,
                    "active_seat": active,
                    "controllers": controllers,
                    "effects": [],
                    "private_effects": [],
                    "next_state": None,
                    "next_views": None,
                }

    if not decisions:
        raise Quarantine("no_expert_decisions")
    return decisions


def engine_seat_map(capture, decisions=None):
    if decisions is None:
        decisions = decision_stream(capture)
    if not decisions:
        raise Quarantine("missing_initial_actor")
    first = int(decisions[0]["active_seat"])
    if first not in (1, 2):
        raise Quarantine("invalid_initial_actor")
    return {first: 0, 3 - first: 1}


@lru_cache(maxsize=1)
def _registry():
    adapter = PhpAdapter(ROOT)
    families = {}
    entries = defaultdict(list)
    for family in adapter._action_schema()["families"]:
        families[family["controller"]] = family
        for action_id, entry in enumerate(adapter._action_entries()):
            if entry.kind != family["kind"]:
                continue
            _, data = adapter._decode_action(entry.text)
            entries[family["controller"]].append(
                {
                    "action_id": action_id,
                    "canonical_action": entry.text,
                    "data": data,
                }
            )
    return {"families": families, "entries": entries}


def _notes(decision):
    return decision["effects"] + decision["private_effects"]


def _controller(decision):
    controllers = decision["controllers"]
    if len(controllers) == 1:
        return controllers[0]
    note_types = {note["type"] for note in _notes(decision)}
    matched = [
        controller
        for controller in controllers
        if CONTROLLER_NOTIFICATIONS.get(controller) in note_types
    ]
    if len(matched) == 1:
        return matched[0]
    messages = " ".join(
        str(note.get("message", ""))
        for note in _notes(decision)
        if note["type"] == "message"
    )
    if "actionChooseConspiratorActionPlaceInfluence" in controllers and "chose to Place Influence" in messages:
        return "actionChooseConspiratorActionPlaceInfluence"
    if "actionConspire" in controllers and (
        "chose to Conspire" in messages or "conspireKeepBoth" in note_types
    ):
        return "actionConspire"
    if "actionSkipMoveInfluence" in controllers and "moveInfluence" not in note_types:
        return "actionSkipMoveInfluence"
    if "actionSkipDiscardAvailableCard" in controllers and "discardBuilding" not in note_types:
        return "actionSkipDiscardAvailableCard"
    if "actionSkipTriggerUnpreparedConspiracy" in controllers and "triggerConspiracy" not in note_types:
        return "actionSkipTriggerUnpreparedConspiracy"
    raise Quarantine("ambiguous_controller")


def _primary_note(decision, controller):
    note_type = CONTROLLER_NOTIFICATIONS.get(controller)
    if note_type is None:
        return {}
    notes = [
        note for note in _notes(decision)
        if note["type"] == note_type and isinstance(note.get("args"), dict)
    ]
    if not notes:
        if controller == "actionChooseDivinityFromDeck":
            return {}
        raise Quarantine("missing_action_notification")
    return max(notes, key=lambda note: len(note["args"]))["args"]


def _private_conspiracy_id(decision, position):
    states = [
        decision["views"].get(decision["active_seat"]),
        (decision.get("next_views") or {}).get(decision["active_seat"]),
    ]
    for state in states:
        if not state:
            continue
        cards = state.get("args", {}).get("_private", {}).get("myConspiracies", {})
        values = cards.values() if isinstance(cards, dict) else cards
        for card in values:
            if int(card.get("location_arg", card.get("location", -1))) == position:
                card_id = int(card["id"])
                if 1 <= card_id <= 16:
                    return card_id
    raise Quarantine("missing_private_conspiracy")


def _evidence(decision, controller, capture):
    args = _primary_note(decision, controller)
    values = {}
    family = _registry()["families"][controller]
    for argument in family.get("arguments", ()):
        name = argument["name"]
        source = ARGUMENT_ALIASES.get(name, name)
        if source in args:
            values[name] = args[source]

    if controller == "actionSelectStartPlayer":
        selected_name = next(
            (
                note.get("args", {}).get("player_name")
                for note in _notes(decision)
                if note["type"] == "message" and "begins Age" in str(note.get("message", ""))
            ),
            None,
        )
        for player in capture["players"]:
            if player["name"] == selected_name:
                values["playerId"] = (
                    engine_seat_map(capture).get(int(player["local_id"]), -1) + 1
                )
                break
    elif controller == "actionDiscardAgeCard":
        draftpool = args.get("draftpool", {})
        age = int(draftpool.get("age", 0))
        row = int(args["buildingRow"])
        column = int(args["buildingColumn"])
        positions = [
            (draft_row, draft_column)
            for draft_row, columns in enumerate(DRAFT_ROWS[age - 1], 1)
            for draft_column in columns
        ]
        values["location"] = positions.index((row, column))
    elif controller == "actionPlaceMinervaToken":
        values["position"] = int(args["militaryTrack"]["minervaPawn"])
    elif controller == "actionChooseDivinityFromTopCards":
        values["divinityId"] = int(args["selectedDivinityId"])
    elif controller == "actionChooseDivinityFromDeck":
        if "selectedDivinityId" in args:
            values["divinityId"] = int(args["selectedDivinityId"])
        else:
            state_args = decision["views"][decision["active_seat"]]["args"]
            divinities = state_args.get("_private", {}).get("divinities", {})
            cards = divinities.values() if isinstance(divinities, dict) else divinities
            cards = list(cards)
            if len(cards) == 1:
                values["divinityId"] = int(cards[0]["id"])
    elif controller == "actionChooseDivinityDeck":
        next_views = decision.get("next_views") or {}
        next_state = next_views.get(decision["active_seat"]) or decision.get("next_state") or {}
        next_args = next_state.get("args", {})
        divinities = next_args.get("_private", {}).get("divinities", next_args.get("divinities", {}))
        cards = divinities.values() if isinstance(divinities, dict) else divinities
        types = {int(card["type"]) for card in cards}
        if len(types) == 1:
            values["type"] = types.pop()
    elif controller == "actionChooseConspireRemnantPosition":
        values["top"] = int(bool(args["onTop"]))
    elif controller == "actionPrepareConspiracy":
        values["conspiracyId"] = _private_conspiracy_id(decision, int(args["position"]))
    elif controller == "actionLockProgressToken":
        visible = [
            int(note["args"]["progressTokenId"])
            for note in _notes(decision)
            if note["type"] == "lockProgressToken"
            and isinstance(note.get("args"), dict)
            and "progressTokenId" in note["args"]
            and 1 <= int(note["args"]["progressTokenId"]) <= 15
        ]
        if visible:
            values["progressTokenId"] = visible[0]

    normalized = {}
    for key, value in values.items():
        if key == "offeringTokenIds":
            if isinstance(value, str):
                value = tuple(sorted(int(item) for item in value.split(",") if item))
            else:
                value = tuple(sorted(int(item) for item in value))
        elif isinstance(value, (str, bool, int)):
            value = int(value)
        normalized[key] = value
    return normalized


def action_candidates(decision, capture):
    controller = _controller(decision)
    evidence = _evidence(decision, controller, capture)

    def matches(entry, key, value):
        candidate = entry["data"].get(key, ())
        if key == "offeringTokenIds":
            if isinstance(candidate, str):
                candidate = tuple(sorted(int(item) for item in candidate.split(",") if item))
            else:
                candidate = tuple(sorted(int(item) for item in candidate))
        else:
            candidate = int(candidate)
        return candidate == value

    candidates = [
        entry
        for entry in _registry()["entries"][controller]
        if all(matches(entry, key, value) for key, value in evidence.items())
    ]
    if not candidates:
        raise Quarantine("no_canonical_action")
    return controller, candidates


@lru_cache(maxsize=1)
def _material():
    from tools.ai import generate

    return generate.load_material()["categories"]


def _cards(state, key):
    args = state.get("args", {})
    value = args.get("_private", {}).get(key, args.get(key, {}))
    return list(value.values() if isinstance(value, dict) else value or ())


def _ordered(values, reverse):
    return sorted(values, reverse=reverse)


def _draft_constraints(decisions, reverse):
    material = _material()
    layouts = {1: {}, 2: {}, 3: {}}
    for decision in decisions:
        states = list(decision["views"].values())
        states.extend(
            {"args": note["args"].get("draftpool", {})}
            for note in decision["effects"]
            if isinstance(note.get("args"), dict) and "draftpool" in note["args"]
        )
        for note in decision["effects"]:
            args = note.get("args")
            if (
                note["type"] == "discardBuilding"
                and isinstance(args, dict)
                and "buildingRow" in args
                and "buildingColumn" in args
                and "buildingId" in args
            ):
                age = int((args.get("draftpool") or {}).get("age", 0) or 0)
                if age in layouts:
                    layouts[age][
                        (int(args["buildingRow"]), int(args["buildingColumn"]))
                    ] = int(args["buildingId"])

        for state in states:
            draftpool = state.get("args", {}).get("draftpool", state.get("args", {}))
            age = int(draftpool.get("age", 0) or 0)
            if age not in layouts:
                continue
            for card in draftpool.get("cards", ()):
                if "building" in card:
                    layouts[age][(int(card["row"]), int(card["column"]))] = int(
                        card["building"]
                    )

    boxed = {1: set(), 2: set(), 3: set()}
    for decision in decisions:
        for state in decision["views"].values():
            private = state.get("args", {}).get("_private", {})
            box = private.get("buildingsFromBox") or {}
            for age_key, ids in box.items():
                age = int(age_key)
                if age in boxed:
                    boxed[age].update(int(value) for value in ids)

    building_age = {
        int(building["id"]): int(building["age"])
        for building in material["buildings"]
    }
    senators = {
        age: {
            building
            for building in layout.values()
            if building_age[building] == 5
        }
        for age, layout in layouts.items()
    }
    all_senators = {
        building for building, age in building_age.items() if age == 5
    }
    remaining_senators = iter(
        _ordered(all_senators - set().union(*senators.values()), reverse)
    )
    for age, count in ((1, 5), (2, 5), (3, 3)):
        while len(senators[age]) < count:
            senators[age].add(next(remaining_senators))

    grand_temples = {
        building for building in layouts[3].values() if building_age[building] == 6
    }
    all_grand_temples = {
        building for building, age in building_age.items() if age == 6
    }
    while len(grand_temples) < 3:
        grand_temples.add(
            _ordered(all_grand_temples - grand_temples, reverse)[0]
        )

    selected_base = {}
    for age, count in ((1, 20), (2, 20), (3, 17)):
        all_base = {
            building for building, building_age_value in building_age.items()
            if building_age_value == age
        }
        selected_base[age] = {
            building for building in layouts[age].values()
            if building_age[building] == age
        }
        while len(selected_base[age]) < count:
            fill = _ordered(
                all_base - selected_base[age] - boxed[age], reverse
            )
            if not fill:
                fill = _ordered(all_base - selected_base[age], reverse)
            selected_base[age].add(fill[0])
        selected = selected_base[age] | senators[age]
        if age == 3:
            selected |= grand_temples
        remaining = iter(_ordered(selected - set(layouts[age].values()), reverse))
        for row, columns in enumerate(DRAFT_ROWS[age - 1], 1):
            for column in columns:
                if (row, column) not in layouts[age]:
                    layouts[age][(row, column)] = next(remaining)

    def draft_order(age):
        return [
            layouts[age][(row, column)]
            for row in range(len(DRAFT_ROWS[age - 1]), 0, -1)
            for column in reversed(DRAFT_ROWS[age - 1][row - 1])
        ]

    return layouts, senators, grand_temples, selected_base, draft_order


def _decree_setup_layout(initial, decisions, reverse):
    decrees = {}
    for card in initial["decreesSituation"]:
        decree_id = int(card["id"])
        if decree_id <= 16:
            decrees[int(card["location_arg"]) // 10] = decree_id
    for decision in decisions:
        for note in decision["effects"]:
            if note["type"] != "decreeReveal":
                continue
            action = note["args"]["senateAction"]
            chambers = action.get("chambers", {})
            if action.get("action") == "move_decree":
                sources = [
                    int(key)
                    for key, chamber in chambers.items()
                    if not chamber.get("revealDecrees")
                ]
                revealed = [
                    int(card["id"])
                    for chamber in chambers.values()
                    for card in chamber.get("revealDecrees", ())
                ]
                if len(sources) == 1 and len(revealed) == 1:
                    decrees.setdefault(sources[0], revealed[0])
                continue
            for chamber in chambers.values():
                for card in chamber.get("revealDecrees", ()):
                    position = int(card["position"])
                    if position % 10 == 1:
                        decrees.setdefault(position // 10, int(card["id"]))
    remaining_decrees = iter(
        _ordered(set(range(1, 17)) - set(decrees.values()), reverse)
    )
    for chamber in range(1, 7):
        if chamber not in decrees:
            decrees[chamber] = next(remaining_decrees)
    return decrees


def _setup_outcomes(capture, decisions, reverse=False):
    material = _material()
    wonder_rounds = {}
    for decision in decisions:
        args = decision["views"][decision["active_seat"]]["args"]
        if decision["state"].get("id") == 5 and args.get("wonderSelection"):
            wonder_rounds[int(args["wonderSelectionRound"])] = [
                int(card["id"])
                for card in sorted(
                    args["wonderSelection"],
                    key=lambda card: int(card["location_arg"]),
                )
            ]
    if set(wonder_rounds) != {1, 2}:
        raise Quarantine("incomplete_wonder_setup")

    layouts, senators, grand_temples, selected_base, draft_order = (
        _draft_constraints(decisions, reverse)
    )
    all_base = {
        age: {
            int(building["id"])
            for building in material["buildings"]
            if int(building["age"]) == age
        }
        for age in (1, 2, 3)
    }
    all_grand_temples = {
        int(building["id"])
        for building in material["buildings"]
        if int(building["age"]) == 6
    }

    divinity_order = {divinity_type: [] for divinity_type in range(1, 6)}
    divinity_types = {
        int(divinity["id"]): int(divinity["type"])
        for divinity in material["divinities"]
    }
    conspiracy_order = []
    for decision in decisions:
        for state in decision["views"].values():
            for card in sorted(
                _cards(state, "divinities"),
                key=lambda value: int(value.get("location_arg", 0)),
            ):
                divinity_id = int(card["id"])
                divinity_type = int(card["type"])
                if (
                    1 <= divinity_type <= 5
                    and divinity_id not in divinity_order[divinity_type]
                ):
                    divinity_order[divinity_type].append(divinity_id)
            for divinity_id in state.get("args", {}).get("_private", {}).get(
                "divinityIds", ()
            ):
                divinity_id = int(divinity_id)
                divinity_type = divinity_types[divinity_id]
                if divinity_id not in divinity_order[divinity_type]:
                    divinity_order[divinity_type].append(divinity_id)
        for card in sorted(
            _cards(
                decision["views"][decision["active_seat"]],
                "conspiracies",
            ),
            key=lambda value: int(value.get("location_arg", 0)),
            reverse=True,
        ):
            conspiracy_id = int(card["id"])
            if 1 <= conspiracy_id <= 16 and conspiracy_id not in conspiracy_order:
                conspiracy_order.append(conspiracy_id)
        for note in decision["private_effects"]:
            if note["type"] == "conspireKeepBoth":
                for value in note.get("args", {}).get("conspiracyIds", ()):
                    conspiracy_id = int(value)
                    if conspiracy_id not in conspiracy_order:
                        conspiracy_order.append(conspiracy_id)
    for divinity_type in divinity_order:
        ids = {
            int(divinity["id"])
            for divinity in material["divinities"]
            if int(divinity["type"]) == divinity_type
        }
        divinity_order[divinity_type].extend(
            _ordered(ids - set(divinity_order[divinity_type]), reverse)
        )
    conspiracy_order.extend(
        _ordered(set(range(1, 17)) - set(conspiracy_order), reverse)
    )

    initial = capture["replay"]["initial_states"]["1"]
    progress = [
        int(card["id"])
        for card in sorted(
            initial["progressTokensSituation"]["board"],
            key=lambda card: int(card["location_arg"]),
        )
    ]
    age_one_positions = [
        (row, column)
        for row, columns in enumerate(DRAFT_ROWS[0], 1)
        for column in columns
    ]
    mythology_by_slot = {}
    for decision in decisions:
        draftpool = decision["views"][decision["active_seat"]]["args"].get(
            "draftpool", {}
        )
        for token in draftpool.get("mythologyTokens", ()):
            mythology_by_slot[age_one_positions.index(tuple(token["rowCol"]))] = int(
                token["id"]
            )
    try:
        mythology = [mythology_by_slot[slot] for slot in (17, 14, 12, 6, 4)]
    except KeyError as error:
        raise Quarantine("incomplete_mythology_setup") from error

    buildings = initial["buildings"]
    building_names = {
        value["name"]: int(key)
        for key, value in buildings.items()
    }
    age_two_positions = [
        (row, column)
        for row, columns in enumerate(DRAFT_ROWS[1], 1)
        for column in columns
    ]
    age_two_layout = [layouts[2][position] for position in age_two_positions]
    offering_by_slot = {}
    for decision in decisions:
        draftpool = decision["views"][decision["active_seat"]]["args"].get(
            "draftpool", {}
        )
        for token in draftpool.get("offeringTokens", ()):
            offering_by_slot[
                age_two_positions.index(tuple(token["rowCol"]))
            ] = int(token["id"])
    for decision in decisions:
        for note in decision["effects"] + decision["private_effects"]:
            args = note.get("args", {})
            if note["type"] != "takeToken" or args.get("type") != "offering":
                continue
            building = building_names.get(args.get("buildingName"))
            if building in age_two_layout:
                offering_by_slot[age_two_layout.index(building)] = int(args["tokenId"])
    remaining_offerings = iter(
        _ordered(set(range(1, 4)) - set(offering_by_slot.values()), reverse)
    )
    for slot in (7, 9, 12):
        if slot not in offering_by_slot:
            offering_by_slot[slot] = next(remaining_offerings)
    offering = [offering_by_slot[slot] for slot in (12, 9, 7)]

    decrees = _decree_setup_layout(initial, decisions, reverse)

    first = wonder_rounds[1]
    second = wonder_rounds[2]
    selected_wonders = first + second
    selected_decrees = [decrees[chamber] for chamber in range(6, 0, -1)]
    outcomes = [
        selected_wonders
        + _ordered(set(range(1, 17)) - set(selected_wonders), reverse),
        first + second,
        first,
        second,
        _ordered(senators[1], reverse)
        + _ordered(senators[2], reverse)
        + _ordered(senators[3], reverse),
        _ordered(all_base[1] - selected_base[1], reverse)
        + _ordered(selected_base[1], reverse),
        draft_order(1),
        _ordered(all_base[2] - selected_base[2], reverse)
        + _ordered(selected_base[2], reverse),
        draft_order(2),
        _ordered(all_base[3] - selected_base[3], reverse)
        + _ordered(selected_base[3], reverse),
        _ordered(grand_temples, reverse)
        + _ordered(all_grand_temples - grand_temples, reverse),
        _ordered(selected_base[3], reverse)
        + _ordered(grand_temples, reverse),
        draft_order(3),
        progress + _ordered(set(range(1, 16)) - set(progress), reverse),
        progress,
    ]
    outcomes.extend(divinity_order[value] for value in range(1, 6))
    outcomes.extend(
        (
            mythology + _ordered(set(range(1, 11)) - set(mythology), reverse),
            mythology,
            offering,
            selected_decrees
            + _ordered(set(range(1, 17)) - set(selected_decrees), reverse),
            selected_decrees,
            conspiracy_order,
        )
    )
    if len(outcomes) != 26:
        raise AssertionError("setup chance scope count changed")
    return outcomes


def _material_ref(index):
    from tools.ai.rule_diff import MATERIAL_COUNTS, MATERIAL_KINDS, MATERIAL_OFFSETS

    for kind, offset, count in zip(
        MATERIAL_KINDS, MATERIAL_OFFSETS, MATERIAL_COUNTS
    ):
        if offset <= index < offset + count:
            return kind, index - offset + 1
    raise Quarantine("unknown_material_index")


def setup_world(capture, decisions, reverse=False):
    import pyspiel

    from tools.ai.rule_diff import CppAdapter, material_index

    cpp = CppAdapter()
    cpp.game = pyspiel.load_game("seven_wonders_duel")
    cpp.state = cpp.game.new_initial_state()
    tape = []
    for outcome in _setup_outcomes(capture, decisions, reverse):
        pending = json.loads(cpp.state.serialize())["data"]["pending_shuffle"]
        kind = _material_ref(pending["initial_candidates"][0])[0]
        event = {
            "operation": "shuffle",
            "semantic_scope_id": pending["scope"],
            "invocation_index": pending["invocation_index"],
            "scope": {"deck": kind},
            "candidates": [
                _material_ref(index)[1] for index in pending["initial_candidates"]
            ],
            "outcome": outcome,
        }
        if sorted(material_index(kind, value) for value in outcome) != sorted(
            pending["initial_candidates"]
        ):
            raise Quarantine("incompatible_setup_candidates")
        cpp._consume_chance_event(event)
        tape.append(event)
    return cpp, tape


def _progress_selection(decision, scope=None):
    args = decision["views"][decision["active_seat"]]["args"]
    private = args.get("_private", {})
    if scope in (26, 27, 30):
        box = private.get("progressTokensFromBox")
        if box:
            cards = list(box.values() if isinstance(box, dict) else box)
            cards.sort(key=lambda card: int(card.get("location_arg", 0)))
            return [int(card["id"]) for card in cards]
    spaces = args.get("divinitiesSituation", {}).get("spaces", {})
    for space in spaces.values() if isinstance(spaces, dict) else spaces:
        if space.get("enkiProgressTokenIds"):
            return [int(value) for value in space["enkiProgressTokenIds"]]
    for key in (
        "progressTokensFromBox",
        "progressTokens",
        "enkiProgressTokens",
        "enkiProgressTokenIds",
        "progressTokenIds",
    ):
        value = private.get(key, args.get(key))
        if not value:
            continue
        if isinstance(value, dict):
            value = value.values()
        cards = list(value)
        if cards and isinstance(cards[0], dict):
            cards.sort(key=lambda card: int(card.get("location_arg", 0)))
            return [int(card["id"]) for card in cards]
        return [int(item) for item in cards]
    return []


def _consume_runtime_chance(world, decision, reverse):
    from tools.ai.rule_diff import material_index

    while json.loads(world["cpp"].state.serialize())["data"]["pending_shuffle"]:
        pending = json.loads(world["cpp"].state.serialize())["data"]["pending_shuffle"]
        scope = int(pending["scope"])
        if scope not in (26, 27, 28, 29, 30):
            raise Quarantine("unexpected_runtime_chance")
        kind = _material_ref(pending["initial_candidates"][0])[0]
        candidates = [
            _material_ref(index)[1] for index in pending["initial_candidates"]
        ]
        selected = _progress_selection(decision, scope)
        selected = [value for value in selected if value in candidates]
        if not selected:
            raise Quarantine("missing_runtime_chance_observation")
        if scope == 26:
            selected = selected[: min(3, len(candidates))]
            outcome = selected + _ordered(set(candidates) - set(selected), reverse)
        elif scope == 28:
            selected = selected[: min(2, len(candidates))]
            outcome = selected + _ordered(set(candidates) - set(selected), reverse)
        else:
            outcome = selected + _ordered(set(candidates) - set(selected), reverse)
        if sorted(outcome) != sorted(candidates):
            raise Quarantine("incompatible_runtime_chance")
        event = {
            "operation": "shuffle",
            "semantic_scope_id": scope,
            "invocation_index": pending["invocation_index"],
            "scope": {"deck": kind},
            "candidates": candidates,
            "outcome": outcome,
        }
        if sorted(material_index(kind, value) for value in outcome) != sorted(
            pending["initial_candidates"]
        ):
            raise Quarantine("incompatible_runtime_candidates")
        world["cpp"]._consume_chance_event(event)
        world["tape"].append(event)


def _divinity_selection_matches(private_divinities, engine_selection):
    cards = list(
        private_divinities.values()
        if isinstance(private_divinities, dict)
        else private_divinities
    )
    if len(cards) < 2 or not engine_selection:
        return True
    bga_sequence = [
        int(card["id"])
        for card in sorted(
            cards, key=lambda card: int(card.get("location_arg", 0))
        )
    ]
    engine_sequence = [
        divinity_id for _, divinity_id in sorted(engine_selection)
    ]
    if sorted(bga_sequence) != sorted(engine_sequence):
        return True
    return list(reversed(bga_sequence)) == engine_sequence


@lru_cache(maxsize=1)
def _from_top_cards_divinities():
    return {
        entry["action_id"]: entry["data"]["divinityId"]
        for entry in _registry()["entries"]["actionChooseDivinityFromTopCards"]
    }


def _compatible_state(cpp, decision, seats):
    if cpp.state.current_player() != seats[decision["active_seat"]]:
        return False
    canonical = cpp.canonical_state()
    args = decision["views"][decision["active_seat"]]["args"]
    private_divinity_ids = args.get("_private", {}).get("divinityIds")
    if private_divinity_ids and "actionChooseDivinityFromTopCards" in decision["controllers"]:
        shown = {
            int(value)
            for value in (
                private_divinity_ids.values()
                if isinstance(private_divinity_ids, dict)
                else private_divinity_ids
            )
        }
        top_cards = _from_top_cards_divinities()
        legal = {
            top_cards[action_id]
            for action_id in cpp.state.legal_actions()
            if action_id in top_cards
        }
        if legal and legal != shown:
            return False
    private_divinities = args.get("_private", {}).get("divinities")
    if private_divinities:
        engine_selection = [
            (m["position"], m["id"])
            for m in canonical["materials"]
            if m["kind"] == "divinity" and m["zone"] == "selection"
        ]
        if not _divinity_selection_matches(
            private_divinities, engine_selection
        ):
            return False
    draftpool = args.get("draftpool", {})
    if draftpool and int(draftpool.get("age", canonical["tracks"]["age"])) != int(
        canonical["tracks"]["age"]
    ):
        return False
    for local_seat, situation in args.get("playersSituation", {}).items():
        player = canonical["players"][seats[int(local_seat)]]
        checks = (
            ("coins", "coins"),
            ("scienceSymbolCount", "science_symbols"),
        )
        for bga_key, canonical_key in checks:
            if bga_key in situation and int(situation[bga_key]) != int(
                player[canonical_key]
            ):
                return False
        if "cubes" in situation and int(situation["cubes"]) != int(
            canonical["senate_reserve"][seats[int(local_seat)]]
        ):
            return False
    chambers = args.get("senateSituation", {}).get("chambers", {})
    for chamber, situation in chambers.items():
        for local_seat in ("1", "2"):
            if local_seat in situation and int(situation[local_seat]) != int(
                canonical["senate_influence"][seats[int(local_seat)]][
                    int(chamber) - 1
                ]
            ):
                return False
    return True


def _tensor(state, actor):
    values = tuple(int(value) for value in state.information_state_tensor(actor))
    if len(values) != 18134:
        raise Quarantine("information_tensor_contract_changed")
    if min(values) < -32768 or max(values) > 32767:
        raise Quarantine("information_tensor_exceeds_int16")
    return values


def _payment_action(decision, legal):
    symbols = {
        action: canonical.removeprefix("choose_payment_symbol(").removesuffix(")")
        for action, canonical in legal.items()
        if canonical.startswith("choose_payment_symbol(")
    }
    if len(symbols) <= 1:
        return list(symbols)
    note = next(
        (
            note
            for note in decision["effects"]
            if note["type"] in ("constructBuilding", "constructWonder")
            and isinstance(note.get("args", {}).get("payment"), dict)
        ),
        None,
    )
    if note is None:
        return list(symbols)
    args = note["args"]
    if note["type"] == "constructBuilding":
        item = _material()["buildings"][int(args["buildingId"]) - 1]
    else:
        item = _material()["wonders"][int(args["wonderId"]) - 1]
    required = item.get("cost") or {}
    paid = defaultdict(int)
    for step in args["payment"].get("steps", ()):
        resource = step.get("resource")
        if resource in required:
            paid[resource] += int(step.get("amount", 0))
    missing = {
        resource
        for resource, amount in required.items()
        if int(amount) > paid[resource]
    }
    matches = [action for action, symbol in symbols.items() if symbol in missing]
    return matches or list(symbols)


def _clone_world(world):
    from tools.ai.rule_diff import CppAdapter

    cpp = CppAdapter()
    cpp.game = world["cpp"].game
    cpp.state = world["cpp"].state.clone()
    cpp.chance_cursor = world["cpp"].chance_cursor
    return {
        "cpp": cpp,
        "tape": list(world["tape"]),
        "samples": list(world["samples"]),
        "skipped": list(world["skipped"]),
        "reverse": world["reverse"],
    }


def _finish_sample(world):
    if not world["samples"] or "next_information_state" in world["samples"][-1]:
        return
    sample = world["samples"][-1]
    world["samples"][-1] = {
        **sample,
        "next_information_state": _tensor(world["cpp"].state, sample["actor"]),
    }


def _sample(state, actor, action, source_index, subdecision):
    information_state = _tensor(state, actor)
    legal_actions = tuple(sorted(state.legal_actions()))
    if action not in legal_actions:
        raise Quarantine("expert_action_not_legal")
    observation = json.loads(state.observation_string(actor))
    return {
        "source_decision_index": source_index,
        "subdecision": subdecision,
        "actor": actor,
        "phase": int(observation["current"][0]),
        "age": int(observation["tracks"][0]),
        "information_state": information_state,
        "legal_action_ids": legal_actions,
        "expert_action_id": action,
    }


TENSOR_HEADER_WIDTH = 138
TENSOR_PLACEMENT_WIDTH = 6
TENSOR_MATERIAL_COUNT = 183
TENSOR_EVENT_OFFSET = TENSOR_HEADER_WIDTH + TENSOR_MATERIAL_COUNT * TENSOR_PLACEMENT_WIDTH
TENSOR_EVENT_WIDTH = 14
FROM_DECK_EVENT_KIND = 21
DECK_ZONE = 2
DIVINITY_MATERIALS = range(123, 139)


@lru_cache(maxsize=1)
def _from_deck_action_folds():
    groups = defaultdict(list)
    for entry in _registry()["entries"]["actionChooseDivinityFromDeck"]:
        groups[entry["data"]["divinityId"]].append(entry["action_id"])
    return {
        action_id: min(action_ids)
        for action_ids in groups.values()
        for action_id in action_ids
    }


def _marginalized_tensor(tensor):
    values = list(tensor)
    if len(values) != 18134:
        return [values, []]
    deck_divinities = []
    for base in range(TENSOR_HEADER_WIDTH, TENSOR_EVENT_OFFSET, TENSOR_PLACEMENT_WIDTH):
        entry = values[base:base + TENSOR_PLACEMENT_WIDTH]
        if entry[1] in DIVINITY_MATERIALS and entry[2] == DECK_ZONE:
            entry[3] = 0
            deck_divinities.append(tuple(entry))
            values[base:base + TENSOR_PLACEMENT_WIDTH] = [0] * TENSOR_PLACEMENT_WIDTH
    for base in range(TENSOR_EVENT_OFFSET, len(values), TENSOR_EVENT_WIDTH):
        if values[base + 3] == FROM_DECK_EVENT_KIND:
            values[base + 5:base + 9] = [0, 0, 0, 0]
    return [values, sorted(deck_divinities)]


def _training_trajectory_hash(samples):
    folds = _from_deck_action_folds()
    normalized = []
    for sample in samples:
        if sample["subdecision"] == "choose_payment_symbol":
            continue
        entry = {
            **sample,
            "information_state": semantic_hash(
                _marginalized_tensor(sample["information_state"])
            ),
        }
        if "next_information_state" in entry:
            entry["next_information_state"] = semantic_hash(
                _marginalized_tensor(sample["next_information_state"])
            )
        if sample["subdecision"] == "actionChooseDivinityFromDeck":
            entry["expert_action_id"] = folds.get(
                sample["expert_action_id"], sample["expert_action_id"]
            )
            entry["legal_action_ids"] = tuple(sorted({
                folds.get(action_id, action_id)
                for action_id in sample["legal_action_ids"]
            }))
        normalized.append(entry)
    return semantic_hash(normalized)


def replay_worlds(capture):
    decisions = decision_stream(capture)
    seats = engine_seat_map(capture, decisions)
    worlds = []
    for reverse in (False, True):
        cpp, tape = setup_world(capture, decisions, reverse)
        worlds.append(
            {"cpp": cpp, "tape": tape, "samples": [], "skipped": [], "reverse": reverse}
        )

    for source_index, decision in enumerate(decisions):
        controller, candidates = action_candidates(decision, capture)
        candidate_ids = {candidate["action_id"] for candidate in candidates}
        next_worlds = []
        for world in worlds:
            try:
                _consume_runtime_chance(world, decision, world["reverse"])
            except Quarantine:
                continue
            _finish_sample(world)
            if not _compatible_state(world["cpp"], decision, seats):
                continue
            state = world["cpp"].state
            actor = state.current_player()
            matches = sorted(candidate_ids & set(state.legal_actions()))
            if (
                not matches
                and controller == "actionSkipTriggerUnpreparedConspiracy"
            ):
                world["skipped"].append(source_index)
                next_worlds.append(world)
                continue
            if (
                not matches
                and controller != "actionSkipTriggerUnpreparedConspiracy"
            ):
                skips = [
                    action_id
                    for action_id in state.legal_actions()
                    if state.action_to_string(actor, action_id)
                    == "skip_trigger_unprepared_conspiracy()"
                ]
                if skips:
                    state.apply_action(skips[0])
                    state = world["cpp"].state
                    actor = state.current_player()
                    matches = sorted(
                        candidate_ids & set(state.legal_actions())
                    )
            for action in matches:
                child = _clone_world(world)
                sample = _sample(
                    child["cpp"].state, actor, action, source_index, controller
                )
                child["cpp"].state.apply_action(action)
                child["samples"].append(sample)
                payment_state = child["cpp"].state
                payment_legal = {
                    action_id: payment_state.action_to_string(
                        payment_state.current_player(), action_id
                    )
                    for action_id in payment_state.legal_actions()
                }
                payment_choices = _payment_action(decision, payment_legal)
                if not payment_choices:
                    next_worlds.append(child)
                    continue
                _finish_sample(child)
                for payment_action in payment_choices:
                    paid = _clone_world(child)
                    payment_actor = paid["cpp"].state.current_player()
                    payment_sample = _sample(
                        paid["cpp"].state,
                        payment_actor,
                        payment_action,
                        source_index,
                        "choose_payment_symbol",
                    )
                    paid["cpp"].state.apply_action(payment_action)
                    paid["samples"].append(payment_sample)
                    next_worlds.append(paid)
        worlds = next_worlds
        if not worlds:
            raise Quarantine(f"no_compatible_world_at_decision_{source_index}")
        if len(worlds) > 256:
            raise Quarantine("compatible_world_limit_exceeded")

    completed = []
    for world in worlds:
        if json.loads(world["cpp"].state.serialize())["data"]["pending_shuffle"]:
            continue
        _finish_sample(world)
        terminal = world["cpp"].canonical_state()["terminal"]
        if terminal["reason"] != capture["result"]["victory"]:
            continue
        winner = capture["result"].get("winner_id")
        if winner is not None and terminal["winner"] != seats[int(winner)]:
            continue
        expected_scores = capture["result"].get("scores")
        if expected_scores and [
            int(expected_scores[str(local)])
            for local, _ in sorted(seats.items(), key=lambda item: item[1])
        ] != [
            int(player["score_total"])
            for player in world["cpp"].canonical_state()["players"]
        ]:
            continue
        completed.append(world)
    if not completed:
        raise Quarantine("no_compatible_terminal_world")

    trajectories = {
        _training_trajectory_hash(world["samples"])
        for world in completed
    }
    if len(trajectories) != 1:
        raise Quarantine("ambiguous_training_trajectory")
    return completed


def inspect_capture(capture):
    decisions = decision_stream(capture)
    seats = engine_seat_map(capture, decisions)
    rows = []
    for decision in decisions:
        controller, candidates = action_candidates(decision, capture)
        rows.append(
            {
                "actor": seats[decision["active_seat"]],
                "controller": controller,
                "candidate_action_ids": [candidate["action_id"] for candidate in candidates],
            }
        )
    return {
        "schema_version": 1,
        "converter_version": CONVERTER_VERSION,
        "source_digest": capture["integrity"]["gamelogs_sha256"],
        "terminal": capture["result"]["victory"],
        "decisions": rows,
    }


def _check_expert_alignment(expert_samples, decision_count, skipped):
    expected = [
        index for index in range(decision_count) if index not in set(skipped)
    ]
    if len(expert_samples) != len(expected):
        raise Quarantine("expert_decision_count_mismatch")
    if [
        sample["source_decision_index"] for sample in expert_samples
    ] != expected:
        raise Quarantine("expert_decision_order_mismatch")


def convert_capture(capture):
    worlds = replay_worlds(capture)
    world = worlds[0]
    decisions = decision_stream(capture)
    samples = [
        {
            **{
                key: value
                for key, value in sample.items()
                if key != "next_information_state"
            },
            "next_information_state_sha256": semantic_hash(
                sample["next_information_state"]
            ),
        }
        if "next_information_state" in sample
        else sample
        for sample in world["samples"]
    ]
    expert_samples = [
        sample
        for sample in samples
        if sample["subdecision"] != "choose_payment_symbol"
    ]
    _check_expert_alignment(expert_samples, len(decisions), world["skipped"])
    if any("next_information_state_sha256" not in sample for sample in samples):
        raise Quarantine("missing_next_information_state")

    source_digest = capture["integrity"]["gamelogs_sha256"]
    terminal = capture["result"]["victory"]
    returns = tuple(int(value) for value in world["cpp"].state.returns())
    if len(returns) != 2 or any(value not in (-1, 0, 1) for value in returns):
        raise Quarantine("invalid_terminal_returns")
    rows = [
        {
            "source_digest": source_digest,
            "terminal": terminal,
            "target_return": returns[sample["actor"]],
            **sample,
        }
        for sample in samples
    ]
    controllers = {
        action_candidates(decision, capture)[0] for decision in decisions
    }
    notification_types = {
        note["type"]
        for packet in capture["replay"]["packets"]
        for note in packet["notifications"]
    }
    compact = [
        {
            **sample,
            "information_state": semantic_hash(sample["information_state"]),
        }
        for sample in samples
    ]
    return rows, {
        "source_digest": source_digest,
        "terminal": terminal,
        "expert_decisions": len(expert_samples),
        "dataset_rows": len(rows),
        "completion_witnesses": len(worlds),
        "trajectory_sha256": semantic_hash(compact),
        "controllers": controllers,
        "notification_types": notification_types,
    }


def synthetic_draw_fixture():
    from tools.ai.rule_diff import CppAdapter, profile_trace

    trace = profile_trace(ROOT, "draw", seed=1)
    php = PhpAdapter(ROOT).start_recording(seed=1)
    cpp = CppAdapter().start(php.chance_tape)
    samples = []

    def apply(canonical):
        if php.legal_actions() != cpp.legal_actions():
            raise Quarantine("draw_legal_actions_diverged")
        actor = cpp.state.current_player()
        legal_actions = tuple(sorted(cpp.state.legal_actions()))
        matches = [
            action
            for action in legal_actions
            if cpp.state.action_to_string(actor, action) == canonical
        ]
        if len(matches) != 1:
            raise Quarantine("draw_action_not_unique")
        sample = {
            "actor": actor,
            "information_state_sha256": semantic_hash(
                _tensor(cpp.state, actor)
            ),
            "legal_action_ids": legal_actions,
            "expert_action_id": matches[0],
        }
        events = php.apply_action(canonical)
        cpp.apply_action(canonical, events)
        sample["next_information_state_sha256"] = semantic_hash(
            _tensor(cpp.state, actor)
        )
        samples.append(sample)
        if php.canonical_state() != cpp.canonical_state():
            raise Quarantine("draw_next_state_diverged")

    try:
        for entry in trace["history"]:
            if php.canonical_state() != cpp.canonical_state():
                raise Quarantine("draw_state_diverged")
            apply(php.canonical_action(entry["action"], entry["data"]))
            while php.canonical_state()["phase"] == "choose_payment_plan":
                apply(sorted(php.legal_actions())[0])
        terminal = cpp.canonical_state()["terminal"]
        if terminal != {"reason": "draw", "winner": None, "returns": [0, 0]}:
            raise Quarantine("draw_terminal_mismatch")
        return {
            "fixture": "synthetic_draw:v1",
            "terminal": "draw",
            "decisions": len(samples),
            "trajectory_sha256": semantic_hash(samples),
        }
    finally:
        php.close()


def find_golden_captures(capture_root, targets_path):
    wanted = set(GOLDEN_SOURCE_DIGESTS)
    found = {}
    for table in targets_path.read_text(encoding="utf-8").splitlines():
        if not table.isdecimal():
            raise Quarantine("invalid_capture_target")
        path = capture_root / f"{table}.json"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as source:
            capture = json.load(source)
        digest = capture.get("integrity", {}).get("gamelogs_sha256")
        if digest not in wanted:
            continue
        if digest in found:
            raise Quarantine("duplicate_golden_source")
        found[digest] = capture
        if len(found) == len(wanted):
            break
    if set(found) != wanted:
        raise Quarantine("missing_golden_source")
    return [found[digest] for digest in GOLDEN_SOURCE_DIGESTS]


def _load_corpus_salt(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as target:
            target.write(secrets.token_bytes(32))
    if path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise Quarantine("corpus_salt_not_private")
    salt = path.read_bytes()
    if len(salt) < 32:
        raise Quarantine("corpus_salt_too_short")
    return salt


def _load_capture_paths(capture_root, source_list):
    source_list.parent.mkdir(parents=True, exist_ok=True)
    if not source_list.exists():
        tables = sorted(
            int(path.stem)
            for path in capture_root.glob("*.json")
            if path.stem.isdecimal()
        )
        descriptor = os.open(
            source_list,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.writelines(f"{table}\n" for table in tables)
    if (
        source_list.is_symlink()
        or stat.S_IMODE(source_list.stat().st_mode) != 0o600
    ):
        raise Quarantine("corpus_source_list_not_private")
    values = source_list.read_text(encoding="utf-8").splitlines()
    if (
        not values
        or any(not value.isdecimal() for value in values)
        or len(set(values)) != len(values)
    ):
        raise Quarantine("invalid_corpus_source_list")
    paths = [capture_root / f"{value}.json" for value in values]
    if any(not path.is_file() for path in paths):
        raise Quarantine("missing_frozen_capture_source")
    return paths, _file_sha256(source_list)


SNAPSHOT_ROW_CONTRACT = (
    "player_1_id",
    "player_2_id",
    "player_1_elo_before",
    "player_2_elo_before",
    "game_end_status",
)


def _snapshot_row_key(row):
    return tuple(row[field] for field in SNAPSHOT_ROW_CONTRACT)


def _load_snapshot_files(summary_path, games_path, targets_path):
    paths = {
        "summary.json": summary_path,
        "games.csv": games_path,
        "capture-targets-elo-gt-1800.txt": targets_path,
    }
    hashes = {name: _file_sha256(path) for name, path in paths.items()}
    registered = next(
        (entry for entry in SOURCE_SNAPSHOTS if entry["sha256"] == hashes),
        None,
    )
    if registered is None:
        raise Quarantine("source_snapshot_hash_mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("filters") != {
        "game_id": "1266",
        "pantheon_option_105": "1",
        "agora_option_110": "1",
        "table_status": "archive",
        "abandoned": False,
        "neutralized": False,
    }:
        raise Quarantine("source_snapshot_filter_mismatch")
    with games_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    metadata = {int(row["table_id"]): row for row in rows}
    if len(metadata) != len(rows):
        raise Quarantine("duplicate_snapshot_table")
    targets = {
        int(value)
        for value in targets_path.read_text(encoding="utf-8").splitlines()
        if value
    }
    derived_targets = {
        table_id
        for table_id, row in metadata.items()
        if float(row["player_1_elo_before"]) > 1800
        and float(row["player_2_elo_before"]) > 1800
    }
    if targets != derived_targets:
        raise Quarantine("source_target_membership_mismatch")
    return registered, metadata, targets, len(rows)


def _load_source_snapshot(
    summary_path,
    games_path,
    targets_path,
    extra_snapshot_roots=(),
):
    registered, metadata, targets, rows = _load_snapshot_files(
        summary_path,
        games_path,
        targets_path,
    )
    hashes = registered["sha256"]
    sources = [
        {
            "id": registered["id"],
            "window": registered["window"],
            "sha256": registered["sha256"],
            "metadata_rows": rows,
            "target_tables": len(targets),
        },
    ]
    metadata = dict(metadata)
    targets = set(targets)
    for root in extra_snapshot_roots:
        root = Path(root)
        extra_registered, extra_metadata, extra_targets, extra_rows = (
            _load_snapshot_files(*(root / name for name in SNAPSHOT_FILES))
        )
        if any(
            source["id"] == extra_registered["id"] for source in sources
        ):
            raise Quarantine("duplicate_source_snapshot")
        for table_id, row in extra_metadata.items():
            known = metadata.get(table_id)
            if known is not None:
                if _snapshot_row_key(known) != _snapshot_row_key(row):
                    raise Quarantine("source_snapshot_row_conflict")
                continue
            metadata[table_id] = row
        targets |= extra_targets
        sources.append(
            {
                "id": extra_registered["id"],
                "window": extra_registered["window"],
                "sha256": extra_registered["sha256"],
                "metadata_rows": extra_rows,
                "target_tables": len(extra_targets),
            },
        )
    return {
        "hashes": hashes,
        "metadata": metadata,
        "targets": targets,
        "metadata_rows": sum(source["metadata_rows"] for source in sources),
        "sources": tuple(sources),
    }


def _private_file(path, expected_sha256):
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise Quarantine("private_provenance_missing_or_exposed")
    if _file_sha256(path) != expected_sha256:
        raise Quarantine("private_provenance_hash_mismatch")
    return path.stat().st_size


def _source_record(path, salt):
    table_id = int(path.stem)
    record = {
        "path": path,
        "table_id": table_id,
        **_anonymous_ids(salt, table_id, (0, 0)),
        "group_known": False,
    }
    try:
        with path.open(encoding="utf-8") as source:
            capture = json.load(source)
        player_ids = tuple(int(player["source_id"]) for player in capture["players"])
        if len(player_ids) != 2 or len(set(player_ids)) != 2:
            raise ValueError
        record.update(_anonymous_ids(salt, table_id, player_ids))
        integrity = capture["integrity"]
        record.update(
            {
                "group_known": True,
                "source_digest": integrity["gamelogs_sha256"],
                "source_pair": tuple(
                    sorted(
                        (
                            integrity["selected_source_sha256"],
                            integrity["opponent_source_sha256"],
                        )
                    )
                ),
            }
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        record["error"] = "invalid_capture_source"
    return record


def _source_integrity_gate(
    record,
    capture,
    scratch_root,
    duplicate_digests,
    duplicate_pairs,
):
    path = record["path"]
    table_id = record["table_id"]
    if (
        path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or capture.get("kind") != CAPTURE_KIND
        or capture.get("schema_version") != 1
        or capture.get("source", {}).get("table_id") != table_id
    ):
        raise Quarantine("invalid_capture_source")
    players = capture.get("players", ())
    player_ids = tuple(int(player["source_id"]) for player in players)
    if (
        len(players) != 2
        or {int(player["local_id"]) for player in players} != {1, 2}
        or len(set(player_ids)) != 2
    ):
        raise Quarantine("invalid_capture_players")
    if capture.get("ruleset") != {
        "base_game": True,
        "pantheon": True,
        "agora": True,
    }:
        raise Quarantine("ineligible_ruleset")
    replay = capture.get("replay", {})
    training = capture.get("training", {})
    if (
        set(replay.get("initial_states", {})) != {"1", "2"}
        or training.get("perspectives") != [1, 2]
        or training.get("chance_tape") is not None
    ):
        raise Quarantine("missing_two_views")
    integrity = capture.get("integrity", {})
    required_hashes = (
        "selected_source_sha256",
        "opponent_source_sha256",
        "replay_html_sha256",
        "gamelogs_sha256",
    )
    if any(
        len(str(integrity.get(key, ""))) != 64
        or any(character not in "0123456789abcdef" for character in integrity[key])
        for key in required_hashes
    ):
        raise Quarantine("invalid_integrity_digest")
    if (
        integrity["gamelogs_sha256"] in duplicate_digests
        or tuple(
            sorted(
                (
                    integrity["selected_source_sha256"],
                    integrity["opponent_source_sha256"],
                )
            )
        )
        in duplicate_pairs
    ):
        raise Quarantine("duplicate_source_game")

    raw_paths = [
        scratch_root / f"bga-replay-{table_id}-player-{player_id}.json"
        for player_id in player_ids
    ]
    html_path = (
        scratch_root / f"bga-replay-{table_id}-player-{player_ids[0]}.html"
    )
    verified_bytes = (
        _private_file(raw_paths[0], integrity["selected_source_sha256"])
        + _private_file(raw_paths[1], integrity["opponent_source_sha256"])
        + _private_file(html_path, integrity["replay_html_sha256"])
    )
    legacy_revalidated = False
    if integrity.get("player_logs_identical") is not True:
        if "player_logs_identical" in integrity:
            raise Quarantine("player_logs_differ")
        with raw_paths[0].open(encoding="utf-8") as source:
            selected_logs = json.load(source)["gamelogs"]
        with raw_paths[1].open(encoding="utf-8") as source:
            opponent_logs = json.load(source)["gamelogs"]
        if selected_logs != opponent_logs:
            raise Quarantine("player_logs_differ")
        legacy_revalidated = True

    return {
        "verified_bytes": verified_bytes,
        "legacy_revalidated": legacy_revalidated,
    }


def _eligibility_gate(record, capture, snapshot):
    table_id = record["table_id"]
    player_ids = {
        int(player["source_id"]) for player in capture["players"]
    }
    row = snapshot["metadata"].get(table_id)
    if table_id not in snapshot["targets"]:
        raise Quarantine("outside_frozen_target")
    if row is None or {
        int(row["player_1_id"]),
        int(row["player_2_id"]),
    } != player_ids:
        raise Quarantine("source_snapshot_player_mismatch")
    if (
        float(row["player_1_elo_before"]) <= 1800
        or float(row["player_2_elo_before"]) <= 1800
    ):
        raise Quarantine("source_elo_not_above_1800")
    if (
        row["game_end_status"] != "normal_end"
        or capture.get("result", {}).get("victory") not in ALLOWED_TERMINALS
    ):
        raise Quarantine("ineligible_terminal")


def _write_private_jsonl(path, game_id, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    digest = hashlib.sha256()
    counts = {
        "seats": Counter(),
        "phases": Counter(),
        "ages": Counter(),
        "action_families": Counter(),
        "terminal_samples": Counter(),
    }
    state_masks = []
    sample_count = 0
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        for row in rows:
            if row["subdecision"] == "choose_payment_symbol":
                continue
            exported = {
                "game_id": game_id,
                "decision_index": row["source_decision_index"],
                "information_state": row["information_state"],
                "legal_action_ids": row["legal_action_ids"],
                "expert_action_id": row["expert_action_id"],
                "actor": row["actor"],
                "phase": row["phase"],
                "age": row["age"],
                "terminal": row["terminal"],
                "target_return": row["target_return"],
                "action_family": row["subdecision"],
            }
            line = f"{canonical_json(exported)}\n"
            target.write(line)
            digest.update(line.encode())
            sample_count += 1
            counts["seats"][str(row["actor"])] += 1
            counts["phases"][str(row["phase"])] += 1
            counts["ages"][str(row["age"])] += 1
            counts["action_families"][row["subdecision"]] += 1
            counts["terminal_samples"][row["terminal"]] += 1
            state_masks.append(
                (
                    semantic_hash(row["information_state"]),
                    tuple(row["legal_action_ids"]),
                )
            )
    return {
        "dataset_file": str(path),
        "dataset_sha256": digest.hexdigest(),
        "dataset_bytes": path.stat().st_size,
        "samples": sample_count,
        "counts": {
            name: dict(sorted(counter.items()))
            for name, counter in counts.items()
        },
        "state_masks": state_masks,
    }


def _aggregate_corpus_counts(game_ids, games):
    selected = [games[game_id] for game_id in game_ids]
    counters = {
        name: Counter()
        for name in (
            "seats",
            "phases",
            "ages",
            "action_families",
            "terminal_samples",
        )
    }
    terminal_games = Counter()
    for game in selected:
        terminal_games[game["terminal"]] += 1
        for name, counter in counters.items():
            counter.update(game["counts"][name])
    return {
        "games": len(selected),
        "groups": len({game["group_id"] for game in selected}),
        "samples": sum(game["samples"] for game in selected),
        "seats": dict(sorted(counters["seats"].items())),
        "phases": dict(sorted(counters["phases"].items())),
        "ages": dict(sorted(counters["ages"].items())),
        "action_families": dict(
            sorted(counters["action_families"].items())
        ),
        "terminal_games": dict(sorted(terminal_games.items())),
        "terminal_samples": dict(
            sorted(counters["terminal_samples"].items())
        ),
    }


def _golden_game_ids_for_corpus(records, admitted):
    requested_digests = {
        record.get("source_digest")
        for record in records
        if record.get("source_digest") in GOLDEN_SOURCE_DIGESTS
    }
    admitted_golden = {
        game["source_digest"]: game["game_id"]
        for game in admitted
        if game["source_digest"] in GOLDEN_SOURCE_DIGESTS
    }
    if set(admitted_golden) != requested_digests:
        raise Quarantine("golden_source_not_admitted")
    return set(admitted_golden.values())


def write_corpus_bundle(
    capture_root,
    source_list,
    scratch_root,
    summary_path,
    games_path,
    targets_path,
    salt_path,
    output,
    extra_snapshot_roots=(),
):
    salt = _load_corpus_salt(salt_path)
    snapshot = _load_source_snapshot(
        summary_path,
        games_path,
        targets_path,
        extra_snapshot_roots,
    )
    capture_paths, source_list_sha256 = _load_capture_paths(
        capture_root,
        source_list,
    )
    records = [_source_record(path, salt) for path in capture_paths]
    digest_counts = Counter(
        record.get("source_digest") for record in records
        if record.get("source_digest")
    )
    pair_counts = Counter(
        record.get("source_pair") for record in records
        if record.get("source_pair")
    )
    duplicate_digests = {
        value for value, count in digest_counts.items() if count > 1
    }
    duplicate_pairs = {
        value for value, count in pair_counts.items() if count > 1
    }

    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o700)
    dataset_root = output / "games"
    dataset_root.mkdir(exist_ok=True)
    dataset_root.chmod(0o700)
    quarantine = []
    candidates = []
    state_masks = defaultdict(lambda: defaultdict(set))
    source_eligible = 0
    integrity_passed = 0
    verified_bytes = 0
    legacy_revalidated = 0

    def reject(record, stage, reason):
        evidence = {
            "game_id": record["game_id"],
            "stage": stage,
            "reason": reason,
        }
        if record["group_known"]:
            evidence["group_id"] = record["group_id"]
        quarantine.append(evidence)

    for record in sorted(records, key=lambda value: value["game_id"]):
        if record.get("error"):
            reject(record, "source", record["error"])
            continue
        try:
            with record["path"].open(encoding="utf-8") as source:
                capture = json.load(source)
            integrity = _source_integrity_gate(
                record,
                capture,
                scratch_root,
                duplicate_digests,
                duplicate_pairs,
            )
        except Quarantine as error:
            reject(record, "source", str(error))
            continue
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            reject(record, "source", "invalid_capture_source")
            continue
        integrity_passed += 1
        verified_bytes += integrity["verified_bytes"]
        legacy_revalidated += int(integrity["legacy_revalidated"])
        try:
            _eligibility_gate(record, capture, snapshot)
        except Quarantine as error:
            reject(record, "eligibility", str(error))
            continue
        source_eligible += 1
        try:
            rows, evidence = convert_capture(capture)
        except Quarantine as error:
            reject(record, "canonical", str(error))
            continue
        except (KeyError, TypeError, ValueError):
            reject(record, "canonical", "invalid_canonical_input")
            continue

        dataset_path = dataset_root / f"{record['game_id']}.jsonl"
        written = _write_private_jsonl(dataset_path, record["game_id"], rows)
        if written["samples"] != evidence["expert_decisions"]:
            raise Quarantine("corpus_expert_decision_count_mismatch")
        for state_digest, legal_actions in written.pop("state_masks"):
            state_masks[state_digest][legal_actions].add(record["game_id"])
        candidates.append(
            {
                "game_id": record["game_id"],
                "group_id": record["group_id"],
                "source_digest": record["source_digest"],
                "terminal": evidence["terminal"],
                "trajectory_sha256": evidence["trajectory_sha256"],
                "completion_witnesses": evidence["completion_witnesses"],
                **written,
                "dataset_file": str(dataset_path.relative_to(output)),
            }
        )

    conflicted_games = set()
    for masks in state_masks.values():
        if len(masks) > 1:
            conflicted_games.update(
                game_id
                for game_ids in masks.values()
                for game_id in game_ids
            )
    admitted = []
    for game in candidates:
        if game["game_id"] in conflicted_games:
            (output / game["dataset_file"]).unlink()
            reject(
                {
                    "game_id": game["game_id"],
                    "group_id": game["group_id"],
                    "group_known": True,
                },
                "canonical",
                "same_information_state_different_legal_masks",
            )
        else:
            admitted.append(game)
    golden_game_ids = _golden_game_ids_for_corpus(records, admitted)
    for game in admitted:
        game.pop("source_digest")
    if len(admitted) + len(quarantine) != len(records):
        raise Quarantine("corpus_audit_count_mismatch")

    split = _freeze_splits(admitted, golden_game_ids)
    for game in admitted:
        game["split"] = split["assignment"][game["game_id"]]
    games_by_id = {game["game_id"]: game for game in admitted}
    dataset_files = [
        {
            "game_id": game["game_id"],
            "dataset_file": game["dataset_file"],
            "dataset_sha256": game["dataset_sha256"],
        }
        for game in sorted(admitted, key=lambda value: value["game_id"])
    ]
    dataset_sha256 = semantic_hash(dataset_files)
    subsets = {}
    for name, game_ids in split["subsets"].items():
        subsets[name] = {
            "target_games": int(name) if name.isdecimal() else "all",
            "game_ids": game_ids,
            "group_ids": tuple(
                sorted({games_by_id[game_id]["group_id"] for game_id in game_ids})
            ),
            "counts": _aggregate_corpus_counts(game_ids, games_by_id),
        }
    schema_manifest_path = ROOT / "cpp/generated/schema_manifest.json"
    schema_manifest = json.loads(
        schema_manifest_path.read_text(encoding="utf-8")
    )
    quarantine.sort(key=lambda value: value["game_id"])
    reason_counts = Counter(
        item["reason"] for item in quarantine
    )
    stage_counts = Counter(
        item["stage"] for item in quarantine
    )
    manifest = {
        "corpus_schema_version": 1,
        "converter_version": CONVERTER_VERSION,
        "contracts": {
            "source_contract_id": SOURCE_CONTRACT_ID,
            "source_contract_sha256": semantic_hash(SOURCE_CONTRACT),
            "split_version": SPLIT_VERSION,
            "schema_version": schema_manifest["schema_version"],
            "schema_input_sha256": schema_manifest["input_sha256"],
            "schema_manifest_sha256": _file_sha256(schema_manifest_path),
            "action_count": schema_manifest["action_count"],
            "action_registry_sha256": schema_manifest["action_sha256"],
            "converter_sha256": _file_sha256(Path(__file__)),
            "salt_sha256": hashlib.sha256(salt).hexdigest(),
            "source_list_sha256": source_list_sha256,
        },
        "source_audit": {
            "capture_files": len(records),
            "integrity_passed": integrity_passed,
            "source_eligible": source_eligible,
            "canonical_admitted": len(admitted),
            "quarantined": len(quarantine),
            "stage_counts": dict(sorted(stage_counts.items())),
            "reason_counts": dict(sorted(reason_counts.items())),
            "snapshot": {
                "metadata_rows": snapshot["metadata_rows"],
                "target_tables": len(snapshot["targets"]),
                "sha256": snapshot["hashes"],
                "sources": [
                    dict(source) for source in snapshot.get("sources", ())
                ],
            },
            "provenance": {
                "raw_json_files_verified": integrity_passed * 2,
                "html_files_verified": integrity_passed,
                "bytes_verified": verified_bytes,
                "legacy_player_logs_revalidated": legacy_revalidated,
            },
            "quarantine": quarantine,
        },
        "dataset": {
            "format": "per-game-jsonl-v1",
            "schema": {
                "information_state": {"dtype": "int16", "shape": [18134]},
                "legal_action_ids": "sorted-unique-int32",
                "expert_action_id": "int32",
                "target_return": [-1, 0, 1],
                "weight": "one-per-real-expert-decision",
            },
            "dataset_sha256": dataset_sha256,
            "dataset_bytes": sum(game["dataset_bytes"] for game in admitted),
            "games": sorted(admitted, key=lambda value: value["game_id"]),
            "counts": _aggregate_corpus_counts(
                tuple(games_by_id),
                games_by_id,
            ),
        },
        "split": {
            "version": SPLIT_VERSION,
            "heldout_target_ratio": 0.1,
            "golden_group_ids": split["golden_group_ids"],
            "bc_train": {
                "game_ids": split["bc_train"],
                "group_ids": split["train_group_ids"],
                "counts": _aggregate_corpus_counts(
                    split["bc_train"],
                    games_by_id,
                ),
            },
            "bc_holdout": {
                "game_ids": split["bc_holdout"],
                "group_ids": split["holdout_group_ids"],
                "counts": _aggregate_corpus_counts(
                    split["bc_holdout"],
                    games_by_id,
                ),
            },
            "subsets": subsets,
        },
    }
    manifest["manifest_sha256"] = semantic_hash(manifest)
    manifest_path = output / "manifest.json"
    descriptor = os.open(
        manifest_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(f"{canonical_json(manifest)}\n")
    return manifest


def dataset_bundle(captures, include_golden_gate):
    rows = []
    games = []
    controllers = set()
    notification_types = set()
    for capture in captures:
        game_rows, game = convert_capture(capture)
        rows.extend(game_rows)
        controllers.update(game.pop("controllers"))
        notification_types.update(game.pop("notification_types"))
        games.append(game)

    terminals = {game["terminal"] for game in games}
    draw = synthetic_draw_fixture() if include_golden_gate else None
    if include_golden_gate:
        if len(captures) != 5:
            raise Quarantine("golden_game_count_mismatch")
        if controllers != set(_registry()["families"]):
            raise Quarantine("golden_action_family_coverage_mismatch")
        if len(notification_types) != 44:
            raise Quarantine("golden_notification_coverage_mismatch")
        if terminals != {"civilian", "military", "scientific", "political"}:
            raise Quarantine("golden_terminal_coverage_mismatch")

    dataset_payload = "".join(
        f"{canonical_json(row)}\n"
        for row in rows
    )
    dataset_sha256 = hashlib.sha256(dataset_payload.encode()).hexdigest()
    manifest = {
        "schema_version": 1,
        "converter_version": CONVERTER_VERSION,
        "dataset_file": "dataset.jsonl",
        "dataset_sha256": dataset_sha256,
        "dataset_rows": len(rows),
        "source_digests": [game["source_digest"] for game in games],
        "games": games,
        "coverage": {
            "action_families": sorted(controllers),
            "notification_types": sorted(notification_types),
            "terminals": sorted(terminals),
        },
        "synthetic_fixtures": [] if draw is None else [draw],
        "deterministic_replay_verified": True,
    }
    return dataset_payload, manifest


def write_deterministic_bundle(captures, output, include_golden_gate):
    dataset_payload, manifest = dataset_bundle(captures, include_golden_gate)
    repeated_payload, repeated_manifest = dataset_bundle(
        captures, include_golden_gate
    )
    if (
        hashlib.sha256(dataset_payload.encode()).digest()
        != hashlib.sha256(repeated_payload.encode()).digest()
        or semantic_hash(manifest) != semantic_hash(repeated_manifest)
    ):
        raise Quarantine("nondeterministic_conversion")
    manifest = {
        **manifest,
        "manifest_sha256": semantic_hash(manifest),
    }
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = output / manifest["dataset_file"]
    manifest_path = output / "manifest.json"
    dataset_path.write_text(dataset_payload, encoding="utf-8")
    manifest_path.write_text(f"{canonical_json(manifest)}\n", encoding="utf-8")
    dataset_path.chmod(0o600)
    manifest_path.chmod(0o600)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", nargs="?", type=Path)
    parser.add_argument("--golden", action="store_true")
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument(
        "--capture-root",
        type=Path,
        default=ROOT / "training-games/bga",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=(
            ROOT
            / "training-games/bga/alltime-elo-top100-1y"
            / "capture-targets-elo-gt-1800.txt"
        ),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=(
            ROOT
            / "training-games/bga/alltime-elo-top100-1y"
            / "summary.json"
        ),
    )
    parser.add_argument(
        "--games",
        type=Path,
        default=(
            ROOT
            / "training-games/bga/alltime-elo-top100-1y"
            / "games.csv"
        ),
    )
    parser.add_argument(
        "--extra-snapshot",
        type=Path,
        action="append",
        help=(
            "directory of an additional registered source snapshot "
            "(summary.json, games.csv, capture-targets-elo-gt-1800.txt); "
            "repeatable, corpus mode only"
        ),
    )
    parser.add_argument(
        "--scratch-root",
        type=Path,
        default=ROOT / ".scratch",
    )
    parser.add_argument(
        "--source-list",
        type=Path,
        default=ROOT / "training-games/bga/corpus-source-v1.txt",
    )
    parser.add_argument(
        "--salt",
        type=Path,
        default=ROOT / "training-games/bga/.corpus-hmac-salt",
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    args = parser.parse_args()
    if sum((args.golden, args.corpus, args.capture is not None)) != 1:
        parser.error("choose exactly one of CAPTURE, --golden, or --corpus")
    if args.extra_snapshot and not args.corpus:
        parser.error("--extra-snapshot requires --corpus")
    try:
        if args.corpus:
            output = args.output or ROOT / "artifacts/bga-canonical/corpus"
            result = write_corpus_bundle(
                args.capture_root,
                args.source_list,
                args.scratch_root,
                args.summary,
                args.games,
                args.targets,
                args.salt,
                output,
                tuple(args.extra_snapshot or ()),
            )
        else:
            output = args.output or ROOT / "artifacts/bga-canonical/golden"
            if args.golden:
                captures = find_golden_captures(
                    args.capture_root,
                    args.targets,
                )
            else:
                with args.capture.open(encoding="utf-8") as source:
                    captures = [json.load(source)]
            result = write_deterministic_bundle(
                captures,
                output,
                args.golden,
            )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"quarantine:{error}") from error
    summary = {
        "dataset_sha256": (
            result["dataset"]["dataset_sha256"]
            if args.corpus
            else result["dataset_sha256"]
        ),
        "manifest_sha256": result["manifest_sha256"],
    }
    if args.corpus:
        summary.update(
            {
                "admitted_games": result["source_audit"][
                    "canonical_admitted"
                ],
                "quarantined_games": result["source_audit"]["quarantined"],
                "samples": result["dataset"]["counts"]["samples"],
            }
        )
    else:
        summary["dataset_rows"] = result["dataset_rows"]
    print(canonical_json(summary))


if __name__ == "__main__":
    main()
