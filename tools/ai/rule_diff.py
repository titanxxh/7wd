import json
import subprocess


CHANCE_SCOPE_REGISTRY_HASH = "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0"
MATERIAL_KINDS = (
    "wonder",
    "building",
    "progress_token",
    "divinity",
    "conspiracy",
    "decree",
    "mythology_token",
    "offering_token",
)
MATERIAL_COUNTS = (16, 91, 15, 16, 16, 16, 10, 3)
MATERIAL_OFFSETS = (0, 16, 107, 122, 138, 154, 170, 180)
PHP_PHASES = {
    1: "game_setup",
    5: "select_wonder",
    10: "wonder_selected",
    15: "next_age",
    20: "select_start_player",
    25: "start_player_selected",
    30: "player_turn",
    31: "choose_conspirator_action",
    32: "choose_conspiracy",
    33: "choose_conspire_remnant_position",
    34: "senate_actions",
    35: "place_influence",
    36: "move_influence",
    37: "remove_influence",
    38: "trigger_unprepared_conspiracy",
    39: "construct_building_from_box",
    40: "construct_last_row_building",
    41: "destroy_constructed_wonder",
    42: "discard_available_card",
    43: "lock_progress_token",
    44: "move_decree",
    45: "choose_progress_token",
    46: "swap_building",
    47: "take_building",
    48: "take_unconstructed_wonder",
    49: "player_switch",
    50: "choose_and_place_divinity",
    51: "deconstruct_wonder",
    52: "construct_wonder_with_discarded_building",
    53: "choose_enki_progress_token",
    54: "place_snake_token",
    55: "discard_age_card",
    56: "place_minerva_token",
    57: "discard_military_token",
    58: "apply_military_token",
    59: "choose_divinity_from_top_cards",
    61: "choose_divinity_deck",
    62: "choose_divinity_from_deck",
    65: "choose_opponent_building",
    75: "choose_progress_token_from_box",
    85: "choose_discarded_building",
    95: "next_player_turn",
    98: "game_end_debug",
    99: "terminal",
}
CPP_PHASES = (
    "game_setup",
    "chance",
    "select_wonder",
    "terminal",
    "choose_progress_token",
    "select_start_player",
    "player_turn",
    "choose_discarded_building",
    "choose_progress_token_from_box",
    "choose_and_place_divinity",
    "choose_opponent_building",
    "choose_conspiracy",
    "choose_conspire_remnant_position",
    "trigger_prepared_conspiracy",
    "trigger_unprepared_conspiracy",
    "choose_conspirator_action",
    "senate_actions_left",
    "senate_actions_center",
    "senate_actions_right",
    "place_influence",
    "place_influence_forced",
    "move_influence",
    "choose_divinity_deck",
    "choose_divinity_from_deck",
    "choose_enki_progress_token",
    "place_snake_token",
    "take_building",
    "discard_age_card",
    "deconstruct_wonder",
    "construct_wonder_with_discarded_building",
    "take_unconstructed_wonder",
    "place_minerva_token",
    "discard_military_token",
    "apply_military_token",
    "choose_divinity_from_top_cards",
    "remove_influence",
    "construct_building_from_box",
    "construct_last_row_building",
    "discard_available_card_required",
    "discard_available_card_optional",
    "lock_progress_token",
    "move_decree",
    "swap_building",
    "destroy_constructed_wonder",
    "resolve_military_step",
    "end_military_batch",
    "check_immediate_terminal",
    "reveal_draft_after_conspiracy_discard",
    "choose_payment_plan",
)
AGORA_ROWS = {
    1: ((5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (1, 3, 5, 7, 9, 11, 13)),
    2: ((1, 3, 5, 7, 9, 11, 13), (2, 4, 6, 8, 10, 12), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9)),
    3: ((6, 8), (5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9), (6, 8)),
}
TOKEN_POSITIONS = {"mythology_token": (4, 6, 12, 14, 17), "offering_token": (7, 9, 12)}
FLAG_NAMES = ("face_up", "constructed", "prepared", "triggered", "locked", "snake_marked")
PAYMENT_SYMBOLS = ("coin", "clay", "wood", "stone", "glass", "papyrus")
ZONE_NAMES = (
    "box",
    "deck",
    "selection",
    "board",
    "draft_pool",
    "discard",
    "player_area",
    "wonder_foundation",
    "conspiracy_foundation",
    "pantheon",
    "senate",
)


def material_index(kind, material_id):
    return MATERIAL_OFFSETS[MATERIAL_KINDS.index(kind)] + material_id - 1


def material_ref(index):
    for kind, offset, count in zip(MATERIAL_KINDS, MATERIAL_OFFSETS, MATERIAL_COUNTS):
        if offset <= index < offset + count:
            return kind, index - offset + 1
    raise ValueError(f"Unknown material index: {index}")


def draft_position(age, slot):
    remaining = slot
    for row, columns in enumerate(AGORA_ROWS[age], 1):
        if remaining < len(columns):
            return age * 1000 + row * 100 + columns[remaining]
        remaining -= len(columns)
    raise ValueError(f"Unknown draft slot: {age}:{slot}")


def flags(mask):
    return [name for bit, name in enumerate(FLAG_NAMES) if mask & (1 << bit)]


def seat(player_id):
    if player_id in (1, "1"):
        return 0
    if player_id in (2, "2"):
        return 1
    return None


def canonical_observation(state, player, legal_actions):
    materials = []
    for index, material in enumerate(state["materials"]):
        known = material["known_to"] & (1 << player)
        visible_flags = [
            flag for flag in material["flags"]
            if flag != "locked" or known
        ]
        materials.append(
            {
                "identity": f'{material["kind"]}:{material["id"]}' if known else None,
                "zone": material["zone"],
                "position": material["position"],
                "owner": material["owner"],
                "flags": visible_flags,
                "sort_identity": index + 1 if known else 0,
            }
        )
    materials.sort(
        key=lambda material: (
            ZONE_NAMES.index(material["zone"]),
            -1 if material["owner"] is None else material["owner"],
            material["position"],
            sum(1 << FLAG_NAMES.index(flag) for flag in material["flags"]),
            material["sort_identity"],
        )
    )
    for material in materials:
        del material["sort_identity"]
    return {
        "player": player,
        "phase": state["phase"],
        "actor": state["actor"],
        "pending": state["pending"],
        "players": state["players"],
        "tracks": state["tracks"],
        "senate_influence": state["senate_influence"],
        "senate_reserve": state["senate_reserve"],
        "materials": materials,
        "terminal": state["terminal"],
        "legal_actions": sorted(legal_actions) if state["actor"] == player else [],
    }


def profile_trace(root, profile, seed=1):
    result = subprocess.run(
        ["node", "tools/ai/profile_trace.mjs", profile, str(seed)],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def wonder_trace(root, wonder_id):
    result = subprocess.run(
        ["node", "tools/ai/wonder_trace.mjs", str(wonder_id)],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


class PhpAdapter:
    def __init__(self, root):
        self.root = root
        self.response = None
        self._process = None

    @property
    def runtime_pid(self):
        return self._runtime().pid

    @property
    def runtime_returncode(self):
        return None if self._process is None else self._process.poll()

    def _runtime(self):
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen(
                ["php", "local/php/BgaRuntime.php", "--jsonl"],
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._process

    def close(self):
        if self._process is None:
            return
        process = self._process
        if process.poll() is None:
            process.stdin.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=2)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    def __del__(self):
        self.close()

    def start_recording(self, seed):
        return self._start(seed, {"mode": "record"})

    def start_replaying(self, seed, chance_tape):
        return self._start(seed, {"mode": "replay", "tape": chance_tape})

    def _start(self, seed, chance):
        request = {"type": "bootstrap", "seed": seed, "chance": chance, "rulesOnly": True}
        self.response = self._request(request)
        self.knowledge = {}
        self._pending_payment = None
        self._legal_cache = None
        self._remember_active_materials()
        return self

    def _request(self, request):
        response = self._request_raw(request)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "PHP runtime failed"))
        return response

    def _request_raw(self, request):
        process = self._runtime()
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        output = process.stdout.readline()
        if output == "":
            error = process.stderr.read()
            raise RuntimeError(error or "PHP JSONL runtime stopped")
        return json.loads(output)

    @property
    def chance_tape(self):
        return self.response["chanceTape"]

    @property
    def chance_cursor(self):
        return self.response["chanceCursor"]

    @property
    def chance_scope_registry_hash(self):
        return self.response["chanceScopeRegistryHash"]

    @property
    def action_family_count(self):
        return len(self._action_schema()["families"])

    @property
    def action_registry_size(self):
        return len(self._action_entries())

    @property
    def synthetic_payment_actions(self):
        return {f"choose_payment_symbol({symbol})" for symbol in PAYMENT_SYMBOLS}

    def legal_actions(self):
        if self._pending_payment is not None:
            return set(self._pending_payment["options"])
        if self._legal_cache is not None:
            return set(self._legal_cache)
        self._ensure_active_view()
        snapshot = self.response["snapshot"]
        possible = set(self.response["gamedatas"]["gamestate"].get("possibleactions", []))
        if not possible:
            return set()
        candidates = []
        for family in self._action_schema()["families"]:
            if family["controller"] not in possible:
                continue
            for canonical, data in self._family_candidates(family):
                if not self._candidate_matches_args(family["kind"], data):
                    continue
                candidates.append({"key": canonical, "action": family["controller"], "data": data})
        response = self._request(
            {
                "type": "validate_actions",
                "snapshot": snapshot,
                "viewerId": snapshot["activePlayerId"],
                "candidates": candidates,
            }
        )
        self._legal_cache = frozenset(response["legal"])
        return set(self._legal_cache)

    def _ensure_active_view(self):
        active_player_id = self.response["snapshot"]["activePlayerId"]
        if self.response["gamedatas"]["me_id"] == active_player_id:
            return
        view = self._request(
            {
                "type": "view",
                "snapshot": self.response["snapshot"],
                "viewerId": active_player_id,
                "rulesOnly": True,
            }
        )
        self.response["gamedatas"] = view["gamedatas"]
        self.response["viewHtml"] = view["viewHtml"]

    def canonical_action(self, controller, data):
        legal = self.legal_actions()
        matches = []
        for family in self._action_schema()["families"]:
            if family["controller"] != controller:
                continue
            for canonical, candidate in self._family_candidates(family):
                if candidate == data and canonical in legal:
                    matches.append(canonical)
        if len(matches) != 1:
            raise ValueError(
                f"PHP action must map to exactly one legal canonical action: "
                f"{controller} {data} -> {matches}"
            )
        return matches[0]

    def _candidate_matches_args(self, kind, data):
        gamestate = self.response["gamedatas"]["gamestate"]
        args = gamestate["args"]
        if kind == "choose_divinity_from_deck":
            candidates = args.get("divinities", {})
            return ("divinityIdToTop" in data) == (len(candidates) > 2)
        if gamestate["name"] != "playerTurn":
            return True
        available = {
            card["building"]
            for card in args.get("draftpool", {}).get("cards", [])
            if card.get("available") and "building" in card
        }
        if kind in ("construct_building", "discard_building"):
            return data["buildingId"] in available
        if kind == "construct_wonder":
            player_id = str(self.response["snapshot"]["activePlayerId"])
            wonders = {
                wonder["wonder"]
                for wonder in args.get("wondersSituation", {}).get(player_id, [])
                if not wonder["constructed"]
            }
            return data["buildingId"] in available and data["wonderId"] in wonders
        if kind == "prepare_conspiracy":
            private = args.get("_private", {}).get("myConspiracies", {})
            cards = private.values() if isinstance(private, dict) else private
            return data["buildingId"] in available and data["conspiracyId"] in {
                card["id"] for card in cards
            }
        return True

    def apply_action(self, canonical):
        if self._pending_payment is not None:
            pending = self._pending_payment
            if canonical not in pending["options"]:
                raise ValueError(f"Illegal PHP synthetic payment action: {canonical}")
            symbol = canonical.removeprefix("choose_payment_symbol(").removesuffix(")")
            snapshot = self.response["snapshot"]
            self.response = self._request(
                {
                    "type": "action",
                    "snapshot": snapshot,
                    "viewerId": snapshot["activePlayerId"],
                    "action": pending["family"]["controller"],
                    "data": pending["data"],
                    "paymentSymbol": symbol,
                    "rulesOnly": True,
                }
            )
            self._forget_hidden_progress_locations()
            self._remember_public_materials()
            self._remember_active_materials()
            self._pending_payment = None
            self._legal_cache = None
            return self.response["consumedChanceEvents"]
        family, data = self._decode_action(canonical)
        snapshot = self.response["snapshot"]
        actor = seat(snapshot["activePlayerId"])
        treason_candidates = set()
        progress_box_candidates = set()
        private_args = self.response["gamedatas"]["gamestate"]["args"].get(
            "_private", {}
        )
        if family["kind"] == "construct_building_from_box":
            grouped = private_args.get("buildingsFromBox", [])
            groups = grouped.values() if isinstance(grouped, dict) else (grouped,)
            for candidates in groups:
                if isinstance(candidates, (list, tuple)):
                    treason_candidates.update(
                        candidate for candidate in candidates if isinstance(candidate, int)
                    )
        if family["kind"] in ("choose_progress_token_from_box", "lock_progress_token"):
            rows = private_args.get("progressTokensFromBox", [])
            candidates = rows.values() if isinstance(rows, dict) else rows
            if not isinstance(candidates, (list, tuple)) and not isinstance(rows, dict):
                candidates = ()
            for row in candidates:
                if isinstance(row, int):
                    progress_box_candidates.add(row)
                elif isinstance(row, dict) and isinstance(row.get("id"), int):
                    progress_box_candidates.add(row["id"])
        if family["kind"] in ("construct_building", "construct_wonder"):
            options = self._request(
                {
                    "type": "payment_options",
                    "snapshot": snapshot,
                    "viewerId": snapshot["activePlayerId"],
                    "action": family["controller"],
                    "data": data,
                }
            )["options"]
            if options:
                self._pending_payment = {
                    "family": family,
                    "data": data,
                    "options": frozenset(
                        f"choose_payment_symbol({option['symbol']})"
                        for option in options
                    ),
                }
                self._legal_cache = None
                return []
        if family["kind"] == "choose_and_place_divinity":
            for card in snapshot["decks"]["divinity"]:
                if card["location"] == "selection":
                    identity = ("divinity", card["id"])
                    self.knowledge[identity] = self.knowledge.get(identity, 0) | 1 << actor
        if family["kind"] == "lock_progress_token":
            card = next(
                card for card in snapshot["decks"]["progress_token"]
                if card["id"] == data["progressTokenId"]
            )
            identity = ("progress_token", card["id"])
            known_to = 3 if card["location"] == "board" else 1 << actor
            self.knowledge[identity] = self.knowledge.get(identity, 0) | known_to
        if family["kind"] in ("choose_divinity_from_deck", "choose_divinity_from_top_cards"):
            for card in snapshot["decks"]["divinity"]:
                if card["location"] == "selection":
                    identity = ("divinity", card["id"])
                    self.knowledge[identity] = self.knowledge.get(identity, 0) | 3
            for card in snapshot["decks"]["progress_token"]:
                if card["location"] == "enki":
                    identity = ("progress_token", card["id"])
                    self.knowledge[identity] = self.knowledge.get(identity, 0) | 3
        if family["kind"] in ("construct_wonder", "prepare_conspiracy"):
            identity = ("building", data["buildingId"])
            self.knowledge[identity] = self.knowledge.get(identity, 0) | 3
        if family["kind"] == "activate_divinity":
            for offering_id in str(data.get("offeringTokenIds", "")).split(","):
                if offering_id:
                    identity = ("offering_token", int(offering_id))
                    self.knowledge[identity] = self.knowledge.get(identity, 0) | 3
        self.response = self._request(
            {
                "type": "action",
                "snapshot": snapshot,
                "viewerId": snapshot["activePlayerId"],
                "action": family["controller"],
                "data": data,
                "rulesOnly": True,
            }
        )
        if family["kind"] == "choose_conspiracy":
            # PHP exposes the choice only to its owner. An earlier private look
            # no longer identifies either location after a two-card choice.
            drawn = [("conspiracy", c["id"]) for c in snapshot["decks"]["conspiracy"]
                     if c["location"] == "conspire"]
            for identity in drawn:
                previous = self.knowledge.get(identity, 0) if len(drawn) == 1 else 0
                self.knowledge[identity] = previous | (1 << actor)
        for building_id in treason_candidates:
            self.knowledge.pop(("building", building_id), None)
        if progress_box_candidates:
            for progress_token_id in progress_box_candidates - {data["progressTokenId"]}:
                self.knowledge.pop(("progress_token", progress_token_id), None)
        self._forget_hidden_progress_locations()
        self._remember_public_materials()
        self._remember_active_materials()
        if family["kind"] == "conspire":
            for card in self.response["snapshot"]["decks"]["conspiracy"]:
                if card["location"] == "conspire":
                    identity = ("conspiracy", card["id"])
                    self.knowledge[identity] = self.knowledge.get(identity, 0) | 1 << actor
        self._legal_cache = None
        return self.response["consumedChanceEvents"]

    def _forget_hidden_progress_locations(self):
        hidden_reasons = {"great_library", "obscurantism", "espionage"}
        for event in self.response["consumedChanceEvents"]:
            scope = event["scope"]
            if scope["deck"] == "progress_token" and scope["reason"] in hidden_reasons:
                for material_id in event["candidates"]:
                    self.knowledge.pop(("progress_token", material_id), None)

    def _remember_public_materials(self):
        for card in self.response["snapshot"]["decks"]["wonder"]:
            if seat(card["location"]) is not None:
                identity = ("wonder", card["id"])
                self.knowledge[identity] = self.knowledge.get(identity, 0) | 3
        for card in self.response["snapshot"]["decks"]["progress_token"]:
            if card["location"] == "enki":
                identity = ("progress_token", card["id"])
                self.knowledge[identity] = self.knowledge.get(identity, 0) | 3

    def _remember_active_materials(self):
        self._ensure_active_view()
        player = seat(self.response["gamedatas"]["me_id"])
        if player is None:
            return
        for identity in self._visible_materials(self.response["gamedatas"]):
            self.knowledge[identity] = self.knowledge.get(identity, 0) | 1 << player

    def reject_action(self, canonical):
        if canonical in self.legal_actions():
            raise ValueError(f"PHP action is legal: {canonical}")
        if canonical in self.synthetic_payment_actions:
            return "illegal_action"
        if canonical not in {entry.text for entry in self._action_entries()}:
            return "invalid_action"
        family, data = self._decode_action(canonical)
        snapshot = self.response["snapshot"]
        response = self._request_raw(
            {
                "type": "action",
                "snapshot": snapshot,
                "viewerId": snapshot["activePlayerId"],
                "action": family["controller"],
                "data": data,
            }
        )
        if response.get("ok"):
            raise AssertionError(f"PHP accepted illegal action: {canonical}")
        if response.get("snapshot") != snapshot:
            raise AssertionError(f"PHP rejection mutated state: {canonical}")
        if response.get("chanceCursor") != snapshot["chance"]["cursor"]:
            raise AssertionError(f"PHP rejection consumed chance: {canonical}")
        if response.get("consumedChanceEvents"):
            raise AssertionError(f"PHP rejection emitted chance events: {canonical}")
        return response.get("errorCategory", "runtime_error")

    def observe(self, player):
        if player not in (0, 1):
            raise ValueError(f"Unknown player: {player}")
        snapshot = self.response["snapshot"]
        response = self._request(
            {
                "type": "view",
                "snapshot": snapshot,
                "viewerId": player + 1,
                "rulesOnly": True,
            }
        )
        if response["snapshot"] != snapshot or response["chanceCursor"] != self.chance_cursor:
            raise AssertionError("PHP observation mutated the oracle snapshot")
        if seat(response["gamedatas"]["me_id"]) != player:
            raise AssertionError("PHP observation used the wrong viewer")
        state = self.canonical_state()
        expected = {
            (material["kind"], material["id"])
            for material in state["materials"]
            if material["known_to"] & (1 << player)
        }
        visible = self._visible_materials(response["gamedatas"])
        visible.update(
            identity
            for identity, known_to in self.knowledge.items()
            if known_to & (1 << player)
        )
        if visible != expected:
            raise AssertionError(
                f"PHP observation identities differ for player {player}: "
                f"missing={sorted(expected - visible)}, leaked={sorted(visible - expected)}"
            )
        return canonical_observation(state, player, self.legal_actions())

    def _visible_materials(self, gamedatas):
        visible = set()

        def add(kind, value):
            if isinstance(value, bool) or not isinstance(value, int):
                return
            count = MATERIAL_COUNTS[MATERIAL_KINDS.index(kind)]
            if 1 <= value <= count:
                visible.add((kind, value))

        def add_rows(kind, rows, keys=("id",)):
            if isinstance(rows, dict):
                rows = list(rows.values())
            if not isinstance(rows, (list, tuple)):
                return
            for row in rows:
                if isinstance(row, int):
                    add(kind, row)
                elif isinstance(row, dict):
                    for key in keys:
                        if key in row:
                            add(kind, row[key])
                            break

        wonders = gamedatas.get("wondersSituation", {})
        add_rows("wonder", wonders.get("selection", []))
        for player_id in ("1", "2", 1, 2):
            add_rows("wonder", wonders.get(player_id, []), ("wonder", "id"))

        args = gamedatas.get("gamestate", {}).get("args", {})
        if not isinstance(args, dict):
            args = {}
        draftpool = args.get("draftpool", gamedatas.get("draftpool", {}))
        if not isinstance(draftpool, dict):
            draftpool = {}
        add_rows("building", draftpool.get("cards", []), ("building",))
        add_rows("building", gamedatas.get("discardedBuildings", []))
        for rows in gamedatas.get("playerBuildings", {}).values():
            add_rows("building", rows)

        situations = (
            ("progress_token", "progressTokensSituation"),
            ("mythology_token", "mythologyTokensSituation"),
            ("offering_token", "offeringTokensSituation"),
        )
        for kind, key in situations:
            situation = gamedatas.get(key, {})
            add_rows(kind, situation.get("board", []))
            for player_id in ("1", "2", 1, 2):
                add_rows(kind, situation.get(player_id, []))

        divinities = gamedatas.get("divinitiesSituation", {})
        spaces = divinities.get("spaces", {})
        add_rows("divinity", spaces)
        for player_id in ("1", "2", 1, 2):
            add_rows("divinity", divinities.get(player_id, []))
        for space in spaces.values() if isinstance(spaces, dict) else spaces:
            add_rows("progress_token", space.get("enkiProgressTokenIds", []))
        add_rows("divinity", args.get("divinities", []))
        add_rows("divinity", args.get("divinityIds", []))
        add_rows("progress_token", args.get("enkiProgressTokenIds", []))

        conspiracies = gamedatas.get("conspiraciesSituation", {})
        for player_id in ("1", "2", 1, 2):
            add_rows("conspiracy", conspiracies.get(player_id, []), ("conspiracy",))
        add_rows("conspiracy", gamedatas.get("myConspiracies", []))
        add_rows("decree", gamedatas.get("decreesSituation", []))

        private = args.get("_private", {})
        add_rows("divinity", private.get("divinities", []))
        add_rows("divinity", private.get("divinityIds", []))
        add_rows("progress_token", private.get("enkiProgressTokenIds", []))
        add_rows("progress_token", private.get("progressTokensFromBox", []))
        add_rows("conspiracy", private.get("conspiracies", []))
        add("conspiracy", private.get("conspiracyId"))
        add_rows("conspiracy", private.get("myConspiracies", []))
        buildings_from_box = private.get("buildingsFromBox", [])
        if isinstance(buildings_from_box, dict):
            for buildings in buildings_from_box.values():
                add_rows("building", buildings)
        else:
            add_rows("building", buildings_from_box)
        return visible

    def _action_schema(self):
        if not hasattr(self, "action_schema"):
            self.action_schema = json.loads((self.root / "tools/ai/action_schema.json").read_text())
        return self.action_schema

    def _action_entries(self):
        if not hasattr(self, "action_entries"):
            from tools.ai import generate

            schema = self._action_schema()
            material = generate.load_material()
            lookup = generate.material_lookup(material)
            self.action_entries = [
                entry
                for kind_index, family in enumerate(schema["families"])
                for entry in generate.expand_family(family, kind_index, schema, material, lookup)
            ]
        return self.action_entries

    def _family_candidates(self, family):
        for entry in self._action_entries():
            if entry.kind == family["kind"]:
                _, data = self._decode_action(entry.text)
                yield entry.text, data

    def _decode_action(self, canonical):
        name, _, encoded = canonical.partition("(")
        data = {}
        if encoded != ")":
            fields = []
            start = 0
            depth = 0
            body = encoded[:-1]
            for index, character in enumerate(body):
                depth += character == "["
                depth -= character == "]"
                if character == "," and depth == 0:
                    fields.append(body[start:index])
                    start = index + 1
            fields.append(body[start:])
            for field in fields:
                key, value = field.split("=", 1)
                if value == "_":
                    continue
                if value.startswith("["):
                    data[key] = tuple(int(item) for item in value[1:-1].split(",") if item)
                else:
                    data[key] = int(value)
        for family in self._action_schema()["families"]:
            if family["kind"] == name:
                return family, self._php_data(family, data)
        raise ValueError(f"Unknown canonical action: {canonical}")

    def _php_data(self, family, data):
        data = dict(data)
        if family["kind"] == "select_start_player":
            data["playerId"] += 1
        if "offeringTokenIds" in data:
            data["offeringTokenIds"] = ",".join(map(str, data["offeringTokenIds"]))
        return data

    def canonical_state(self):
        snapshot = self.response["snapshot"]
        globals_ = snapshot["globals"]
        players = snapshot["players"]
        age = globals_["current_age"]
        astarte_owner = self._material_owner("divinity", 4)
        game_start_player = seat(self.response["gamedatas"]["startPlayerId"])
        age_start_player = seat(globals_["age_start_player"])
        terminal = self._terminal(players, globals_["end_game_condition"])
        phase = PHP_PHASES[snapshot["stateId"]]
        if snapshot["stateId"] == 42:
            phase = "discard_available_card_required" \
                if globals_["discard_available_card_round"] == 1 \
                else "discard_available_card_optional"
        if snapshot["stateId"] == 35 and not globals_["optional_place_influence"]:
            phase = "place_influence_forced"
        if snapshot["stateId"] == 34:
            phase = {
                1: "senate_actions_left",
                2: "senate_actions_center",
                3: "senate_actions_right",
            }[globals_["senate_actions_section"]]
        state = {
            "phase": phase,
            "actor": None if snapshot["stateId"] == 99 else seat(snapshot["activePlayerId"]),
            "pending": self._pending(),
            "players": [
                {
                    "coins": players[str(player_id)]["player_coins"],
                    "astarte_coins": globals_["astarte_coins"] if astarte_owner == index else 0,
                    **self.response["refereeState"][index],
                }
                for index, player_id in enumerate((1, 2))
            ],
            "tracks": {
                "age": age,
                "game_start_player": game_start_player,
                "age_start_player": None if age == 0 else age_start_player if age_start_player is not None else game_start_player,
                "conflict_position": globals_["conflict_pawn_position"],
                "minerva_position": None if globals_["minerva_pawn_position"] == -999 else globals_["minerva_pawn_position"],
                "military_tokens": ["available" if globals_[f"military_token{index}"] else "taken" for index in range(1, 5)],
            },
            "senate_influence": self._senate_influence(),
            "senate_reserve": self._senate_reserve(),
            "materials": self._materials(),
            "terminal": terminal,
        }
        if self._pending_payment is not None:
            state["phase"] = "choose_payment_plan"
        return state

    def _terminal(self, players, condition):
        if condition == 0:
            return {"reason": "ongoing", "winner": None, "returns": [0, 0]}
        reason = {1: "scientific", 2: "military", 3: "civilian", 4: "civilian", 5: "draw", 6: "political"}[condition]
        winner = None
        if reason != "draw":
            winner = next(index for index, player_id in enumerate((1, 2)) if players[str(player_id)]["player_score"] == 1)
        returns = [0, 0] if winner is None else [1, -1] if winner == 0 else [-1, 1]
        return {"reason": reason, "winner": winner, "returns": returns}

    def _pending(self):
        snapshot = self.response["snapshot"]
        if snapshot["stateId"] == 99:
            return []
        stack = json.loads(snapshot["globalVarchars"].get("36", "[]"))
        globals_ = snapshot["globals"]
        senate_phase = {
            1: "senate_actions_left",
            2: "senate_actions_center",
            3: "senate_actions_right",
        }.get(globals_["senate_actions_section"])
        mapping = {
            "wonderSelected": "wonder_selection",
            "selectWonder": "wonder_selection",
            "moveInfluence": "move_influence",
            "removeInfluence": "remove_influence",
            "applyMilitaryToken": "apply_military_token",
            "discardAvailableCard": "discard_available_card_optional",
            "placeInfluenceForced": "place_influence_forced",
            "nextPlayerTurn": "turn_end",
            "playerTurn": "player_turn",
        }
        actor = seat(snapshot["activePlayerId"])
        opponent_has_influence = actor is not None and any(
            self._senate_influence()[1 - actor]
        )
        available_military_tokens = sum(
            bool(globals_[f"military_token{index}"])
            for index in range(1, 5)
        )
        pending = []
        for name in stack:
            if name == "playerSwitch" or name.startswith("resumeMilitaryMovement:"):
                continue
            if name == "removeInfluence" and not opponent_has_influence:
                continue
            if name == "applyMilitaryToken" and available_military_tokens <= 1:
                continue
            if name == "senateActions":
                # PHP suspends the whole Politician sequence under one stack
                # entry. C++ queues one frame per action still available.
                pending.extend([senate_phase] * globals_["senate_actions_left"])
                continue
            pending.append(mapping.get(name, name))
        if snapshot["stateId"] == 34:
            pending = [senate_phase] * (globals_["senate_actions_left"] - 1) + pending
        if snapshot["stateId"] in (32, 33):
            return_state = globals_["conspire_return_state"]
            continuation = {10: "wonder_selection", 95: "turn_end"}.get(return_state)
            if continuation is not None:
                pending.append(continuation)
        turn_effect_state = snapshot["stateId"] in range(31, 60) \
            or snapshot["stateId"] in (61, 62, 65, 75, 85)
        if turn_effect_state \
                and globals_["current_age"] > 0 \
                and "player_turn" not in pending \
                and "turn_end" not in pending:
            pending.append("turn_end")
        return pending

    def _material_owner(self, kind, material_id):
        for card in self.response["snapshot"]["decks"][kind]:
            if card["id"] == material_id:
                return seat(card["location"])
        return None

    def _senate_influence(self):
        result = [[0] * 6 for _ in range(2)]
        for cube in self.response["snapshot"]["decks"]["influence_cube"]:
            location = str(cube["location"])
            if location.startswith("chamber"):
                result[seat(cube["type"])][int(location[7:]) - 1] += 1
        return result

    def _senate_reserve(self):
        result = [0, 0]
        for cube in self.response["snapshot"]["decks"]["influence_cube"]:
            owner = seat(cube["type"])
            if seat(cube["location"]) == owner:
                result[owner] += 1
        return result

    def _materials(self):
        decks = self.response["snapshot"]["decks"]
        result = []
        for kind, count in zip(MATERIAL_KINDS, MATERIAL_COUNTS):
            cards = {card["id"]: card for card in decks[kind]}
            for material_id in range(1, count + 1):
                card = cards.get(material_id, {"location": "box", "location_arg": 0, "type_arg": 0})
                result.append(self._placement(kind, material_id, card))
        return result

    def _placement(self, kind, material_id, card):
        location = card["location"]
        position = card["location_arg"]
        owner = seat(location)
        known_to = 0
        mask = 0
        if kind == "offering_token" and location == "box":
            zone = "discard"
            position = 0
            known_to = 3
            mask = 1
        elif location == "box":
            zone = "box"
            position = 0
            if kind == "wonder" and self.knowledge.get((kind, material_id), 0) == 3:
                known_to = 3
                mask = 1
        elif kind == "wonder" and location in ("selection1", "selection2"):
            zone = "selection"
            position += 1 if location == "selection1" else 5
            round_ = self.response["snapshot"]["globals"]["current_wonder_selection_round"]
            if location == f"selection{round_}":
                known_to = 3
                mask = 1
        elif kind == "building" and isinstance(location, str) and location.startswith("age"):
            zone = "draft_pool"
            age = int(location[3:])
            position = draft_position(age, position)
            row = position // 100 % 10
            revealed = json.loads(self.response["snapshot"]["globalVarchars"].get("23", "[]"))
            current_age = self.response["snapshot"]["globals"]["current_age"] or 1
            if age == current_age and (row % 2 == 1 or material_id in revealed):
                known_to = 3
                mask = 1
        elif kind == "divinity" and isinstance(location, str) and location.startswith("mythology"):
            zone = "deck"
            ordered = sorted(
                (item for item in self.response["snapshot"]["decks"][kind] if item["location"] == location),
                key=lambda item: (item["location_arg"], item["id"]),
            )
            position = int(location[9:]) * 10 + next(index for index, item in enumerate(ordered, 1) if item["id"] == material_id)
            known_to = self.knowledge.get((kind, material_id), 0)
        elif kind == "divinity" and location == "deck":
            zone = "deck"
            ordered = sorted(
                (item for item in self.response["snapshot"]["decks"][kind] if item["location"] == location),
                key=lambda item: (item["location_arg"], item["id"]),
            )
            position = 60 + next(index for index, item in enumerate(ordered, 1) if item["id"] == material_id)
        elif kind == "divinity" and isinstance(location, str) and location.startswith("space"):
            zone = "pantheon"
            position = int(location[5:])
            if self.response["snapshot"]["globals"]["current_age"] >= 2:
                known_to = 3
                mask = 1
            else:
                known_to = self.knowledge.get((kind, material_id), 0)
        elif kind == "progress_token" and location == "enki":
            zone = "selection"
            position = 0
            known_to = 3
            mask = 1
        elif kind == "conspiracy" and location == "conspire":
            zone = "selection"
            selection_count = sum(
                item["location"] == "conspire"
                for item in self.response["snapshot"]["decks"][kind]
            )
            position = 1 if selection_count == 1 else selection_count - position
            active = seat(self.response["snapshot"]["activePlayerId"])
            known_to = 1 << active
        elif kind == "divinity" and location == "selection" \
                and self.response["snapshot"]["stateId"] == 59:
            zone = "selection"
            position = int(card["type"])
            known_to = 3
            mask = 1
        elif kind == "divinity" and location == "selection" \
                and self.response["snapshot"]["stateId"] == 62:
            zone = "selection"
            selected = [
                item for item in self.response["snapshot"]["decks"][kind]
                if item["location"] == "selection"
            ]
            position = len(selected) - position
            known_to = 3
            mask = 1
        elif location == "selection":
            zone = "selection"
            selected = [
                item for item in self.response["snapshot"]["decks"][kind]
                if item["location"] == "selection"
            ]
            position = len(selected) - position if kind == "divinity" else position + 1
            active = seat(self.response["snapshot"]["activePlayerId"])
            known_to = 1 << active
        elif kind == "building" and isinstance(location, str) and location.startswith("wonder"):
            wonder_id = int(location[6:])
            zone = "wonder_foundation"
            position = wonder_id
            owner = self._material_owner("wonder", wonder_id)
            known_to = 3
            mask = 1
        elif kind in ("building", "progress_token") and isinstance(location, str) and location.startswith("conspiracy"):
            conspiracy_id = int(location[10:])
            conspiracy = next(
                item for item in self.response["snapshot"]["decks"]["conspiracy"]
                if item["id"] == conspiracy_id
            )
            zone = "conspiracy_foundation"
            position = conspiracy["location_arg"]
            owner = seat(conspiracy["location"])
            known_to = 3 if kind == "building" else self.knowledge.get((kind, material_id), 1 << owner)
            mask = 1 if kind == "building" else 1 << 4
        elif kind == "conspiracy" and location == "deck":
            zone = "deck"
            ordered = sorted(
                (
                    item for item in self.response["snapshot"]["decks"][kind]
                    if item["location"] == "deck"
                ),
                key=lambda item: (item["location_arg"], item["id"]),
            )
            position = next(index for index, item in enumerate(ordered, 1) if item["id"] == material_id)
            known_to = self.knowledge.get((kind, material_id), 0)
        elif location == "discard":
            zone = "discard"
            position = 0
            known_to = 3
            mask = 1
        elif kind == "conspiracy" and owner is not None:
            zone = "player_area"
            position = 0
            prepared = any(
                item["location"] == f"conspiracy{material_id}"
                for item in self.response["snapshot"]["decks"]["building"]
            )
            triggered = bool(card["type_arg"])
            known_to = 3 if triggered else 1 << owner
            mask = (1 << 2 if prepared else 0) | ((1 << 0) | (1 << 3) if triggered else 0)
        elif owner is not None:
            zone = "player_area"
            position = 0
            known_to = 3
            mask = 3 if kind == "building" else 1
            if kind == "building" and material_id == self.response["snapshot"]["globals"]["snake_token_building_id"]:
                mask |= 1 << 5
            if kind == "wonder" and any(
                item["location"] == f"wonder{material_id}"
                for item in self.response["snapshot"]["decks"]["building"]
            ):
                mask |= 1 << 1
        elif location == "deck":
            zone = "deck"
        elif location == "board":
            zone = "board"
            if kind in TOKEN_POSITIONS:
                position = TOKEN_POSITIONS[kind][position]
            age = self.response["snapshot"]["globals"]["current_age"]
            if kind in ("progress_token", "mythology_token") or kind == "offering_token" and age >= 2 or kind == "decree" and card["type_arg"]:
                known_to = 3
                mask = 1
        else:
            raise ValueError(f"Unsupported PHP placement: {kind}:{material_id}:{location}")
        known_to |= self.knowledge.get((kind, material_id), 0)
        return {
            "kind": kind,
            "id": material_id,
            "zone": zone,
            "position": position,
            "owner": owner,
            "known_to": known_to,
            "flags": flags(mask),
        }


class CppAdapter:
    def __init__(self):
        self.game = None
        self.state = None
        self.chance_cursor = 0

    def start(self, chance_tape):
        import pyspiel

        self.game = pyspiel.load_game("seven_wonders_duel")
        self.state = self.game.new_initial_state()
        for event in chance_tape:
            if self.state.current_player() != pyspiel.PlayerId.CHANCE:
                break
            self._consume_chance_event(event)
        if self.state.current_player() == pyspiel.PlayerId.CHANCE:
            raise RuntimeError("Chance tape ended before synchronized state")
        return self

    @property
    def chance_scope_registry_hash(self):
        return json.loads(self.state.serialize())["chance_scope_registry_hash"]

    @property
    def chance_invocation_counts(self):
        return json.loads(self.state.serialize())["data"]["chance_invocation_counters"]

    @property
    def action_registry_size(self):
        return self.game.num_distinct_actions()

    @property
    def synthetic_payment_action_count(self):
        return self.game.num_distinct_actions() - 4506

    @property
    def synthetic_payment_actions(self):
        return {
            self.state.action_to_string(0, action)
            for action in range(4506, 4512)
        }

    def _consume_chance_event(self, event):
        raw = json.loads(self.state.serialize())
        pending = raw["data"]["pending_shuffle"]
        if pending is None:
            raise RuntimeError("C++ did not request the next chance event")
        if event["operation"] != "shuffle" or pending["scope"] != event["semantic_scope_id"]:
            raise RuntimeError("Chance scope does not match")
        if pending["invocation_index"] != event["invocation_index"]:
            raise RuntimeError("Chance invocation does not match")
        kind = event["scope"]["deck"]
        candidates = [material_index(kind, value) for value in event["candidates"]]
        outcome = [material_index(kind, value) for value in event["outcome"]]
        if pending["initial_candidates"] != candidates or sorted(outcome) != candidates:
            raise RuntimeError("Chance candidates do not match")
        for target in outcome[:-1]:
            remaining = json.loads(self.state.serialize())["data"]["pending_shuffle"]["remaining"]
            if target not in remaining:
                raise RuntimeError("Chance outcome is not available")
            self.state.apply_action(remaining.index(target))
        self.chance_cursor += 1

    def legal_actions(self):
        actor = self.state.current_player()
        return {self.state.action_to_string(actor, action) for action in self.state.legal_actions()}

    def apply_action(self, canonical, chance_events=()):
        actor = self.state.current_player()
        for action in self.state.legal_actions():
            if self.state.action_to_string(actor, action) == canonical:
                self.state.apply_action(action)
                for event in chance_events:
                    self._consume_chance_event(event)
                return
        raise ValueError(f"Illegal C++ action: {canonical}")

    def reject_action(self, canonical):
        if canonical in self.legal_actions():
            raise ValueError(f"C++ action is legal: {canonical}")
        if not hasattr(self, "_all_actions"):
            self._all_actions = {
                self.state.action_to_string(0, action)
                for action in range(self.game.num_distinct_actions())
            }
        return "illegal_action" if canonical in self._all_actions else "invalid_action"

    def observe(self, player):
        if player not in (0, 1):
            raise ValueError(f"Unknown player: {player}")
        serialized = json.loads(self.state.serialize())["data"]
        raw = json.loads(self.state.observation_string(player))
        expected_materials = []
        for index, placement in enumerate(serialized["materials"]):
            known = placement[3] & (1 << player)
            visible_flags = placement[4] if known else placement[4] & ~(1 << 4)
            expected_materials.append(
                [index + 1 if known else 0, placement[0], placement[1], placement[2], visible_flags]
            )
        expected_materials.sort(key=lambda placement: (placement[1], placement[3], placement[2], placement[4], placement[0]))
        if raw["player"] != player or raw["materials"] != expected_materials:
            raise AssertionError(f"C++ observation projection differs for player {player}")
        direct_fields = {
            "current": serialized["current"],
            "may_trigger_prepared_conspiracy": serialized["may_trigger_prepared_conspiracy"],
            "players": serialized["players"],
            "referee_players": serialized["referee_players"],
            "senate": serialized["senate_influence"],
            "senate_reserve": serialized["senate_reserve"],
            "pending": serialized["pending"],
            "pending_turn": serialized["pending_turn"],
            "terminal": serialized["terminal"],
            "tracks": serialized["tracks"],
        }
        for key, value in direct_fields.items():
            if raw[key] != value:
                raise AssertionError(f"C++ observation field differs: {key}")
        state = self.canonical_state()
        return canonical_observation(state, player, self.legal_actions())

    def canonical_state(self):
        raw = json.loads(self.state.serialize())["data"]
        self._raw_materials = raw["materials"]
        age, game_start, age_start, conflict, minerva, military = raw["tracks"]
        pending = [
            self._pending_phase(node[0])
            for node in reversed(raw["pending"])
            if CPP_PHASES[node[0]] not in (
                "resolve_military_step",
                "end_military_batch",
                "check_immediate_terminal",
                "reveal_draft_after_conspiracy_discard",
            )
        ]
        if raw["pending_turn"] is not None:
            pending.append("turn_end")
        if CPP_PHASES[raw["current"][0]] == "discard_military_token" \
                and sum(value == 0 for value in raw["tracks"][5]) > 1:
            pending.insert(0, "apply_military_token")
        reason = ("ongoing", "military", "scientific", "political", "civilian", "draw")[raw["terminal"][0]]
        winner = None if raw["terminal"][1] < 0 else raw["terminal"][1]
        return {
            "phase": CPP_PHASES[raw["current"][0]],
            "actor": None if raw["current"][0] == 3 else raw["current"][1],
            "pending": pending,
            "players": [
                {
                    "coins": player[0],
                    "astarte_coins": player[1],
                    **raw["referee_players"][index],
                }
                for index, player in enumerate(raw["players"])
            ],
            "tracks": {
                "age": age,
                "game_start_player": game_start,
                "age_start_player": None if age == 0 else age_start,
                "conflict_position": conflict,
                "minerva_position": minerva,
                "military_tokens": ["available" if value == 0 else "taken" for value in military],
            },
            "senate_influence": raw["senate_influence"],
            "senate_reserve": raw["senate_reserve"],
            "materials": [self._placement(index, placement) for index, placement in enumerate(raw["materials"])],
            "terminal": {"reason": reason, "winner": winner, "returns": [int(value) for value in self.state.returns()]},
        }

    def _pending_phase(self, node_kind):
        phase = CPP_PHASES[node_kind]
        return {"select_wonder": "wonder_selection", "next_player_turn": "turn_end"}.get(phase, phase)

    def _placement(self, index, placement):
        kind, material_id = material_ref(index)
        zone = ("box", "deck", "selection", "board", "draft_pool", "discard", "player_area", "wonder_foundation", "conspiracy_foundation", "pantheon", "senate")[placement[0]]
        position = placement[1]
        if zone == "selection" and kind != "wonder" and position >= 100:
            position = 0 if position // 100 == 28 else position % 100
        if zone == "deck":
            group = position // 10 if kind == "divinity" else 0
            offset = MATERIAL_OFFSETS[MATERIAL_KINDS.index(kind)]
            count = MATERIAL_COUNTS[MATERIAL_KINDS.index(kind)]
            ordered = sorted(
                (
                    candidate
                    for candidate in range(offset, offset + count)
                    if self._raw_materials[candidate][0] == 1
                    and (self._raw_materials[candidate][1] // 10 if kind == "divinity" else 0) == group
                ),
                key=lambda candidate: (self._raw_materials[candidate][1], candidate),
            )
            position = (group * 10 if kind == "divinity" else 0) + ordered.index(index) + 1
        if zone in ("discard", "player_area"):
            position = 0
        return {
            "kind": kind,
            "id": material_id,
            "zone": zone,
            "position": position,
            "owner": None if placement[2] == -1 else placement[2],
            "known_to": placement[3],
            "flags": flags(placement[4]),
        }
