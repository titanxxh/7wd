import hashlib
import hmac
import json
import sys
from collections import Counter
from pathlib import Path

import tools.ai.bga_canonical as bc

root = Path(__file__).resolve().parents[3]
salt = (root / "training-games/bga/.corpus-hmac-salt").read_bytes()
CONTRACT = "bga-demonstration-source-v1"


def digest(table):
    return hmac.new(
        salt, f"{CONTRACT}:game:{int(table)}".encode(), hashlib.sha256
    ).hexdigest()


tables = [
    line.strip()
    for line in (root / "training-games/bga/corpus-source-v1.txt").read_text().splitlines()
    if line.strip()
]
by_digest = {digest(t): t for t in tables}
manifest = json.load(open(root / "artifacts/bga-canonical/corpus/manifest.json"))
targets = []
for entry in manifest["source_audit"]["quarantine"]:
    if entry["stage"] != "canonical":
        continue
    table = by_digest.get(entry["game_id"])
    if table:
        targets.append(table)

HEADER, PLACE_W, MAT = 138, 6, 183
OBS = HEADER + MAT * PLACE_W
real = bc._training_trajectory_hash


def classify(table):
    capture = json.load(open(root / f"training-games/bga/{table}.json"))
    bc._training_trajectory_hash = lambda s: "bypass"
    try:
        worlds = bc.replay_worlds(capture)
    except bc.Quarantine as error:
        return str(error).split("_at_decision_")[0], ""
    finally:
        bc._training_trajectory_hash = real
    groups = {}
    for w in worlds:
        groups.setdefault(real(w["samples"]), []).append(w)
    if len(groups) == 1:
        return "admitted", ""
    items = list(groups.items())
    A, B = items[0][1][0]["samples"], items[1][1][0]["samples"]
    for i, (x, y) in enumerate(zip(A, B)):
        if x["information_state"] != y["information_state"]:
            ta, tb = x["information_state"], y["information_state"]
            diffs = [d for d in range(len(ta)) if ta[d] != tb[d]]
            kinds = set()
            for d in diffs:
                if d < HEADER:
                    kinds.add("header")
                elif d < OBS:
                    slot = (d - HEADER) // PLACE_W
                    field = (d - HEADER) % PLACE_W
                    value = max(ta[d], tb[d])
                    if field == 1 and 123 <= value <= 138:
                        kinds.add("divinity_order")
                    else:
                        kinds.add(f"placement_f{field}")
                else:
                    fi = (d - OBS) % 14
                    ev = (d - OBS) // 14
                    kind_field = ta[OBS + ev * 14 + 3]
                    if fi in (5, 6, 7, 8) and kind_field == 21:
                        kinds.add("choose_from_deck_args")
                    else:
                        kinds.add(f"event_f{fi}_kind{kind_field}")
            return "ambiguous", "+".join(sorted(kinds))
    return "ambiguous", "no_state_diff(action/legal?)"


counts = Counter()
for index, table in enumerate(targets, 1):
    outcome, detail = classify(table)
    counts[(outcome, detail)] += 1
    print(f"[{index}/{len(targets)}] {table} {outcome} {detail}", flush=True)

print("=== classification ===", flush=True)
for (outcome, detail), n in counts.most_common():
    print(f"  {n:3d}  {outcome}  {detail}", flush=True)
