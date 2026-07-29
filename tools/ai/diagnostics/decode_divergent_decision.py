import json
import sys
from pathlib import Path

import tools.ai.bga_canonical as bc

root = Path(__file__).resolve().parents[3]
table = sys.argv[1] if len(sys.argv) > 1 else "881439281"
index = int(sys.argv[2]) if len(sys.argv) > 2 else 127
capture = json.load(open(root / f"training-games/bga/{table}.json"))

real = bc._training_trajectory_hash
bc._training_trajectory_hash = lambda s: "bypass"
try:
    worlds = bc.replay_worlds(capture)
finally:
    bc._training_trajectory_hash = real

groups = {}
for w in worlds:
    groups.setdefault(real(w["samples"]), []).append(w)

for label, (_, group) in zip("AB", groups.items()):
    world = group[0]
    state = world["cpp"].state
    sample = world["samples"][index]
    print(f"group {label}: expert={sample['expert_action_id']}", flush=True)

decisions = bc.decision_stream(capture)
last = decisions[index]
controller, candidates = bc.action_candidates(last, capture)
print(f"BGA controller={controller}", flush=True)
for cand in candidates:
    print(f"  candidate id={cand['action_id']} {cand['canonical_action']}",
          flush=True)

args = last["views"][last["active_seat"]]["args"]
private = args.get("_private", {})
print(f"decision move_id={last['move_id']} seat={last['active_seat']}",
      flush=True)
print(f"_private keys={list(private.keys())}", flush=True)
if "divinities" in private:
    divs = private["divinities"]
    cards = divs.values() if isinstance(divs, dict) else divs
    print(f"shown={[(c['id'], c.get('location_arg')) for c in cards]}",
          flush=True)
print(f"decisions_total={len(decisions)}", flush=True)
