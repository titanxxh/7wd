import json
import sys
from pathlib import Path

import tools.ai.bga_canonical as bc

root = Path(__file__).resolve().parents[3]
table = sys.argv[1] if len(sys.argv) > 1 else "881439281"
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
print(f"worlds={len(worlds)} trajectory_groups={len(groups)}", flush=True)

items = list(groups.items())
A = items[0][1][0]["samples"]
B = items[1][1][0]["samples"]
print(f"len A={len(A)} B={len(B)}", flush=True)

for i in range(max(len(A), len(B))):
    if i >= len(A) or i >= len(B):
        side = "A" if i < len(A) else "B"
        extra = (A if i < len(A) else B)[i]
        print(f"EXTRA in {side} at sample {i}:", flush=True)
        print(f"  source_decision={extra['source_decision_index']} "
              f"subdecision={extra['subdecision']} actor={extra['actor']} "
              f"expert={extra['expert_action_id']} "
              f"legal={extra['legal_action_ids']}", flush=True)
        continue
    x, y = A[i], B[i]
    for key in ("source_decision_index", "subdecision", "actor",
                "legal_action_ids", "expert_action_id"):
        if x[key] != y[key]:
            print(f"DIFF at sample {i} key={key}:", flush=True)
            print(f"  A: src={x['source_decision_index']} sub={x['subdecision']} "
                  f"actor={x['actor']} expert={x['expert_action_id']} "
                  f"legal={x['legal_action_ids']}", flush=True)
            print(f"  B: src={y['source_decision_index']} sub={y['subdecision']} "
                  f"actor={y['actor']} expert={y['expert_action_id']} "
                  f"legal={y['legal_action_ids']}", flush=True)
    if x["information_state"] != y["information_state"]:
        print(f"  (state also differs at sample {i})", flush=True)
