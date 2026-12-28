#!/usr/bin/env python3
"""Serve DinoBoard web_expert with a per-request simulation budget and world cap (CPU)."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

POLICY_ID = "2026122801"
POLICY_HASH = "fc3011e2283084993697c7f7bad60a644316fcc30a2380571b707fef3cf1327f"
EXPERT = dict(simulations=100, world_cap=32, temperature=0.0, c_puct=1.4,
              opponent_selection="prior", top_k=0, fpu_reduction=0.2, search={})


def load_session(directory):
    directory = Path(directory).resolve(strict=True)
    main = directory / "sevenwondersduel_2p.onnx"
    belief = directory / "sevenwondersduel_belief_2p.onnx"
    digest = hashlib.sha256()
    for path in (main, belief):
        digest.update(path.read_bytes())
    if digest.hexdigest() != POLICY_HASH:
        raise ValueError("DinoBoard network pair SHA-256 mismatch")
    sys.path.insert(0, str(directory))
    import dinoboard_engine

    # Search randomness is independent of the table's private shuffle seed.
    return dinoboard_engine.GameSession(
        "sevenwondersduel", seed=20261228, model_path=str(main),
        belief_model_path=str(belief), use_filter=False)


def error(request_id, code, message):
    return {"ok": False, "request_id": request_id, "error": {"code": code, "message": str(message)}}


def decide(session, request):
    if not isinstance(request, dict):
        return error(None, "invalid_request", "expected request object")
    rid = request.get("request_id")
    if (not isinstance(rid, str) or not rid or "snapshot" in request
            or any(type(request.get(k)) is not int for k in ("root_seed", "ai_seat", "decision_index"))
            or not 1 <= request["root_seed"] <= 2147483646 or request["ai_seat"] not in (0, 1)
            or request["decision_index"] < 0
            or any(type(request.get(k, False)) is not bool for k in ("validate_only", "include_legal_actions"))
            or not isinstance(request.get("history"), list) or not isinstance(request.get("chance_tape"), list)):
        return error(rid, "invalid_request", "invalid table request")
    simulations = request.get("simulations", EXPERT["simulations"])
    if type(simulations) is not int or not 1 <= simulations <= 1000:
        return error(rid, "invalid_request", "simulations must be an integer from 1 to 1000")
    world_cap = request.get("world_cap", EXPERT["world_cap"])
    if type(world_cap) is not int or not 0 <= world_cap <= 1000:
        return error(rid, "invalid_request", "world_cap must be an integer from 0 to 1000")
    budget = dict(simulations=simulations, world_cap=world_cap)
    choices = []
    try:
        result = session.local_replay(request, choices)
    except (KeyError, TypeError) as exc:
        return error(rid, "invalid_request", exc)
    except Exception as exc:
        return error(rid, "replay_mismatch", exc)
    if request.get("validate_only"):
        return {"ok": True, "request_id": rid, **budget, "validation": result}
    if result["actor"] != request["ai_seat"]:
        return error(rid, "not_ai_turn", "not the active seat")
    profile = dict(EXPERT, **budget)
    total_simulations = 0
    try:
        while "next_atoms" in result:
            search = session.get_ai_action(**profile)
            stats = search["stats"]
            if (sorted(stats["root_actions"]) != result["next_atoms"]
                    or stats["simulations"] != simulations
                    or search["action"] not in result["next_atoms"]):
                raise ValueError("unexpected DinoBoard search result")
            total_simulations += stats["simulations"]
            choices.append(search["action"])
            result = session.local_replay(request, choices)
    except Exception as exc:
        return error(rid, "policy_failed", exc)
    legal = result.pop("legal_actions")
    reply = {"ok": True, "request_id": rid, "legal_action_count": len(legal),
             **budget, "search_count": len(choices), "total_simulations": total_simulations,
             "action_id": result["action_ids"][0], "canonical_action": result["canonical_actions"][0]}
    for field in ("action_ids", "canonical_actions", "chance_cursor", "history_size"):
        reply[field] = result[field]
    if request.get("include_legal_actions"):
        reply["legal_actions"] = legal
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["serve"])
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--policy-hash", required=True)
    args = parser.parse_args()
    try:
        if (args.policy_id, args.policy_hash) != (POLICY_ID, POLICY_HASH):
            raise ValueError("unknown DinoBoard policy")
        session = load_session(args.policy)
    except Exception as exc:
        print(json.dumps(error(None, "policy_unavailable", exc)), flush=True)
        return 1
    identity = dict(policy_id=POLICY_ID, policy_hash=POLICY_HASH, policy_token=args.policy)
    print(json.dumps(dict(identity, ok=True, type="ready")), flush=True)
    for line in sys.stdin.buffer:
        try:
            response = decide(session, json.loads(line))
        except (ValueError, UnicodeError) as exc:
            response = error(None, "invalid_request", exc)
        print(json.dumps({**identity, **response}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
