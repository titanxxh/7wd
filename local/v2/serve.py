#!/usr/bin/env python3
"""CPU-only serve worker for the local table's V2 u81 opponents.

Speaks the JSONL protocol of ``duel_evaluation_runner --mode serve``. The
network is the frozen Phase 3b-2 ``Light`` policy (``frozen/``, unmodified);
replay, view encoding and the Phase 3b-3 search are in ``duel_v2_engine``.

``--search g32``: exact Gumbel-32 (budget 32, kmax 8, depth 7, kOn, c_scale 0.45).
``--search g64``: exact Gumbel-64 (budget 64, kmax 8, depth 9, kOn, c_scale 0.45).
``--search bare``: one sample from the softmax over the legal logits.
``--mode atomic-payment`` checks one serve request, read from stdin.
All draw from ``PolicyWord(KnowledgeHash(state, seat), seat, 20261216, 0)``,
so one position known to the AI always gives the same action.
"""
import os

# The table shares its host with GPU training. Hide every GPU before Torch is
# imported, whatever the container exposes.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen"))
sys.path.insert(0, os.environ.get("DUEL_V2_ENGINE_DIR", "/opt/7wd/lib"))

import torch  # noqa: E402
from torch import nn  # noqa: E402

import duel_v2_engine  # noqa: E402
from light import Light  # noqa: E402

CHECKPOINT_SHA256 = "c1550aae4d2733662169866e3347f36e6a0a805b480aab6a9e5b8d9ea9b143f8"
PARAMETER_DIGEST = "4076dc57c5ba8af6e00030075c962db63ef372b17ea90417ffb36cd1412e49ef"
POLICY_IDS = {"g32": 2026121632, "g64": 2026121664, "bare": 2026121600}
DEFAULT_THREADS = 1


def state_digest(weights):
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


class Policy(Light):
    """``Light`` with the trained heads and its constant off-board table cached."""

    def __init__(self, static):
        super().__init__(static, 96, True)
        self.value = nn.Linear(384, 1)
        self.outcome = nn.Linear(384, 9)
        self.margin = nn.Linear(384, 45)
        self.cliff = nn.Linear(384, 4)
        self.cached_table = None

    def table(self):
        if self.cached_table is None:
            self.cached_table = super().table()
        return self.cached_table

    @torch.inference_mode()
    def evaluate(self, arrays):
        pack = {name: torch.from_numpy(array) for name, array in arrays.items()}
        entities, state = self.graph_state(pack)
        logits = self.by_action(pack, entities, state)
        return logits[0].tolist(), self.value(state).tanh().item()


def load_policy(path):
    # Hash the bytes that are loaded, not a second read of the file.
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != CHECKPOINT_SHA256:
        raise ValueError(f"V2 u81 checkpoint SHA-256 is {actual}, expected {CHECKPOINT_SHA256}")
    weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["weights"]
    digest = state_digest(weights)
    if len(weights) != 85 or digest != PARAMETER_DIGEST:
        raise ValueError(f"V2 u81 parameter digest is {digest}, expected {PARAMETER_DIGEST}")
    static = torch.from_numpy(duel_v2_engine.structured_materials())
    if not torch.equal(static, weights["base.static"]):
        raise ValueError("V2 u81 was trained with a different material table")
    policy = Policy(static)
    policy.load_state_dict({name.removeprefix("base."): tensor for name, tensor in weights.items()})
    return policy.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("serve", "information-boundary", "atomic-payment"))
    parser.add_argument("--policy", required=True, help="path of the pinned u81 state.pt")
    parser.add_argument("--policy-id", required=True, type=int)
    parser.add_argument("--policy-hash", required=True)
    parser.add_argument("--search", required=True, choices=tuple(POLICY_IDS))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("V2_U81_THREADS", DEFAULT_THREADS)))
    args = parser.parse_args()

    try:
        if args.policy_hash != CHECKPOINT_SHA256 or args.policy_id != POLICY_IDS[args.search]:
            raise ValueError(f"policy ID or hash does not name V2 u81 {args.search}")
        torch.set_num_threads(args.threads)
        policy = load_policy(args.policy)
        engine = duel_v2_engine.Engine(
            args.search, args.policy_id, args.policy_hash, args.policy, policy.evaluate)
    except Exception as error:  # noqa: BLE001 - reported to the table as the reason
        print(json.dumps({"ok": False, "request_id": None,
                          "error": {"code": "policy_unavailable", "message": str(error)}}), flush=True)
        return 1

    if args.mode == "information-boundary":
        print(engine.information_boundary(), flush=True)
        return 0
    if args.mode == "atomic-payment":
        result = engine.atomic_payment(sys.stdin.buffer.readline())
        print(result, flush=True)
        return 0 if json.loads(result)["ok"] else 1
    print(engine.ready(), flush=True)
    for line in sys.stdin.buffer:
        print(engine.handle(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
