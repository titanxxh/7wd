#!/usr/bin/env python3
"""CPU-only serve worker for the local table's V2 opponents (u81 and J4 u20).

Speaks the JSONL protocol of ``duel_evaluation_runner --mode serve``. The
base network is the frozen Phase 3b-2 ``Light`` policy (``frozen/``, unmodified);
J4 u20 adds the Phase 3b-5-fix9 ``V2-96-Aux-GatedResV`` (T=4) residual value
head; replay, view encoding and the Phase 3b-3 search are in ``duel_v2_engine``.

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

J4_U20_CHECKPOINT_SHA256 = "192dcf39fd532b5ccf0a74f63575b2f5cf317c7d20c6f6eb296962507f34352d"
J4_U20_PARAMETER_DIGEST = "9308cc97e026e7b5b87f9c975081aa85e557d797dd217c2c6f46982f9e7ca3d8"
J4_U20_POLICY_IDS = {"g32": 2026123032, "g64": 2026123064, "bare": 2026123000}

POLICY_SPECS = {
    CHECKPOINT_SHA256: {
        "name": "V2 u81",
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "parameter_digest": PARAMETER_DIGEST,
        "tensors": 85,
        "gate_t": None,
        "policy_ids": POLICY_IDS,
    },
    J4_U20_CHECKPOINT_SHA256: {
        "name": "V2 J4 u20",
        "checkpoint_sha256": J4_U20_CHECKPOINT_SHA256,
        "parameter_digest": J4_U20_PARAMETER_DIGEST,
        "tensors": 91,
        "gate_t": 4,
        "policy_ids": J4_U20_POLICY_IDS,
    },
}
SEARCH_MODES = tuple(POLICY_IDS)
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


class GatedResVPolicy(Policy):
    """``V2-96-Aux-GatedResV``: adds the gated science-endgame residual head."""

    def __init__(self, static, gate_t):
        super().__init__(static)
        self.gate_t = gate_t
        self.value_res = nn.Sequential(
            nn.LayerNorm(390),
            nn.Linear(390, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    @torch.inference_mode()
    def evaluate(self, arrays):
        pack = {name: torch.from_numpy(array) for name, array in arrays.items()}
        entities, state = self.graph_state(pack)
        logits = self.by_action(pack, entities, state)
        cont = pack["global_cont"]
        sci = cont[:, 92:94]
        x, y = (sci * 6.0).split(1, dim=1)
        sci6 = torch.cat((
            sci,
            (x >= 3.5).to(sci.dtype),
            (x >= 4.5).to(sci.dtype),
            (y >= 3.5).to(sci.dtype),
            (y >= 4.5).to(sci.dtype),
        ), dim=1)
        mask = ((sci * 6.0).max(dim=1).values >= (self.gate_t - 0.5)).to(cont.dtype)
        base_v = self.value(state).squeeze(1)
        res_v = mask * self.value_res(torch.cat((state, sci6), dim=1)).squeeze(1)
        total = base_v + res_v
        if mask.item() == 0.0 and (res_v.item() != 0.0 or total.item() != base_v.item()):
            raise RuntimeError("V2 J4 u20 gate-off residual invariant violated")
        value = total.tanh()
        if not torch.isfinite(value).all():
            raise RuntimeError("V2 J4 u20 produced a non-finite value")
        return logits[0].tolist(), value.item()


def load_policy(path, spec=POLICY_SPECS[CHECKPOINT_SHA256]):
    # Hash the bytes that are loaded, not a second read of the file.
    name = spec["name"]
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != spec["checkpoint_sha256"]:
        raise ValueError(f"{name} checkpoint SHA-256 is {actual}, expected {spec['checkpoint_sha256']}")
    weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["weights"]
    digest = state_digest(weights)
    if len(weights) != spec["tensors"] or digest != spec["parameter_digest"]:
        raise ValueError(f"{name} parameter digest is {digest}, expected {spec['parameter_digest']}")
    static = torch.from_numpy(duel_v2_engine.structured_materials())
    if not torch.equal(static, weights["base.static"]):
        raise ValueError(f"{name} was trained with a different material table")
    policy = Policy(static) if spec["gate_t"] is None else GatedResVPolicy(static, spec["gate_t"])
    policy.load_state_dict({key.removeprefix("base."): tensor for key, tensor in weights.items()}, strict=True)
    return policy.eval().requires_grad_(False)


def main():
    default_threads = int(os.environ.get("V2_THREADS", os.environ.get("V2_U81_THREADS", DEFAULT_THREADS)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("serve", "information-boundary", "atomic-payment"))
    parser.add_argument("--policy", required=True, help="path of the pinned V2 state.pt")
    parser.add_argument("--policy-id", required=True, type=int)
    parser.add_argument("--policy-hash", required=True)
    parser.add_argument("--search", required=True, choices=SEARCH_MODES)
    parser.add_argument("--threads", type=int, default=default_threads)
    args = parser.parse_args()

    try:
        spec = POLICY_SPECS.get(args.policy_hash)
        if spec is None or args.policy_id != spec["policy_ids"][args.search]:
            raise ValueError(f"policy ID or hash does not name a pinned V2 {args.search} opponent")
        torch.set_num_threads(args.threads)
        policy = load_policy(args.policy, spec)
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
