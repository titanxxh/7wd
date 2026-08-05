from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .model import MASKED_LOGIT, DenseResMlp


MODEL_ARCHITECTURE = "actor-canonical-dense-resmlp-v1"
CANONICALIZATION_CONTRACT_ID = "actor-canonical-information-state-v1"
HEADER_WIDTH = 138
MATERIAL_COUNT = 183
PLACEMENT_WIDTH = 6
OBSERVATION_SIZE = HEADER_WIDTH + MATERIAL_COUNT * PLACEMENT_WIDTH
EVENT_WIDTH = 14
MAX_VISIBLE_EVENTS = (INFORMATION_STATE_SIZE - OBSERVATION_SIZE) // EVENT_WIDTH
PENDING_NODE_COUNT = 32

CANONICALIZATION_CONTRACT = {
    "contract_id": CANONICALIZATION_CONTRACT_ID,
    "schema_version": 1,
    "information_state_size": INFORMATION_STATE_SIZE,
    "viewer_selector": {"index": 2, "player_0": 1, "player_1": 2},
    "header_code_swaps": {
        "viewer": {"indices": [2], "codes": [1, 2]},
        "actor": {
            "indices": [4] + [43 + 3 * index for index in range(PENDING_NODE_COUNT)],
            "codes": [5, 6],
        },
        "player": {"indices": [7, 8, 13, 37], "codes": [4, 5]},
    },
    "header_pair_swaps": [
        [14, 15],
        [16, 17],
        *[[22 + index, 28 + index] for index in range(6)],
        [34, 35],
    ],
    "placements": {
        "offset": HEADER_WIDTH,
        "count": MATERIAL_COUNT,
        "width": PLACEMENT_WIDTH,
        "owner_offset": 4,
        "owner_codes": [2, 3],
    },
    "events": {
        "offset": OBSERVATION_SIZE,
        "count": MAX_VISIBLE_EVENTS,
        "width": EVENT_WIDTH,
        "actor_offset": 2,
        "actor_codes": [4, 5],
        "owner_offset": 12,
        "owner_codes": [2, 3],
    },
    "preserved": [
        "official_information_state",
        "legal_action_ids",
        "legal_mask",
        "conflict_position",
        "padding_invalid_chance_no_owner_codes",
    ],
}
CANONICALIZATION_CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(
        CANONICALIZATION_CONTRACT, separators=(",", ":"), sort_keys=True
    ).encode()
).hexdigest()
EXPECTED_CANONICALIZATION_CONTRACT_SHA256 = (
    "1e09338517a17af0f9e7ded4edb058eac819e7f4ca979567ad9d8859e51bfef4"
)
if CANONICALIZATION_CONTRACT_SHA256 != EXPECTED_CANONICALIZATION_CONTRACT_SHA256:
    raise RuntimeError("actor-canonical information-state contract changed")


def _swap_codes(value: Tensor, left: int, right: int) -> Tensor:
    return torch.where(
        value == left,
        torch.full_like(value, right),
        torch.where(value == right, torch.full_like(value, left), value),
    )


def canonicalize_actor_input(information_state: Tensor) -> Tensor:
    if (
        information_state.ndim != 2
        or information_state.shape[1] != 18134
    ):
        raise ValueError("actor-canonical information state shape differs")

    source = information_state
    result = source.clone()
    player_one = source[:, 2] == 2

    result[:, 2] = torch.where(
        player_one, _swap_codes(source[:, 2], 1, 2), source[:, 2]
    )
    result[:, 4] = torch.where(
        player_one, _swap_codes(source[:, 4], 5, 6), source[:, 4]
    )
    for index in (7, 8, 13, 37):
        result[:, index] = torch.where(
            player_one,
            _swap_codes(source[:, index], 4, 5),
            source[:, index],
        )
    for index in range(32):
        offset = 43 + index * 3
        result[:, offset] = torch.where(
            player_one,
            _swap_codes(source[:, offset], 5, 6),
            source[:, offset],
        )

    for left, right in (
        (14, 15),
        (16, 17),
        (22, 28),
        (23, 29),
        (24, 30),
        (25, 31),
        (26, 32),
        (27, 33),
        (34, 35),
    ):
        result[:, left] = torch.where(
            player_one, source[:, right], source[:, left]
        )
        result[:, right] = torch.where(
            player_one, source[:, left], source[:, right]
        )

    source_placements = source[:, 138:1236].reshape(
        source.shape[0], 183, 6
    )
    result_placements = result[:, 138:1236].reshape(
        source.shape[0], 183, 6
    )
    placement_owner = source_placements[:, :, 4]
    result_placements[:, :, 4] = torch.where(
        player_one[:, None],
        _swap_codes(placement_owner, 2, 3),
        placement_owner,
    )

    source_events = source[:, 1236:].reshape(
        source.shape[0], 1207, 14
    )
    result_events = result[:, 1236:].reshape(
        source.shape[0], 1207, 14
    )
    event_actor = source_events[:, :, 2]
    event_owner = source_events[:, :, 12]
    result_events[:, :, 2] = torch.where(
        player_one[:, None], _swap_codes(event_actor, 4, 5), event_actor
    )
    result_events[:, :, 12] = torch.where(
        player_one[:, None], _swap_codes(event_owner, 2, 3), event_owner
    )
    return result


class ActorCanonicalDenseResMlp(nn.Module):
    __constants__ = ["information_state_size", "action_count"]

    def __init__(self) -> None:
        super().__init__()
        self.information_state_size = INFORMATION_STATE_SIZE
        self.action_count = ACTION_COUNT
        self.backbone = DenseResMlp()

    def forward(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        return self.backbone(
            canonicalize_actor_input(information_state), legal_mask
        )


class DensePolicyTrainingAdapter(nn.Module):
    __constants__ = ["canonical", "masked_logit"]

    def __init__(self, backbone: DenseResMlp, *, canonical: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.canonical = canonical
        self.masked_logit = MASKED_LOGIT

    def forward(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if self.canonical:
            information_state = canonicalize_actor_input(information_state)
        hidden = F.silu(self.backbone.encoder(information_state))
        for block in self.backbone.blocks:
            hidden = block(hidden)
        hidden = self.backbone.final_normalization(hidden)
        logits = self.backbone.policy(hidden)
        logits = torch.where(
            legal_mask,
            logits,
            torch.full_like(logits, self.masked_logit),
        )
        actor_value = torch.zeros(
            information_state.shape[0],
            dtype=hidden.dtype,
            device=hidden.device,
        )
        return logits, actor_value


def export_torchscript(model: ActorCanonicalDenseResMlp, output: Path) -> Path:
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    scripted = torch.jit.script(export_model)
    torch.jit.save(scripted, output)
    return output
