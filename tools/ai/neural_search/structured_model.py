from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tools.ai.generate import (
    MATERIAL_CATEGORIES,
    expand_actions,
    load_material,
    load_schema,
)

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .model import MASKED_LOGIT


MODEL_ARCHITECTURE = "structured-action-policy-v2"
EXPECTED_ACTION_DESCRIPTOR_SHA256 = (
    "55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5"
)
HEADER_WIDTH = 138
MATERIAL_COUNT = 183
PLACEMENT_WIDTH = 6
OBSERVATION_SIZE = HEADER_WIDTH + MATERIAL_COUNT * PLACEMENT_WIDTH
EVENT_WIDTH = 14
MAX_VISIBLE_EVENTS = (INFORMATION_STATE_SIZE - OBSERVATION_SIZE) // EVENT_WIDTH
RECENT_EVENT_COUNT = 256
ACTION_FAMILY_COUNT = 42
FULL_EVENT_STAT_WIDTH = EVENT_WIDTH * 2 + 16 + ACTION_FAMILY_COUNT + 2
ACTION_ARGUMENTS = 4
ACTION_ARGUMENT_VALUE_OFFSET = 16
ACTION_ARGUMENT_VOCABULARY = 128
PAYMENT_ACTION_START = 4_506
PAYMENT_ACTION_COUNT = 6
TOKEN_WIDTH = 64
CONTEXT_WIDTH = 256
EVENT_BIN_COUNT = 16
EVENTS_PER_BIN = RECENT_EVENT_COUNT // EVENT_BIN_COUNT


@dataclass(frozen=True)
class ActionDescriptors:
    kind: Tensor
    arguments: Tensor
    argument_mask: Tensor
    material_indices: Tensor
    contract_sha256: str


def _domain_material_category(
    domain_name: str, schema: dict[str, object]
) -> str | None:
    domain = schema["domains"][domain_name]
    if "material" in domain:
        return str(domain["material"])
    nested = domain.get("subsets_of")
    if nested is not None:
        return _domain_material_category(str(nested), schema)
    return None


def create_action_descriptors() -> ActionDescriptors:
    schema = load_schema()
    material = load_material()
    actions = expand_actions(schema, material)
    offsets: dict[str, int] = {}
    offset = 0
    for category in MATERIAL_CATEGORIES:
        offsets[category] = offset
        offset += len(material["categories"][category])
    if offset != MATERIAL_COUNT:
        raise ValueError("structured action material count differs")

    kinds: list[int] = []
    arguments: list[list[int]] = []
    argument_masks: list[list[bool]] = []
    material_indices: list[list[int]] = []
    identity_actions = []
    for action in actions:
        values = list(action.arguments[: action.argument_count])
        domains = list(action.argument_domains)
        if len(values) != len(domains):
            raise ValueError("structured action argument domains differ")
        padded_values = [
            value + ACTION_ARGUMENT_VALUE_OFFSET + 1 for value in values
        ]
        if any(
            value < 1 or value >= ACTION_ARGUMENT_VOCABULARY
            for value in padded_values
        ):
            raise ValueError("structured action argument exceeds vocabulary")
        padded_values.extend([0] * (ACTION_ARGUMENTS - len(padded_values)))
        mask = [True] * len(values) + [False] * (ACTION_ARGUMENTS - len(values))
        action_materials = []
        for value, domain_name in zip(values, domains):
            category = _domain_material_category(domain_name, schema)
            action_materials.append(
                -1 if category is None else offsets[category] + value - 1
            )
        action_materials.extend(
            [-1] * (ACTION_ARGUMENTS - len(action_materials))
        )
        kinds.append(action.kind_index)
        arguments.append(padded_values)
        argument_masks.append(mask)
        material_indices.append(action_materials)
        identity_actions.append(
            {
                "action_id": len(identity_actions),
                "kind": action.kind,
                "kind_index": action.kind_index,
                "arguments": values,
                "argument_domains": domains,
                "material_indices": action_materials[: len(values)],
            }
        )

    if len(kinds) != PAYMENT_ACTION_START:
        raise ValueError("structured generated action descriptor count differs")
    for resource in range(PAYMENT_ACTION_COUNT):
        kinds.append(ACTION_FAMILY_COUNT - 1)
        arguments.append(
            [resource + ACTION_ARGUMENT_VALUE_OFFSET + 1, 0, 0, 0]
        )
        argument_masks.append([True, False, False, False])
        material_indices.append([-1, -1, -1, -1])
        identity_actions.append(
            {
                "action_id": PAYMENT_ACTION_START + resource,
                "kind": "choose_payment_symbol",
                "kind_index": ACTION_FAMILY_COUNT - 1,
                "arguments": [resource],
                "argument_domains": ["resource"],
                "material_indices": [-1],
            }
        )
    if len(kinds) != ACTION_COUNT:
        raise ValueError("structured action descriptor count differs")
    identity = {
        "contract_id": "structured-action-descriptors-v1",
        "schema_version": 1,
        "action_count": ACTION_COUNT,
        "material_count": MATERIAL_COUNT,
        "argument_encoding": {
            "padding": 0,
            "value_offset": ACTION_ARGUMENT_VALUE_OFFSET,
            "vocabulary": ACTION_ARGUMENT_VOCABULARY,
        },
        "actions": identity_actions,
    }
    contract_sha256 = hashlib.sha256(
        json.dumps(identity, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    if contract_sha256 != EXPECTED_ACTION_DESCRIPTOR_SHA256:
        raise ValueError(
            "structured action descriptor identity differs: "
            f"{contract_sha256}"
        )
    return ActionDescriptors(
        kind=torch.tensor(kinds, dtype=torch.long),
        arguments=torch.tensor(arguments, dtype=torch.long),
        argument_mask=torch.tensor(argument_masks, dtype=torch.bool),
        material_indices=torch.tensor(material_indices, dtype=torch.long),
        contract_sha256=contract_sha256,
    )


class StructuredActionPolicy(nn.Module):
    __constants__ = [
        "information_state_size",
        "action_count",
        "masked_logit",
        "header_width",
        "material_count",
        "placement_width",
        "observation_size",
        "event_width",
        "max_visible_events",
        "recent_event_count",
        "action_argument_count",
        "action_family_count",
        "token_width",
        "context_width",
        "event_bin_count",
        "events_per_bin",
    ]

    def __init__(self, descriptors: ActionDescriptors) -> None:
        super().__init__()
        if (
            descriptors.kind.shape != (ACTION_COUNT,)
            or descriptors.arguments.shape != (ACTION_COUNT, ACTION_ARGUMENTS)
            or descriptors.argument_mask.shape != (ACTION_COUNT, ACTION_ARGUMENTS)
            or descriptors.material_indices.shape
            != (ACTION_COUNT, ACTION_ARGUMENTS)
        ):
            raise ValueError("structured action descriptor shape differs")
        self.information_state_size = INFORMATION_STATE_SIZE
        self.action_count = ACTION_COUNT
        self.masked_logit = MASKED_LOGIT
        self.header_width = HEADER_WIDTH
        self.material_count = MATERIAL_COUNT
        self.placement_width = PLACEMENT_WIDTH
        self.observation_size = OBSERVATION_SIZE
        self.event_width = EVENT_WIDTH
        self.max_visible_events = MAX_VISIBLE_EVENTS
        self.recent_event_count = RECENT_EVENT_COUNT
        self.action_argument_count = ACTION_ARGUMENTS
        self.action_family_count = ACTION_FAMILY_COUNT
        self.token_width = TOKEN_WIDTH
        self.context_width = CONTEXT_WIDTH
        self.event_bin_count = EVENT_BIN_COUNT
        self.events_per_bin = EVENTS_PER_BIN
        self.descriptor_contract_sha256 = descriptors.contract_sha256
        self.register_buffer("action_kind", descriptors.kind.clone())
        self.register_buffer("action_arguments", descriptors.arguments.clone())
        self.register_buffer(
            "action_argument_mask", descriptors.argument_mask.clone()
        )
        self.register_buffer(
            "action_material_indices", descriptors.material_indices.clone()
        )
        self.register_buffer(
            "material_ids", torch.arange(MATERIAL_COUNT, dtype=torch.long) + 1
        )

        self.header = nn.Sequential(
            nn.LayerNorm(HEADER_WIDTH),
            nn.Linear(HEADER_WIDTH, CONTEXT_WIDTH),
            nn.SiLU(),
            nn.Linear(CONTEXT_WIDTH, CONTEXT_WIDTH),
        )

        self.placement_material_embedding = nn.Embedding(
            MATERIAL_COUNT + 1, TOKEN_WIDTH
        )
        self.placement_zone_embedding = nn.Embedding(32, TOKEN_WIDTH)
        self.placement_owner_embedding = nn.Embedding(8, TOKEN_WIDTH)
        self.placement_flags_embedding = nn.Embedding(256, TOKEN_WIDTH)
        self.placement_numeric = nn.Linear(PLACEMENT_WIDTH, TOKEN_WIDTH)
        self.placement_normalization = nn.LayerNorm(TOKEN_WIDTH)
        self.placement_attention = nn.Linear(TOKEN_WIDTH, 1)
        self.material_role_queries = nn.Parameter(
            torch.empty(ACTION_ARGUMENTS, TOKEN_WIDTH)
        )

        self.event_kind_embedding = nn.Embedding(16, TOKEN_WIDTH)
        self.event_actor_embedding = nn.Embedding(8, TOKEN_WIDTH)
        self.event_action_kind_embedding = nn.Embedding(
            ACTION_FAMILY_COUNT + 1, TOKEN_WIDTH
        )
        self.event_material_embedding = nn.Embedding(
            MATERIAL_COUNT + 2, TOKEN_WIDTH
        )
        self.event_zone_embedding = nn.Embedding(32, TOKEN_WIDTH)
        self.event_owner_embedding = nn.Embedding(8, TOKEN_WIDTH)
        self.event_flags_embedding = nn.Embedding(256, TOKEN_WIDTH)
        self.event_numeric = nn.Linear(EVENT_WIDTH, TOKEN_WIDTH)
        self.event_normalization = nn.LayerNorm(TOKEN_WIDTH)
        self.event_bin_embedding = nn.Embedding(EVENT_BIN_COUNT, TOKEN_WIDTH)
        self.event_summary = nn.Sequential(
            nn.LayerNorm(EVENT_BIN_COUNT * TOKEN_WIDTH),
            nn.Linear(EVENT_BIN_COUNT * TOKEN_WIDTH, CONTEXT_WIDTH),
            nn.SiLU(),
            nn.Linear(CONTEXT_WIDTH, CONTEXT_WIDTH),
        )
        self.full_event_summary = nn.Sequential(
            nn.LayerNorm(FULL_EVENT_STAT_WIDTH),
            nn.Linear(FULL_EVENT_STAT_WIDTH, TOKEN_WIDTH),
            nn.SiLU(),
            nn.Linear(TOKEN_WIDTH, TOKEN_WIDTH),
        )

        self.context = nn.Sequential(
            nn.LayerNorm(CONTEXT_WIDTH * 2 + TOKEN_WIDTH * 4),
            nn.Linear(CONTEXT_WIDTH * 2 + TOKEN_WIDTH * 4, CONTEXT_WIDTH),
            nn.SiLU(),
            nn.Linear(CONTEXT_WIDTH, CONTEXT_WIDTH),
            nn.LayerNorm(CONTEXT_WIDTH),
        )

        self.action_kind_embedding = nn.Embedding(
            ACTION_FAMILY_COUNT, CONTEXT_WIDTH
        )
        self.action_argument_embedding = nn.Embedding(128, CONTEXT_WIDTH)
        self.action_argument_position = nn.Embedding(
            ACTION_ARGUMENTS, CONTEXT_WIDTH
        )
        self.action_count_embedding = nn.Embedding(
            ACTION_ARGUMENTS + 1, CONTEXT_WIDTH
        )
        self.action_projection = nn.Sequential(
            nn.LayerNorm(CONTEXT_WIDTH),
            nn.Linear(CONTEXT_WIDTH, CONTEXT_WIDTH),
            nn.SiLU(),
            nn.Linear(CONTEXT_WIDTH, CONTEXT_WIDTH),
        )
        self.action_bias = nn.Linear(CONTEXT_WIDTH, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.material_role_queries, mean=0.0, std=0.02)

    @staticmethod
    def _signed_log1p(value: Tensor) -> Tensor:
        return torch.sign(value) * torch.log1p(torch.abs(value))

    def _placement_tokens(
        self, information_state: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        placements = information_state[
            :, self.header_width : self.observation_size
        ].reshape(-1, self.material_count, self.placement_width)
        valid = placements[:, :, 0] > 0
        material = placements[:, :, 1].to(torch.long).clamp(0, self.material_count)
        token = self.placement_numeric(self._signed_log1p(placements))
        token = token + self.placement_material_embedding(material)
        token = token + self.placement_zone_embedding(
            placements[:, :, 2].to(torch.long).clamp(0, 31)
        )
        token = token + self.placement_owner_embedding(
            placements[:, :, 4].to(torch.long).clamp(0, 7)
        )
        token = token + self.placement_flags_embedding(
            placements[:, :, 5].to(torch.long).clamp(0, 255)
        )
        token = self.placement_normalization(F.silu(token))
        weight = valid.to(token.dtype).unsqueeze(-1)
        count = weight.sum(dim=1).clamp_min(1.0)
        mean = (token * weight).sum(dim=1) / count
        maximum = torch.where(
            valid.unsqueeze(-1), token, torch.full_like(token, -1.0e9)
        ).amax(dim=1)
        maximum = torch.where(
            valid.any(dim=1, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        attention_logit = self.placement_attention(token).squeeze(-1)
        attention_logit = torch.where(
            valid, attention_logit, torch.full_like(attention_logit, -1.0e9)
        )
        attention = torch.softmax(attention_logit, dim=1) * valid.to(token.dtype)
        attention = attention / attention.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0e-12)
        attended = (token * attention.unsqueeze(-1)).sum(dim=1)
        return token, material, mean, maximum, attended

    def _summarize_events(
        self, information_state: Tensor
    ) -> tuple[Tensor, Tensor]:
        events = information_state[:, self.observation_size :].reshape(
            -1, self.max_visible_events, self.event_width
        )
        full_valid = events[:, :, 0] > 0
        full_weight = full_valid.to(events.dtype).unsqueeze(-1)
        event_count = full_valid.sum(dim=1)
        denominator = event_count.to(events.dtype).clamp_min(1.0).unsqueeze(-1)
        transformed = self._signed_log1p(events)
        full_mean = (transformed * full_weight).sum(dim=1) / denominator
        full_maximum = torch.where(
            full_valid.unsqueeze(-1),
            transformed,
            torch.full_like(transformed, -1.0e9),
        ).amax(dim=1)
        full_maximum = torch.where(
            full_valid.any(dim=1, keepdim=True),
            full_maximum,
            torch.zeros_like(full_maximum),
        )
        event_kind = events[:, :, 1].to(torch.long).clamp(0, 15)
        event_kind_axis = torch.arange(16, device=events.device)
        event_kind_frequency = (
            (event_kind.unsqueeze(-1) == event_kind_axis.view(1, 1, 16))
            .to(events.dtype)
            .mul(full_weight)
            .sum(dim=1)
            / denominator
        )
        action_kind = events[:, :, 3].to(torch.long).clamp(
            0, self.action_family_count
        )
        action_kind_axis = torch.arange(
            self.action_family_count + 1, device=events.device
        )
        action_kind_frequency = (
            (
                action_kind.unsqueeze(-1)
                == action_kind_axis.view(1, 1, self.action_family_count + 1)
            )
            .to(events.dtype)
            .mul(full_weight)
            .sum(dim=1)
            / denominator
        )
        full_summary = self.full_event_summary(
            torch.cat(
                (
                    full_mean,
                    full_maximum,
                    event_kind_frequency,
                    action_kind_frequency,
                    torch.log1p(event_count.to(events.dtype)).unsqueeze(-1),
                ),
                dim=1,
            )
        )
        recent_offset = torch.arange(
            self.recent_event_count, device=events.device
        ).unsqueeze(0)
        recent_index = (
            event_count.unsqueeze(1) - self.recent_event_count + recent_offset
        )
        valid = recent_index >= 0
        events = events.gather(
            1,
            recent_index.clamp(0, self.max_visible_events - 1)
            .unsqueeze(-1)
            .expand(-1, -1, self.event_width),
        )
        token = self.event_numeric(self._signed_log1p(events))
        token = token + self.event_kind_embedding(
            events[:, :, 1].to(torch.long).clamp(0, 15)
        )
        token = token + self.event_actor_embedding(
            events[:, :, 2].to(torch.long).clamp(0, 7)
        )
        token = token + self.event_action_kind_embedding(
            events[:, :, 3].to(torch.long).clamp(0, self.action_family_count)
        )
        token = token + self.event_material_embedding(
            events[:, :, 9].to(torch.long).clamp(0, self.material_count + 1)
        )
        token = token + self.event_zone_embedding(
            events[:, :, 10].to(torch.long).clamp(0, 31)
        )
        token = token + self.event_owner_embedding(
            events[:, :, 12].to(torch.long).clamp(0, 7)
        )
        token = token + self.event_flags_embedding(
            events[:, :, 13].to(torch.long).clamp(0, 255)
        )
        token = self.event_normalization(F.silu(token))
        token = token.reshape(
            -1, self.event_bin_count, self.events_per_bin, self.token_width
        )
        valid = valid.reshape(
            -1, self.event_bin_count, self.events_per_bin
        )
        weight = valid.to(token.dtype).unsqueeze(-1)
        count = weight.sum(dim=2).clamp_min(1.0)
        pooled = (token * weight).sum(dim=2) / count
        nonempty = valid.any(dim=2).unsqueeze(-1)
        bins = torch.arange(self.event_bin_count, device=token.device)
        pooled = torch.where(
            nonempty,
            pooled + self.event_bin_embedding(bins).unsqueeze(0),
            torch.zeros_like(pooled),
        )
        return self.event_summary(pooled.flatten(1)), full_summary

    def _action_keys(self) -> Tensor:
        key = self.action_kind_embedding(self.action_kind)
        position = torch.arange(self.action_argument_count, device=key.device)
        arguments = self.action_argument_embedding(
            self.action_arguments.clamp(0, 127)
        ) + self.action_argument_position(position).unsqueeze(0)
        argument_weight = self.action_argument_mask.to(key.dtype).unsqueeze(-1)
        key = key + (arguments * argument_weight).sum(dim=1)
        count = self.action_argument_mask.sum(dim=1).to(torch.long)
        key = key + self.action_count_embedding(count)
        return self.action_projection(key)

    def _material_action_score(
        self, placement_token: Tensor, placement_material: Tensor
    ) -> Tensor:
        role_scores = torch.einsum(
            "bmd,rd->brm", placement_token, self.material_role_queries
        )
        material_match = placement_material.unsqueeze(2) == self.material_ids.view(
            1, 1, self.material_count
        )
        role_scores = role_scores.matmul(material_match.to(role_scores.dtype))
        indices = self.action_material_indices.transpose(0, 1)
        gathered = role_scores.gather(
            2,
            indices.clamp_min(0).unsqueeze(0).expand(
                placement_token.shape[0], -1, -1
            ),
        )
        mask = (indices >= 0).to(gathered.dtype).unsqueeze(0)
        return (gathered * mask).sum(dim=1) / (self.token_width**0.5)

    def forward(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        if (
            information_state.ndim != 2
            or information_state.shape[1] != self.information_state_size
        ):
            raise ValueError(
                "information state shape does not match structured-action-policy-v2"
            )
        if (
            legal_mask.dtype != torch.bool
            or legal_mask.ndim != 2
            or legal_mask.shape[0] != information_state.shape[0]
            or legal_mask.shape[1] != self.action_count
        ):
            raise ValueError(
                "legal mask shape does not match structured-action-policy-v2"
            )
        header = self.header(
            self._signed_log1p(information_state[:, : self.header_width])
        )
        (
            placement_token,
            placement_material,
            placement_mean,
            placement_max,
            placement_attention,
        ) = self._placement_tokens(information_state)
        recent_events, full_events = self._summarize_events(information_state)
        context = self.context(
            torch.cat(
                (
                    header,
                    placement_mean,
                    placement_max,
                    placement_attention,
                    recent_events,
                    full_events,
                ),
                dim=1,
            )
        )
        action_key = self._action_keys()
        logits = context.matmul(action_key.transpose(0, 1)) / (
            self.context_width**0.5
        )
        logits = logits + self.action_bias(action_key).squeeze(-1).unsqueeze(0)
        logits = logits + self._material_action_score(
            placement_token, placement_material
        )
        logits = torch.where(
            legal_mask,
            logits,
            torch.full_like(logits, self.masked_logit),
        )
        actor_value = context[:, 0] * 0.0
        return logits, actor_value


def create_structured_action_policy() -> StructuredActionPolicy:
    return StructuredActionPolicy(create_action_descriptors())


def export_torchscript(model: StructuredActionPolicy, output: Path) -> Path:
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    scripted = torch.jit.script(export_model)
    torch.jit.save(scripted, output)
    return output
