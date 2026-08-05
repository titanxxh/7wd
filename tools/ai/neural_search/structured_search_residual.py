from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from .multigeneration import GENERATIONS
from .sampling import SelfPlayReference, SelfPlayWindowSampler
from .selfplay import MappedSelfPlayWindow


CONTRACT_ID = "rapid-v21-structured-search-residual-prototype-v1"
REPORT_CONTRACT_ID = "rapid-v21-structured-search-residual-prototype-report-v1"
VISIT_UPDATE_STREAM = "rapid-v21-structured-search-residual:visit-update"
VISIT_CONTROL_STREAM = "rapid-v21-structured-search-residual:visit-control"
VISIT_AUDIT_STREAM = "rapid-v21-structured-search-residual:visit-audit"
PARTITION_PAIR_RANGES = {
    "update": (0, 80),
    "control": (80, 104),
    "audit": (104, 128),
}
EXPECTED_PARTITION_ROWS = {
    "update": {1: 19_992, 2: 19_383, 3: 19_709, 4: 19_537},
    "control": {1: 6_211, 2: 5_945, 3: 5_808, 4: 5_917},
    "audit": {1: 5_832, 2: 5_812, 3: 5_944, 4: 6_043},
}
EXPERT_LOSS_WEIGHT = 0.625
VISIT_LOSS_WEIGHT = 0.375
REFERENCE_KL_WEIGHT = 4.0
ROWS_PER_GENERATION_PER_UPDATE = 32
CONTROL_ROWS_PER_GENERATION = 512


class StructuredSearchResidualError(RuntimeError):
    pass


def partition_generation_games(
    generation: int,
    manifest: Mapping[str, object],
    partition: str,
) -> tuple[tuple[int, int], ...]:
    if generation not in GENERATIONS or partition not in PARTITION_PAIR_RANGES:
        raise StructuredSearchResidualError(
            "structured search partition request is invalid"
        )
    if int(manifest.get("collection_generation", -1)) != generation:
        raise StructuredSearchResidualError(
            "structured search generation identity differs"
        )
    games = manifest.get("training_shard", {}).get("games", [])
    if not isinstance(games, list) or len(games) != 256:
        raise StructuredSearchResidualError(
            "structured search generation must contain 256 games"
        )
    by_pair: dict[int, list[Mapping[str, object]]] = {}
    for game in games:
        if not isinstance(game, Mapping):
            raise StructuredSearchResidualError(
                "structured search game descriptor is invalid"
            )
        pair_index = int(game.get("pair_index", -1))
        by_pair.setdefault(pair_index, []).append(game)
    if tuple(sorted(by_pair)) != tuple(range(128)):
        raise StructuredSearchResidualError(
            "structured search pair index coverage differs"
        )
    normalized: list[tuple[int, int]] = []
    start_pair, stop_pair = PARTITION_PAIR_RANGES[partition]
    for pair_index in range(128):
        pair = sorted(
            by_pair[pair_index], key=lambda item: int(item.get("seat_swap", -1))
        )
        if (
            len(pair) != 2
            or [int(item.get("seat_swap", -1)) for item in pair] != [0, 1]
            or int(pair[0].get("root_seed", -1))
            != int(pair[1].get("root_seed", -2))
        ):
            raise StructuredSearchResidualError(
                "structured search pair is not double-seat complete"
            )
        if start_pair <= pair_index < stop_pair:
            for game in pair:
                row_start = int(game.get("row_start", -1))
                decisions = int(game.get("decisions", -1))
                if row_start < 0 or decisions < 1:
                    raise StructuredSearchResidualError(
                        "structured search game row range is invalid"
                    )
                normalized.append((row_start, decisions))
    expected_games = (stop_pair - start_pair) * 2
    expected_rows = EXPECTED_PARTITION_ROWS[partition][generation]
    if len(normalized) != expected_games or sum(item[1] for item in normalized) != expected_rows:
        raise StructuredSearchResidualError(
            "structured search partition row identity differs"
        )
    return tuple(normalized)


def partition_samplers(
    self_play: MappedSelfPlayWindow,
    *,
    partition: str,
    stream: str,
) -> dict[int, SelfPlayWindowSampler]:
    if tuple(sorted(self_play.generations)) != GENERATIONS or not stream:
        raise StructuredSearchResidualError(
            "structured search sampler input differs"
        )
    return {
        generation: SelfPlayWindowSampler(
            {
                generation: partition_generation_games(
                    generation,
                    self_play.generations[generation].manifest,
                    partition,
                )
            },
            stream=f"{stream}:{partition}:{generation}",
        )
        for generation in GENERATIONS
    }


def balanced_partition_references(
    samplers: Mapping[int, SelfPlayWindowSampler],
    *,
    start_counter: int,
    rows_per_generation: int,
) -> tuple[SelfPlayReference, ...]:
    if (
        tuple(sorted(samplers)) != GENERATIONS
        or start_counter < 0
        or rows_per_generation < 1
    ):
        raise StructuredSearchResidualError(
            "structured search balanced sample range differs"
        )
    references = tuple(
        reference
        for generation in GENERATIONS
        for reference in samplers[generation].sample_batch(
            start_counter, rows_per_generation
        )
    )
    if any(
        sum(reference.generation == generation for reference in references)
        != rows_per_generation
        for generation in GENERATIONS
    ):
        raise StructuredSearchResidualError(
            "structured search batch is not generation-balanced"
        )
    return references


def visit_cross_entropy(
    logits: Tensor,
    legal_mask: Tensor,
    visit_distribution: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    if (
        logits.shape != legal_mask.shape
        or logits.shape != visit_distribution.shape
        or legal_mask.dtype != torch.bool
        or reduction not in {"mean", "none", "sum"}
        or not bool(torch.all(visit_distribution[~legal_mask] == 0).item())
    ):
        raise StructuredSearchResidualError(
            "structured search visit tensors differ"
        )
    mass = visit_distribution.sum(dim=1)
    if not bool(
        torch.allclose(mass, torch.ones_like(mass), atol=1.0e-6, rtol=0.0)
    ):
        raise StructuredSearchResidualError(
            "structured search visit distributions do not sum to one"
        )
    losses = -(
        visit_distribution * F.log_softmax(logits, dim=1)
    ).sum(dim=1)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.mean()


def residual_objective(
    expert_loss: Tensor,
    visit_loss: Tensor,
    reference_kl: Tensor,
) -> Tensor:
    return (
        EXPERT_LOSS_WEIGHT * expert_loss
        + VISIT_LOSS_WEIGHT * visit_loss
        + REFERENCE_KL_WEIGHT * reference_kl
    )


def endpoint_gates(
    baseline: Mapping[str, Mapping[str, float]],
    endpoint: Mapping[str, Mapping[str, float]],
) -> dict[str, bool]:
    gates = {
        "search_visit_loss": endpoint["search"]["visit_loss"]
        <= baseline["search"]["visit_loss"] * 0.98,
        "search_top1_accuracy": endpoint["search"]["top1_accuracy"]
        >= baseline["search"]["top1_accuracy"] + 0.005,
        "bga_nll": endpoint["bga"]["nll"] <= baseline["bga"]["nll"] + 0.002,
        "bga_accuracy": endpoint["bga"]["accuracy"]
        >= baseline["bga"]["accuracy"] - 0.0025,
        "teacher_pairwise_loss": endpoint["teacher"]["pairwise_loss"]
        <= baseline["teacher"]["pairwise_loss"] * 1.01,
        "teacher_pairwise_accuracy": endpoint["teacher"]["pairwise_accuracy"]
        >= baseline["teacher"]["pairwise_accuracy"] - 0.005,
        "teacher_top1_accuracy": endpoint["teacher"]["top1_accuracy"]
        >= baseline["teacher"]["top1_accuracy"] - 0.005,
        "bga_reference_kl": endpoint["bga"]["reference_kl"] <= 0.02,
        "teacher_reference_kl": endpoint["teacher"]["reference_kl"] <= 0.02,
        "search_reference_kl": endpoint["search"]["reference_kl"] <= 0.02,
        "search_argmax_changed_min": endpoint["search"]["argmax_changed"]
        >= 0.01,
        "search_argmax_changed_max": endpoint["search"]["argmax_changed"]
        <= 0.10,
    }
    gates["passed"] = all(gates.values())
    return gates
