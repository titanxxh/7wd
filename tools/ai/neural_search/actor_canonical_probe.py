from __future__ import annotations

import math
from typing import Mapping


CONTRACT_ID = "rapid-v35-actor-canonical-input-prototype-v1"
REPORT_CONTRACT_ID = "rapid-v35-actor-canonical-input-report-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20260805
TRAIN_UPDATES = 256
TRAIN_BATCH_SIZE = 2048
EVALUATION_BATCH_SIZE = 512
FIRST_PROGRESS_UPDATE = 32
FIRST_PROGRESS_DEADLINE_SECONDS = 60.0
TOTAL_DEADLINE_SECONDS = 1200.0

OVERALL_NLL_IMPROVEMENT = 0.010
OVERALL_ACCURACY_IMPROVEMENT = 0.005
ACTOR_NLL_IMPROVEMENT = 0.005
CELL_NLL_TOLERANCE = 0.002
CELL_ACCURACY_TOLERANCE = 0.0025
ACTOR_ACCURACY_GAP_TOLERANCE = 0.0025
COMPILED_LOGIT_ATOL = 1.0e-5

PARTITIONS = ("update", "control", "audit")
EXPECTED_PARTITION_GROUPS = {"update": 329, "control": 64, "audit": 64}
EXPECTED_PARTITION_SAMPLES = {
    "update": 118_347,
    "control": 27_686,
    "audit": 19_264,
}
EXPECTED_SUPPORTED_CELL_SAMPLES = {
    "update": {
        "actor_0|starter_true": 59_552,
        "actor_1|starter_false": 58_795,
    },
    "control": {
        "actor_0|starter_true": 14_157,
        "actor_1|starter_false": 13_529,
    },
    "audit": {
        "actor_0|starter_true": 9_683,
        "actor_1|starter_false": 9_581,
    },
}
EXPECTED_STRUCTURAL_ZERO_CELLS = (
    "actor_0|starter_false",
    "actor_1|starter_true",
)


class ActorCanonicalProbeError(RuntimeError):
    pass


def _metric_finite(metric: Mapping[str, object]) -> bool:
    return (
        int(metric.get("samples", 0)) > 0
        and math.isfinite(float(metric.get("nll", math.nan)))
        and math.isfinite(float(metric.get("accuracy", math.nan)))
    )


def partition_gates(
    raw: Mapping[str, object], canonical: Mapping[str, object]
) -> dict[str, object]:
    raw_overall = raw["overall"]
    canonical_overall = canonical["overall"]
    actor_gates = {}
    for actor in ("0", "1"):
        raw_actor = raw["actors"][actor]
        canonical_actor = canonical["actors"][actor]
        actor_gates[actor] = {
            "nll": float(canonical_actor["nll"])
            <= float(raw_actor["nll"]) - ACTOR_NLL_IMPROVEMENT,
            "accuracy": float(canonical_actor["accuracy"])
            >= float(raw_actor["accuracy"]),
            "samples_exact": int(canonical_actor["samples"])
            == int(raw_actor["samples"]),
        }
        actor_gates[actor]["passed"] = all(actor_gates[actor].values())

    cell_gates = {}
    for cell in sorted(raw["cells"]):
        raw_cell = raw["cells"][cell]
        canonical_cell = canonical["cells"][cell]
        cell_gates[cell] = {
            "nll": float(canonical_cell["nll"])
            <= float(raw_cell["nll"]) + CELL_NLL_TOLERANCE,
            "accuracy": float(canonical_cell["accuracy"])
            >= float(raw_cell["accuracy"]) - CELL_ACCURACY_TOLERANCE,
            "samples_exact": int(canonical_cell["samples"])
            == int(raw_cell["samples"]),
        }
        cell_gates[cell]["passed"] = all(cell_gates[cell].values())

    raw_gap = abs(
        float(raw["actors"]["0"]["accuracy"])
        - float(raw["actors"]["1"]["accuracy"])
    )
    canonical_gap = abs(
        float(canonical["actors"]["0"]["accuracy"])
        - float(canonical["actors"]["1"]["accuracy"])
    )
    finite = all(
        _metric_finite(metric)
        for view in (raw, canonical)
        for metric in (
            [view["overall"]]
            + list(view["actors"].values())
            + list(view["cells"].values())
        )
    )
    gates: dict[str, object] = {
        "overall_nll": float(canonical_overall["nll"])
        <= float(raw_overall["nll"]) - OVERALL_NLL_IMPROVEMENT,
        "overall_accuracy": float(canonical_overall["accuracy"])
        >= float(raw_overall["accuracy"]) + OVERALL_ACCURACY_IMPROVEMENT,
        "overall_samples_exact": int(canonical_overall["samples"])
        == int(raw_overall["samples"]),
        "actor_accuracy_gap": canonical_gap
        <= raw_gap + ACTOR_ACCURACY_GAP_TOLERANCE,
        "actor_accuracy_gap_raw": raw_gap,
        "actor_accuracy_gap_canonical": canonical_gap,
        "actors": actor_gates,
        "cells": cell_gates,
        "input_identity": raw.get("input_sha256")
        == canonical.get("input_sha256"),
        "legal_mask_exact": bool(raw.get("legal_mask_exact"))
        and bool(canonical.get("legal_mask_exact")),
        "zero_value": bool(raw.get("zero_value"))
        and bool(canonical.get("zero_value")),
        "canonical_identity": bool(canonical.get("canonical_identity")),
        "structural_zero_cells": raw.get("structural_zero_cells")
        == canonical.get("structural_zero_cells")
        == {cell: 0 for cell in EXPECTED_STRUCTURAL_ZERO_CELLS},
        "finite": finite,
    }
    gates["passed"] = bool(
        gates["overall_nll"]
        and gates["overall_accuracy"]
        and gates["overall_samples_exact"]
        and gates["actor_accuracy_gap"]
        and gates["input_identity"]
        and gates["legal_mask_exact"]
        and gates["zero_value"]
        and gates["canonical_identity"]
        and gates["structural_zero_cells"]
        and gates["finite"]
        and all(value["passed"] for value in actor_gates.values())
        and all(value["passed"] for value in cell_gates.values())
    )
    return gates


def reproducible_view(repetition: Mapping[str, object]) -> dict[str, object]:
    arms = {}
    for name, arm in repetition["arms"].items():
        arms[name] = {
            key: value
            for key, value in arm.items()
            if key not in ("elapsed_seconds", "peak_cuda_bytes")
        }
    return {
        "repetition_contract": repetition["repetition_contract"],
        "initial_state_sha256": repetition["initial_state_sha256"],
        "arms": arms,
        "control": repetition["control"],
        "control_gates": repetition["control_gates"],
        "audit": repetition.get("audit"),
        "audit_gates": repetition.get("audit_gates"),
    }
