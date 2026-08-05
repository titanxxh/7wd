from __future__ import annotations

from typing import Mapping


CONTRACT_ID = "rapid-v27-current-parent-on-policy-value-stage-a-v1"
REPORT_CONTRACT_ID = "rapid-v27-current-parent-on-policy-value-stage-a-report-v1"
SCHEMA_VERSION = 1
UPDATE_PAIRS = 48
CONTROL_PAIRS = 16
CALIBRATION_FOLDS = 4
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360


def _best_subgroup_mse(
    view: Mapping[str, object], subgroup: str, key: str
) -> float:
    return min(
        float(simple[subgroup][key]["mse"])
        for simple in view["simple"].values()
    )


def stage_a_gates(
    *,
    macro: Mapping[str, object],
    micro: Mapping[str, object],
    pair_gain: Mapping[str, object],
    integrity: bool,
) -> dict[str, bool]:
    macro_candidate = macro["candidate"]
    micro_candidate = micro["candidate"]
    gates = {
        "integrity": bool(integrity),
        "macro_mse": (
            macro_candidate["mse"] <= macro["best_simple_mse"] - 0.03
        ),
        "macro_auc": (
            macro_candidate["auc"] >= macro["best_simple_auc"] + 0.08
        ),
        "micro_mse": (
            micro_candidate["mse"] <= micro["best_simple_mse"] - 0.03
        ),
        "micro_auc": (
            micro_candidate["auc"] >= micro["best_simple_auc"] + 0.08
        ),
        "age_2_auc": macro_candidate["ages"]["2"]["auc"] >= 0.58,
        "age_3_auc": macro_candidate["ages"]["3"]["auc"] >= 0.65,
        "prediction_std_min": macro_candidate["standard_deviation"] >= 0.10,
        "prediction_std_max": macro_candidate["standard_deviation"] <= 0.55,
        "positive_pairs": pair_gain["positive_pairs"] >= 10,
        "mean_pair_gain": pair_gain["mean_gain"] > 0.03,
    }
    for actor in ("0", "1"):
        gates[f"actor_{actor}_mse"] = (
            macro_candidate["actors"][actor]["mse"]
            <= _best_subgroup_mse(macro, "actors", actor)
        )
        gates[f"actor_{actor}_auc"] = (
            macro_candidate["actors"][actor]["auc"] >= 0.55
        )
    gates["passed"] = all(gates.values())
    return gates
