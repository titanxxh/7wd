from __future__ import annotations

import copy
from typing import Mapping

from tools.ai.neural_search import information_set_terminal_reanalysis as terminal


CONTRACT_ID = "rapid-v36-onestep-terminal-reanalysis-v1"
REPORT_CONTRACT_ID = "rapid-v36-onestep-terminal-reanalysis-report-v1"
RUNNER_INPUT_CONTRACT_ID = "rapid-v36-onestep-prefix-terminal-rollout-input-v1"
RUNNER_OUTPUT_CONTRACT_ID = "rapid-v36-onestep-prefix-terminal-rollout-output-v1"
RUNNER_MODE = "rapid-v36-onestep-prefix-terminal-rollout"
SCHEMA_VERSION = 1
RUN_SEED = terminal.RUN_SEED
BELIEF_QUANTILES = terminal.BELIEF_QUANTILES
GENERATIONS = terminal.GENERATIONS
EXPECTED_PARTITION_ROOTS = terminal.EXPECTED_PARTITION_ROOTS
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 1_800
WORKER_THREADS = 20
ONESTEP_DECISION_LIMIT = 4
TEACHER_POLICY_ID = 0x770259415840D80E
TEACHER_POLICY_HASH = "770259415840d80e"
PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
PARENT_MODEL_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
CHANCE_SCHEDULE_ID = terminal.TERMINAL_CHANCE_DOMAIN


class OneStepTerminalReanalysisError(RuntimeError):
    pass


def development_gates(
    *,
    update: Mapping[str, object],
    control: Mapping[str, object],
    audit: Mapping[str, object],
    combined: Mapping[str, object],
    update_kl: float,
    reproducible: bool,
    integrity: bool,
    within_deadline: bool,
    first_progress_within_deadline: bool,
) -> dict[str, object]:
    """Reuse every v34 effect gate; v36 changes only the continuation teacher."""
    return terminal.development_gates(
        update=update,
        control=control,
        audit=audit,
        combined=combined,
        update_kl=update_kl,
        reproducible=reproducible,
        integrity=integrity,
        within_deadline=within_deadline,
        first_progress_within_deadline=first_progress_within_deadline,
    )


def reproducible_view(report: Mapping[str, object]) -> dict[str, object]:
    result = copy.deepcopy(dict(report))
    for field in (
        "repetition",
        "elapsed_seconds",
        "first_progress_seconds",
        "peak_rss_kib",
        "runner_elapsed_seconds",
        "runner_peak_rss_kib",
        "runner_peak_cuda_bytes",
        "progress_events",
    ):
        result.pop(field, None)
    return result
