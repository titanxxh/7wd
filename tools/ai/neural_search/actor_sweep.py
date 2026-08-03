from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from .split import RUN_SEED, semantic_sha256


ACTOR_SWEEP_CONTRACT_ID = "neural-search-actor-sweep-v1"
ACTOR_COUNTS = (8, 12, 16)
FORMAL_PROBE_SECONDS = 300.0
KNEE_IMPROVEMENT = 0.05


class ActorSweepError(RuntimeError):
    pass


def select_actor_count(rows: list[dict[str, object]]) -> int:
    if [row["actor_count"] for row in rows] != list(ACTOR_COUNTS):
        raise ActorSweepError("actor sweep rows are not 8/12/16 in order")
    if any(not row.get("stable") or row["games_per_second"] <= 0 for row in rows):
        raise ActorSweepError("actor sweep contains an unstable probe")
    best_index = max(
        range(len(rows)), key=lambda index: (rows[index]["games_per_second"], -index)
    )
    while best_index > 0:
        larger = rows[best_index]["games_per_second"]
        smaller = rows[best_index - 1]["games_per_second"]
        if larger / smaller - 1.0 >= KNEE_IMPROVEMENT:
            break
        best_index -= 1
    return int(rows[best_index]["actor_count"])


def run_actor_sweep(
    *,
    runner: Path,
    bundle_root: Path,
    minimum_probe_seconds: float = FORMAL_PROBE_SECONDS,
    fixed_waves_per_probe: int | None = None,
    progress=None,
) -> dict[str, object]:
    from .selfplay import generate_self_play_generation

    if minimum_probe_seconds <= 0 or (
        fixed_waves_per_probe is not None and fixed_waves_per_probe < 1
    ):
        raise ActorSweepError("actor sweep duration or wave count is invalid")
    rows = []
    with tempfile.TemporaryDirectory(prefix="duel-actor-sweep-") as temporary:
        temporary = Path(temporary)
        for actor_count in ACTOR_COUNTS:
            started = time.monotonic()
            manifests = []
            wave = 0
            while True:
                manifests.append(
                    generate_self_play_generation(
                        runner=runner,
                        bundle_root=bundle_root,
                        output=temporary / f"actors-{actor_count}-wave-{wave:03d}",
                        collection_generation=1,
                        actor_count=actor_count,
                        game_count=actor_count,
                        use_bfloat16=False,
                        progress=(
                            None
                            if progress is None
                            else lambda completed, total, actor_count=actor_count, wave=wave: progress(
                                actor_count, wave, completed, total
                            )
                        ),
                    )
                )
                wave += 1
                elapsed = time.monotonic() - started
                if (
                    fixed_waves_per_probe is not None
                    and wave >= fixed_waves_per_probe
                ) or (
                    fixed_waves_per_probe is None
                    and elapsed >= minimum_probe_seconds
                ):
                    break
            elapsed = time.monotonic() - started
            game_count = actor_count * wave
            decisions = sum(
                manifest["admission"]["decisions"] for manifest in manifests
            )
            inference_requests = sum(
                manifest["execution"]["inference_requests"]
                for manifest in manifests
            )
            inference_batches = sum(
                manifest["execution"]["inference_batches"]
                for manifest in manifests
            )
            rows.append(
                {
                    "actor_count": actor_count,
                    "complete_waves": wave,
                    "games": game_count,
                    "decisions": decisions,
                    "elapsed_seconds": elapsed,
                    "games_per_second": game_count / elapsed,
                    "decisions_per_second": decisions / elapsed,
                    "inference_requests_per_second": inference_requests / elapsed,
                    "mean_batch_size": inference_requests / inference_batches,
                    "maximum_batch_size": max(
                        manifest["execution"]["maximum_observed_batch_size"]
                        for manifest in manifests
                    ),
                    "maximum_wave_queue_wait_p50_ms": max(
                        manifest["execution"]["queue_wait_p50_ms"]
                        for manifest in manifests
                    ),
                    "maximum_wave_queue_wait_p95_ms": max(
                        manifest["execution"]["queue_wait_p95_ms"]
                        for manifest in manifests
                    ),
                    "stable": (
                        all(
                            manifest["admission"]["complete"]
                            and manifest["admission"]["quarantined_games"] == 0
                            and not manifest["execution"]["owner_stopped"]
                            for manifest in manifests
                        )
                    ),
                }
            )
    selected = select_actor_count(rows)
    report: dict[str, object] = {
        "contract_id": ACTOR_SWEEP_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "diagnostic_only": True,
        "actor_counts": list(ACTOR_COUNTS),
        "probe_mode": (
            "fixed-complete-waves-diagnostic"
            if fixed_waves_per_probe is not None
            else "minimum-duration-complete-waves"
        ),
        "minimum_probe_seconds": minimum_probe_seconds,
        "fixed_waves_per_probe": fixed_waves_per_probe,
        "knee_improvement": KNEE_IMPROVEMENT,
        "rows": rows,
        "selected_actor_count": selected,
    }
    report["report_sha256"] = semantic_sha256(report)
    return report


def write_report_once(path: Path, report: dict[str, object]) -> None:
    if path.exists():
        raise ActorSweepError("actor sweep report already exists")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, sort_keys=True))
        target.write("\n")
