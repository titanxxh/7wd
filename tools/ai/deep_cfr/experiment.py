from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile

from tools.ai.deep_cfr.cell import (
    STAGE3_REFERENCES,
    run_duel_cell,
)
from tools.ai.deep_cfr.matrix import MATRIX_FIXTURES
from tools.ai.deep_cfr.solver import (
    DeepCfrConfig,
    SOLVER_SEEDS,
    run_kuhn_smoke,
)


FROZEN_CONFIG_PATH = Path(__file__).with_name("candidate_config.json")
DUEL_SMOKE_CONFIG = DeepCfrConfig(
    iterations=1,
    traversals=2,
    advantage_train_steps=1,
    strategy_train_steps=1,
    advantage_batch_size=None,
    strategy_batch_size=None,
    advantage_capacity=256,
    strategy_capacity=256,
    torch_threads=24,
)


class ExperimentError(RuntimeError):
    pass


@dataclass(frozen=True)
class FrozenConfig:
    path: Path
    config: DeepCfrConfig
    config_sha256: str
    selection_fixture: str
    selection_seed: int


def _canonical_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _config_payload(config):
    return json.loads(json.dumps(asdict(config), allow_nan=False))


def load_frozen_config(path=FROZEN_CONFIG_PATH):
    path = Path(path)
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentError(f"cannot read frozen config: {error}") from error
    if (
        not isinstance(payload, dict)
        or set(payload) != {
            "version",
            "selection",
            "config_sha256",
            "config",
        }
        or payload["version"] != 1
        or payload["selection"]
        != {"fixture": "private_conspiracy", "seed": 11}
        or not isinstance(payload["config"], dict)
        or payload["config_sha256"]
        != _canonical_hash(payload["config"])
    ):
        raise ExperimentError("frozen config contract mismatch")
    values = dict(payload["config"])
    for name in ("advantage_hidden", "strategy_hidden"):
        if not isinstance(values.get(name), list):
            raise ExperimentError("frozen hidden layers are invalid")
        values[name] = tuple(values[name])
    try:
        config = DeepCfrConfig(**values)
    except (TypeError, ValueError) as error:
        raise ExperimentError("frozen Deep CFR config is invalid") from error
    if _config_payload(config) != payload["config"]:
        raise ExperimentError("frozen config is not canonical")
    return FrozenConfig(
        path,
        config,
        payload["config_sha256"],
        payload["selection"]["fixture"],
        payload["selection"]["seed"],
    )


def run_stage4b_smoke(output_root, runtime):
    output_root = Path(output_root)
    if output_root.exists():
        raise ExperimentError(f"smoke output already exists: {output_root}")
    if tuple(sorted(os.sched_getaffinity(0))) != tuple(range(24)):
        raise ExperimentError("smoke requires CPU affinity 0-23")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.tmp-",
            dir=output_root.parent,
        )
    )
    try:
        kuhn = run_kuhn_smoke()
        duel = run_duel_cell(
            "private_conspiracy",
            11,
            DUEL_SMOKE_CONFIG,
            temporary_root / "duel-private-conspiracy-seed-11",
            runtime,
        )
        result = {
            "version": 1,
            "kuhn_median_exploitability": (
                kuhn.median_exploitability
            ),
            "kuhn": [
                {
                    "seed": seed,
                    "exploitability": metrics.exploitability,
                    "nash_conv": metrics.nash_conv,
                }
                for seed, metrics in kuhn.metrics
            ],
            "duel": {
                "fixture": "private_conspiracy",
                "seed": 11,
                "exploitability": duel.metrics["evaluation"][
                    "exploitability"
                ],
                "nash_conv": duel.metrics["evaluation"]["nash_conv"],
                "policy_sha256": duel.manifest["policy_sha256"],
                "algorithm_metrics_sha256": duel.manifest[
                    "algorithm_metrics_sha256"
                ],
                "execution": duel.manifest["execution"],
            },
        }
        (temporary_root / "smoke.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary_root, output_root)
        return result
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def _digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def summarize_matrix_cells(cells, matrix_complete):
    expected = {
        (fixture, seed)
        for fixture in MATRIX_FIXTURES
        for seed in SOLVER_SEEDS
    }
    indexed = {}
    for cell in cells:
        if not isinstance(cell, dict):
            raise ExperimentError("matrix cell evidence is invalid")
        key = (cell.get("fixture"), cell.get("seed"))
        numeric = (
            "exploitability",
            "nash_conv",
            "uniform_exploitability",
            "tabular_mccfr_median_exploitability",
            "active_wall_seconds",
            "paused_wall_seconds",
            "peak_rss_kb",
        )
        if (
            key not in expected
            or key in indexed
            or any(
                isinstance(cell.get(name), bool)
                or not isinstance(cell.get(name), (int, float))
                or not math.isfinite(cell[name])
                or cell[name] < 0
                for name in numeric
            )
            or not _digest(cell.get("policy_sha256"))
            or not _digest(cell.get("algorithm_metrics_sha256"))
            or abs(
                cell["nash_conv"] - 2.0 * cell["exploitability"]
            )
            > 1e-12
        ):
            raise ExperimentError("matrix cell evidence violates the contract")
        reference = STAGE3_REFERENCES[key[0]]
        if (
            abs(
                cell["uniform_exploitability"]
                - reference["uniform_exploitability"]
            )
            > 1e-9
            or abs(
                cell["tabular_mccfr_median_exploitability"]
                - reference["tabular_mccfr_median_exploitability"]
            )
            > 1e-12
        ):
            raise ExperimentError("matrix reference evidence drifted")
        indexed[key] = cell
    execution_complete = bool(matrix_complete) and set(indexed) == expected
    fixtures = {}
    for fixture in MATRIX_FIXTURES:
        fixture_cells = [
            indexed[(fixture, seed)]
            for seed in SOLVER_SEEDS
            if (fixture, seed) in indexed
        ]
        if len(fixture_cells) != len(SOLVER_SEEDS):
            fixtures[fixture] = {"passed": False, "seeds": []}
            continue
        exploitabilities = [
            cell["exploitability"] for cell in fixture_cells
        ]
        median = statistics.median(exploitabilities)
        uniform = STAGE3_REFERENCES[fixture]["uniform_exploitability"]
        passed = median <= 0.05 and median <= uniform * 0.2
        fixtures[fixture] = {
            "passed": passed,
            "median_exploitability": median,
            "uniform_exploitability": uniform,
            "reduction": 1.0 - median / uniform,
            "tabular_mccfr_median_exploitability": STAGE3_REFERENCES[
                fixture
            ]["tabular_mccfr_median_exploitability"],
            "seeds": [
                {
                    "seed": cell["seed"],
                    "exploitability": cell["exploitability"],
                    "nash_conv": cell["nash_conv"],
                    "policy_sha256": cell["policy_sha256"],
                    "algorithm_metrics_sha256": cell[
                        "algorithm_metrics_sha256"
                    ],
                }
                for cell in fixture_cells
            ],
        }
    diagnostic_passed = execution_complete and all(
        fixture["passed"] for fixture in fixtures.values()
    )
    return {
        "execution_status": (
            "complete" if execution_complete else "incomplete"
        ),
        "diagnostic_status": (
            "passed" if diagnostic_passed else "failed"
        ),
        "completed_cells": len(indexed),
        "active_wall_seconds": sum(
            cell["active_wall_seconds"] for cell in indexed.values()
        ),
        "paused_wall_seconds": sum(
            cell["paused_wall_seconds"] for cell in indexed.values()
        ),
        "peak_rss_kb": max(
            (cell["peak_rss_kb"] for cell in indexed.values()),
            default=0,
        ),
        "fixtures": fixtures,
    }


def _read_json(path, name):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentError(f"cannot read {name}: {error}") from error


def load_matrix_summary(root, frozen=None):
    root = Path(root)
    frozen = frozen or load_frozen_config()
    plan = _read_json(root / "plan.json", "matrix plan")
    progress = _read_json(root / "progress.json", "matrix progress")
    expected_schedule = [
        {
            "index": index,
            "fixture": fixture,
            "seed": seed,
            "relative_path": f"cells/{fixture}/seed-{seed}",
        }
        for index, (fixture, seed) in enumerate(
            (fixture, seed)
            for fixture in MATRIX_FIXTURES
            for seed in SOLVER_SEEDS
        )
    ]
    if (
        plan.get("config_sha256") != frozen.config_sha256
        or plan.get("schedule") != expected_schedule
        or progress.get("plan_id") != plan.get("plan_id")
        or not isinstance(progress.get("cells"), dict)
    ):
        raise ExperimentError("matrix plan and progress contract mismatch")
    frozen_payload = _config_payload(frozen.config)
    cells = []
    for scheduled in expected_schedule:
        fixture = scheduled["fixture"]
        seed = scheduled["seed"]
        key = f"{fixture}/seed-{seed}"
        record = progress["cells"].get(key)
        if (
            not isinstance(record, dict)
            or record.get("relative_path")
            != scheduled["relative_path"]
        ):
            raise ExperimentError("matrix progress cell is missing")
        target = root / scheduled["relative_path"]
        manifest = _read_json(
            target / "manifest.json", f"{key} manifest"
        )
        metrics = _read_json(target / "metrics.json", f"{key} metrics")
        metrics_hash = _canonical_hash(metrics)
        if (
            metrics_hash
            != manifest.get("algorithm_metrics_sha256")
            or metrics_hash
            != record.get("algorithm_metrics_sha256")
            or manifest.get("policy_sha256")
            != record.get("policy_sha256")
            or manifest.get("fixture") != fixture
            or manifest.get("seed") != seed
            or manifest.get("config") != frozen_payload
            or manifest.get("execution") != record.get("execution")
        ):
            raise ExperimentError(f"{key} artifact hash mismatch")
        evaluation = metrics.get("evaluation", {})
        references = metrics.get("references", {})
        execution = manifest["execution"]
        cells.append(
            {
                "fixture": fixture,
                "seed": seed,
                "exploitability": evaluation.get("exploitability"),
                "nash_conv": evaluation.get("nash_conv"),
                "uniform_exploitability": references.get(
                    "uniform_exploitability"
                ),
                "tabular_mccfr_median_exploitability": references.get(
                    "tabular_mccfr_median_exploitability"
                ),
                "policy_sha256": manifest["policy_sha256"],
                "algorithm_metrics_sha256": metrics_hash,
                "active_wall_seconds": execution.get(
                    "active_wall_seconds"
                ),
                "paused_wall_seconds": execution.get(
                    "paused_wall_seconds"
                ),
                "peak_rss_kb": execution.get("peak_rss_kb"),
            }
        )
    return summarize_matrix_cells(
        cells, matrix_complete=progress.get("status") == "complete"
    )


def render_stage4b_report(summary, smoke, calibration, gates):
    rows = []
    for fixture in MATRIX_FIXTURES:
        result = summary["fixtures"][fixture]
        if "median_exploitability" not in result:
            rows.append(f"| {fixture} | incomplete | — | — | failed |")
            continue
        rows.append(
            f"| {fixture} | {result['uniform_exploitability']:.12f} | "
            f"{result['median_exploitability']:.12f} | "
            f"{result['reduction']:.4%} | "
            f"{'passed' if result['passed'] else 'failed'} |"
        )
    return "\n".join(
        (
            "# Stage 4B Deep CFR Validation Report",
            "",
            f"- execution_status: {summary['execution_status']}",
            f"- diagnostic_status: {summary['diagnostic_status']}",
            f"- completed_cells: {summary['completed_cells']}/20",
            (
                "- kuhn_median_exploitability: "
                f"{smoke['kuhn_median_exploitability']:.12f}"
            ),
            f"- frozen_config_sha256: {calibration['config_sha256']}",
            f"- gates_before: {gates['before']}",
            f"- gates_after: {gates['after']}",
            "",
            "| Fixture | Uniform | Deep CFR median | Reduction | Status |",
            "| --- | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "本结果只覆盖四个条件根，不代表完整游戏强度提升，也不替代 "
            "OneStepBot 完整游戏基线。",
            "",
        )
    )
