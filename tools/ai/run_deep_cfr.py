import argparse
import json
import os
import tempfile
from pathlib import Path

from tools.ai.deep_cfr.cell import collect_cell_runtime
from tools.ai.deep_cfr.control import run_controlled_matrix
from tools.ai.deep_cfr.experiment import (
    load_frozen_config,
    load_matrix_summary,
    render_stage4b_report,
    run_stage4b_smoke,
)


ROOT = Path(__file__).resolve().parents[2]


def run_candidate_matrix(run_root, build_dir):
    frozen = load_frozen_config()
    runtime = collect_cell_runtime(ROOT, build_dir)
    return run_controlled_matrix(
        run_root, frozen.config, runtime
    )


def run_smoke(output, build_dir):
    runtime = collect_cell_runtime(ROOT, build_dir)
    return run_stage4b_smoke(output, runtime)


def _read_json(path):
    return json.loads(Path(path).read_text())


def write_report(
    run_root,
    smoke_path,
    calibration_path,
    gates_before_path,
    gates_after_path,
    output,
):
    frozen = load_frozen_config()
    summary = load_matrix_summary(run_root, frozen)
    smoke = _read_json(smoke_path)
    calibration = _read_json(calibration_path)
    gates = {
        "before": _read_json(gates_before_path)["status"],
        "after": _read_json(gates_after_path)["status"],
    }
    report = render_stage4b_report(
        summary, smoke, calibration, gates
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        delete=False,
    ) as temporary:
        temporary.write(report)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)
    return summary


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/deep-cfr/smoke"),
    )
    smoke.add_argument(
        "--build-dir",
        type=Path,
        default=Path("/tmp/seven-wonders-duel-clang"),
    )
    matrix = subparsers.add_parser("matrix")
    matrix.add_argument(
        "--run-root",
        type=Path,
        default=Path("artifacts/deep-cfr/4b-matrix"),
    )
    matrix.add_argument(
        "--build-dir",
        type=Path,
        default=Path("/tmp/seven-wonders-duel-clang"),
    )
    report = subparsers.add_parser("report")
    report.add_argument("--run-root", required=True, type=Path)
    report.add_argument("--smoke", required=True, type=Path)
    report.add_argument("--calibration", required=True, type=Path)
    report.add_argument("--gates-before", required=True, type=Path)
    report.add_argument("--gates-after", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.command == "smoke":
        result = run_smoke(arguments.output, arguments.build_dir)
    elif arguments.command == "matrix":
        result = run_candidate_matrix(
            arguments.run_root, arguments.build_dir
        )
    else:
        result = write_report(
            arguments.run_root,
            arguments.smoke,
            arguments.calibration,
            arguments.gates_before,
            arguments.gates_after,
            arguments.output,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
