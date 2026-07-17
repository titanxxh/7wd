import argparse
import json
import os
import tempfile
from pathlib import Path

from tools.ai.ppo.checkpoint import load_checkpoint, validate_torchscript_parity
from tools.ai.ppo.contract import collect_runtime
from tools.ai.ppo.evaluation import (
    UNIFORM_POLICY_ID,
    policy_id_from_checkpoint,
    run_validation,
)
from tools.ai.ppo.model import INPUT_PREPROCESSING_VERSION
from tools.ai.ppo.rollout import iter_validation_cases
from tools.ai.train_ppo import _load_pyspiel


def _write_json_atomic(value, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as temporary:
        json.dump(value, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)


def run_parity(root, build_dir, checkpoint, output, state_count=10000):
    checkpoint = Path(checkpoint)
    output = Path(output)
    runtime = collect_runtime(root, build_dir)
    learner = load_checkpoint(checkpoint, runtime)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    game = _load_pyspiel(build_dir).load_game("seven_wonders_duel")
    report = validate_torchscript_parity(
        learner.model,
        checkpoint / "policy.ts",
        iter_validation_cases(game, state_count),
        expected_count=state_count,
    )
    report.update(
        {
            "checkpoint_id": manifest["checkpoint_id"],
            "input_preprocessing": INPUT_PREPROCESSING_VERSION,
            "validation_roots": [30000, 30255],
        }
    )
    _write_json_atomic(report, output)
    return report


def run_validation_report(
    root,
    build_dir,
    checkpoint,
    output,
    runner,
    opponent="uniform",
    root_count=256,
):
    checkpoint = Path(checkpoint)
    output = Path(output)
    runtime = collect_runtime(root, build_dir)
    load_checkpoint(checkpoint, runtime)
    candidate_manifest = json.loads((checkpoint / "manifest.json").read_text())
    candidate_id = policy_id_from_checkpoint(candidate_manifest["checkpoint_id"])
    if opponent == "uniform":
        opponent_policy = "uniform"
        opponent_id = UNIFORM_POLICY_ID
        opponent_description = {
            "kind": "uniform_random",
            "policy_id": opponent_id,
        }
    else:
        opponent_checkpoint = Path(opponent)
        load_checkpoint(opponent_checkpoint, runtime)
        opponent_manifest = json.loads(
            (opponent_checkpoint / "manifest.json").read_text()
        )
        opponent_id = policy_id_from_checkpoint(opponent_manifest["checkpoint_id"])
        opponent_policy = opponent_checkpoint / "policy.ts"
        opponent_description = {
            "kind": "checkpoint",
            "checkpoint_id": opponent_manifest["checkpoint_id"],
            "policy_id": opponent_id,
            "policy_sha256": opponent_manifest["files"]["policy.ts"],
            "current_policy_decisions": opponent_manifest[
                "current_policy_decisions"
            ],
        }
    if candidate_id == opponent_id:
        raise ValueError("candidate and opponent policy IDs must differ")
    result = run_validation(
        runner,
        checkpoint / "policy.ts",
        candidate_id,
        opponent_policy,
        opponent_id,
        root_count=root_count,
        expected_scope_registry_sha256=runtime["schemas"][
            "chance_scope_registry_sha256"
        ],
    )
    report = {
        "report_version": 1,
        "evaluation_set": "Validation",
        "candidate": {
            "checkpoint_id": candidate_manifest["checkpoint_id"],
            "policy_id": candidate_id,
            "policy_sha256": candidate_manifest["files"]["policy.ts"],
            "current_policy_decisions": candidate_manifest[
                "current_policy_decisions"
            ],
        },
        "opponent": opponent_description,
        "source": runtime["source"],
        "schemas": runtime["schemas"],
        "gates": runtime["gates"],
        "runner": {
            "sha256": result["runner_sha256"],
            "protocol_version": result["protocol_version"],
            "chance_split_id": result["chance_split_id"],
            "policy_split_id": result["policy_split_id"],
            "chance_scope_registry_sha256": result[
                "chance_scope_registry_sha256"
            ],
            "peak_rss_kb": result["peak_rss_kb"],
        },
        "validation_roots": [result["root_start"], result["root_start"] + root_count - 1],
        "summary": result["summary"],
        "games": result["games"],
    }
    _write_json_atomic(report, output)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("parity", "validation"), default="parity")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-count", default=10000, type=int)
    parser.add_argument("--root-count", default=256, type=int)
    parser.add_argument("--opponent", default="uniform")
    parser.add_argument("--runner", type=Path)
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/seven-wonders-duel-clang")
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if arguments.mode == "validation":
        runner = arguments.runner or arguments.build_dir / "duel_evaluation_runner"
        report = run_validation_report(
            root,
            arguments.build_dir,
            arguments.checkpoint,
            arguments.output,
            runner,
            opponent=arguments.opponent,
            root_count=arguments.root_count,
        )
    else:
        report = run_parity(
            root,
            arguments.build_dir,
            arguments.checkpoint,
            arguments.output,
            arguments.state_count,
        )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
