import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.ppo.evaluation import run_validation


def _policy_id(value):
    return int(value, 0)


def _write_json_atomic(value, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as temporary:
        json.dump(value, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)


def evaluate_agent(
    runner,
    candidate,
    opponent,
    output,
    candidate_id=None,
    opponent_id=None,
    root_start=30000,
    root_count=256,
    root_batch_size=None,
    progress=None,
):
    result = run_validation(
        runner,
        candidate,
        candidate_id,
        opponent,
        opponent_id,
        root_start=root_start,
        root_count=root_count,
        root_batch_size=root_batch_size,
        progress=progress,
    )
    report = {
        "report_version": 1,
        "evaluation_set": "Validation",
        "candidate": {
            "policy_id": result["candidate_id"],
            "policy_hash": result["candidate_policy_hash"],
            "token": result["candidate_token"],
        },
        "opponent": {
            "policy_id": result["opponent_id"],
            "policy_hash": result["opponent_policy_hash"],
            "token": result["opponent_token"],
        },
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
        "validation_roots": [
            result["root_start"],
            result["root_start"] + result["root_count"] - 1,
        ],
        "summary": result["summary"],
        "games": result["games"],
    }
    _write_json_atomic(report, Path(output))
    return report


def _print_progress(completed, total, elapsed):
    remaining = total - completed
    eta = elapsed * remaining / completed
    print(
        f"progress roots={completed}/{total} games={completed * 2}/{total * 2} "
        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
        file=sys.stderr,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidate-id", type=_policy_id)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--opponent-id", type=_policy_id)
    parser.add_argument("--root-start", default=30000, type=int)
    parser.add_argument("--root-count", default=256, type=int)
    parser.add_argument("--root-batch-size", type=int)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    report = evaluate_agent(
        arguments.runner,
        arguments.candidate,
        arguments.opponent,
        arguments.output,
        candidate_id=arguments.candidate_id,
        opponent_id=arguments.opponent_id,
        root_start=arguments.root_start,
        root_count=arguments.root_count,
        root_batch_size=arguments.root_batch_size,
        progress=(
            _print_progress
            if arguments.root_batch_size is not None
            else None
        ),
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
