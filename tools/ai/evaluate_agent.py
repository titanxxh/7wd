import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.ppo.evaluation import ROOT_DOMAINS, run_validation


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
    evaluation_set="validation",
    workers=1,
    scratch_dir=None,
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
        evaluation_set=evaluation_set,
        workers=workers,
        scratch_dir=scratch_dir,
    )
    report = {
        "report_version": 2,
        "evaluation_set": evaluation_set.capitalize(),
        "candidate": {
            "policy_id": result["candidate_id"],
            "policy_hash": result["candidate_policy_hash"],
            "token": result["candidate_token"],
            "kind": result["candidate_policy_kind"],
            "policy_contract_sha256": result[
                "candidate_policy_contract_sha256"
            ],
            "policy_canonical_bytes": result[
                "candidate_policy_canonical_bytes"
            ],
            "artifact_sha256": result["candidate_artifact_sha256"],
        },
        "opponent": {
            "policy_id": result["opponent_id"],
            "policy_hash": result["opponent_policy_hash"],
            "token": result["opponent_token"],
            "kind": result["opponent_policy_kind"],
            "policy_contract_sha256": result[
                "opponent_policy_contract_sha256"
            ],
            "policy_canonical_bytes": result[
                "opponent_policy_canonical_bytes"
            ],
            "artifact_sha256": result["opponent_artifact_sha256"],
        },
        "runner": {
            "sha256": result["runner_sha256"],
            "manifest_sha256": result["manifest_sha256"],
            "protocol_version": result["protocol_version"],
            "trace_hash_contract": result["trace_hash_contract"],
            "chance_split_id": result["chance_split_id"],
            "policy_split_id": result["policy_split_id"],
            "state_schema_sha256": result["state_schema_sha256"],
            "observation_schema_sha256": result[
                "observation_schema_sha256"
            ],
            "action_registry_sha256": result["action_registry_sha256"],
            "material_sha256": result["material_sha256"],
            "wonder_contract_sha256": result["wonder_contract_sha256"],
            "chance_scope_registry_sha256": result[
                "chance_scope_registry_sha256"
            ],
            "peak_rss_kb": result["peak_rss_kb"],
        },
        "evaluation_roots": [
            result["root_start"],
            result["root_start"] + result["root_count"] - 1,
        ],
        "summary": result["summary"],
        "games": result["games"],
    }
    if evaluation_set == "validation":
        report["validation_roots"] = report["evaluation_roots"]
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
    parser.add_argument(
        "--evaluation-set",
        choices=tuple(ROOT_DOMAINS),
        default="validation",
    )
    parser.add_argument("--root-start", type=int)
    parser.add_argument("--root-count", type=int)
    parser.add_argument("--root-batch-size", default=1, type=int)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    domain_start, domain_stop = ROOT_DOMAINS[arguments.evaluation_set]
    root_start = arguments.root_start
    if root_start is None:
        root_start = domain_start
    root_count = arguments.root_count
    if root_count is None:
        root_count = domain_stop - root_start
    report = evaluate_agent(
        arguments.runner,
        arguments.candidate,
        arguments.opponent,
        arguments.output,
        candidate_id=arguments.candidate_id,
        opponent_id=arguments.opponent_id,
        root_start=root_start,
        root_count=root_count,
        root_batch_size=arguments.root_batch_size,
        progress=_print_progress,
        evaluation_set=arguments.evaluation_set,
        workers=arguments.workers,
        scratch_dir=arguments.scratch_dir,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
