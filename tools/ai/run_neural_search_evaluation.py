#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.rapid import (  # noqa: E402
    RapidError,
    seal_evaluation_report,
    validate_strength_report,
    write_json_once,
)
from tools.ai.ppo.evaluation import (  # noqa: E402
    EvaluationError,
    ROOT_DOMAINS,
    run_validation,
)


EVALUATION_SETS = (
    "rapid-trend",
    "rapid-confirmation",
    "learner-ablation-v1-screen",
    "learner-ablation-v1-confirmation",
    "learner-ablation-v2-screen",
    "learner-ablation-v2-confirmation",
    "learner-replication-v1",
    "learner-recovery-v1-screen",
    "learner-recovery-v1-confirmation",
    "learner-recovery-v2-screen",
    "learner-recovery-v2-confirmation",
    "learner-multigeneration-v1-confirmation",
    "learner-multigeneration-v2-confirmation",
    "learner-multigeneration-replication-v1",
    "learner-success-conditioning-v1-screen",
    "learner-success-conditioning-v1-confirmation",
    "learner-one-step-dagger-v1-screen",
    "learner-one-step-dagger-v1-confirmation",
    "learner-one-step-crossfit-v1-screen",
    "learner-one-step-crossfit-v1-confirmation",
    "learner-one-step-halfstep-v1-screen",
    "learner-one-step-halfstep-v1-confirmation",
    "learner-seat-router-v1-screen",
    "learner-seat-router-v1-confirmation",
    "learner-residual-composition-v1-screen",
    "learner-residual-composition-v1-confirmation",
    "selection",
    "neural-validation",
    "test-v1",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--candidate", required=True)
    result.add_argument("--opponent", required=True)
    result.add_argument("--evaluation-set", choices=EVALUATION_SETS, required=True)
    result.add_argument("--scratch", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--workers", type=int, default=1)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    root_start, root_stop = ROOT_DOMAINS[arguments.evaluation_set]
    root_count = root_stop - root_start
    if arguments.output.exists():
        print("neural-search evaluation output already exists", file=sys.stderr)
        return 1
    last_progress = 0

    def progress(completed: int, total: int, elapsed: float) -> None:
        nonlocal last_progress
        now = time.monotonic_ns()
        if completed == total or now - last_progress >= 30_000_000_000:
            print(
                f"evaluation progress {completed}/{total} roots "
                f"elapsed={elapsed:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            last_progress = now

    try:
        result = run_validation(
            arguments.runner,
            arguments.candidate,
            None,
            arguments.opponent,
            None,
            evaluation_set=arguments.evaluation_set,
            root_start=root_start,
            root_count=root_count,
            root_batch_size=1,
            workers=arguments.workers,
            scratch_dir=arguments.scratch,
            progress=progress,
        )
        report = seal_evaluation_report(result)
        if arguments.evaluation_set.startswith(
            (
                "rapid-",
                "learner-ablation-",
                "learner-replication-",
                "learner-recovery-",
                "learner-multigeneration-",
                "learner-success-conditioning-",
                "learner-one-step-dagger-",
                "learner-one-step-crossfit-",
                "learner-one-step-halfstep-",
            )
        ):
            validate_strength_report(
                report,
                evaluation_set=arguments.evaluation_set,
                root_start=root_start,
                root_count=root_count,
            )
        write_json_once(arguments.output, report)
    except (EvaluationError, OSError, RapidError, RuntimeError, ValueError) as error:
        print(f"neural-search evaluation failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "evaluation_set": arguments.evaluation_set,
                "roots": root_count,
                "games": report["summary"]["game_count"],
                "paired_mean_score": report["summary"]["paired_mean_score"],
                "report_sha256": report["report_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
