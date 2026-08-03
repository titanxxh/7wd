#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.demonstrations import MappedDemonstrationCorpus  # noqa: E402
from tools.ai.neural_search.generation import (  # noqa: E402
    initial_progress,
    learner_from_warm_start,
    run_generation_updates,
)
from tools.ai.neural_search.learner import (  # noqa: E402
    load_learner_checkpoint,
    save_learner_checkpoint,
)
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayWindow,
    generate_self_play_generation,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    initialize_model,
    semantic_state_sha256,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument(
        "--bundle",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "bootstrap-policy-v1/bundle"
        ),
    )
    result.add_argument(
        "--corpus",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1"
        ),
    )
    result.add_argument("--output", type=Path)
    return result


def write_report_once(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(report, indent=2, sort_keys=True))
        target.write("\n")


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="duel-generation-resume-") as temporary:
            root = Path(temporary)
            self_play_root = root / "self-play"
            self_play_manifest = generate_self_play_generation(
                runner=arguments.runner,
                bundle_root=arguments.bundle,
                output=self_play_root,
                collection_generation=1,
                actor_count=2,
                game_count=2,
                use_bfloat16=False,
            )
            corpus = MappedDemonstrationCorpus(arguments.corpus)
            self_play = MappedSelfPlayWindow([self_play_root], verify_hashes=True)
            split_sha256 = corpus.manifest["source"]["split_manifest_sha256"]
            device = torch.device("cuda")

            continuous_model = initialize_model().to(device)
            continuous = run_generation_updates(
                run_manifest_sha256="0" * 64,
                corpus=corpus,
                self_play=self_play,
                split_manifest_sha256=split_sha256,
                output=root / "continuous",
                device=device,
                progress=initial_progress(1),
                model=continuous_model,
                optimizer=learner_from_warm_start(continuous_model),
                stop_after_update=2,
                checkpoint_every=2,
            )

            resumed_model = initialize_model().to(device)
            first = run_generation_updates(
                run_manifest_sha256="0" * 64,
                corpus=corpus,
                self_play=self_play,
                split_manifest_sha256=split_sha256,
                output=root / "resumed",
                device=device,
                progress=initial_progress(1),
                model=resumed_model,
                optimizer=learner_from_warm_start(resumed_model),
                stop_after_update=1,
                checkpoint_every=1,
            )
            resumed = run_generation_updates(
                run_manifest_sha256="0" * 64,
                corpus=corpus,
                self_play=self_play,
                split_manifest_sha256=split_sha256,
                output=root / "resumed",
                device=device,
                resume_checkpoint=first["checkpoint"],
                stop_after_update=2,
                checkpoint_every=1,
            )

            model_equal = semantic_state_sha256(
                continuous["model"].state_dict()
            ) == semantic_state_sha256(resumed["model"].state_dict())
            optimizer_equal = semantic_state_sha256(
                continuous["optimizer"].state_dict()
            ) == semantic_state_sha256(resumed["optimizer"].state_dict())
            metric_equal = continuous["metrics"][-1] == resumed["metrics"][-1]
            progress_equal = continuous["progress"] == resumed["progress"]

            checkpoint_started = time.monotonic()
            timed_checkpoint = save_learner_checkpoint(
                root / "timing",
                model=resumed["model"],
                optimizer=resumed["optimizer"],
                progress=resumed["progress"],
                training_mix_sha256=resumed["training_mix"]["manifest_sha256"],
            )
            checkpoint_seconds = time.monotonic() - checkpoint_started
            resume_started = time.monotonic()
            load_learner_checkpoint(
                timed_checkpoint,
                device=device,
                expected_training_mix_sha256=resumed["training_mix"][
                    "manifest_sha256"
                ],
            )
            resume_seconds = time.monotonic() - resume_started
            passed = (
                model_equal
                and optimizer_equal
                and metric_equal
                and progress_equal
                and checkpoint_seconds <= 60
                and resume_seconds <= 60
            )
            report = {
                "contract_id": "neural-search-generation-resume-smoke-v1",
                "schema_version": 1,
                "run_seed": RUN_SEED,
                "diagnostic_only": True,
                "games": self_play_manifest["admission"]["games"],
                "decisions": self_play_manifest["admission"]["decisions"],
                "queue_wait_p95_ms": self_play_manifest["execution"][
                    "queue_wait_p95_ms"
                ],
                "continuous_vs_resumed": {
                    "model_state_equal": model_equal,
                    "optimizer_state_equal": optimizer_equal,
                    "final_metric_equal": metric_equal,
                    "progress_equal": progress_equal,
                },
                "checkpoint_seconds": checkpoint_seconds,
                "resume_seconds": resume_seconds,
                "limit_seconds": 60,
                "elapsed_seconds": time.monotonic() - started,
                "passed": passed,
            }
            report["report_sha256"] = semantic_sha256(report)
            if not passed:
                raise RuntimeError(f"generation resume smoke differs: {report!r}")
            if arguments.output is not None:
                write_report_once(arguments.output, report)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"generation resume smoke failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
