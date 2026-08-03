#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.bundle import create_manifest, write_manifest  # noqa: E402
from tools.ai.neural_search.learner import LearnerConfig  # noqa: E402
from tools.ai.neural_search.model import export_torchscript  # noqa: E402
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartConfig,
    initialize_model,
    semantic_state_sha256,
)


IMAGE_ID = "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"


def load_private_manifest(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"bootstrap source manifest is missing: {path}")
    manifest = json.loads(path.read_text())
    claimed = manifest.get("manifest_sha256")
    identity = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if claimed != semantic_sha256(identity):
        raise RuntimeError(f"bootstrap source manifest hash differs: {path}")
    return manifest


def prepare(arguments: argparse.Namespace) -> dict[str, object]:
    output = arguments.output.resolve()
    if output.exists():
        raise RuntimeError(f"bootstrap output already exists: {output}")
    corpus = load_private_manifest(arguments.corpus_manifest)
    split = load_private_manifest(arguments.split_manifest)
    contract: dict[str, object] = {
        "contract_id": "neural-search-bootstrap-policy-v1",
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "runtime_image_id": IMAGE_ID,
        "demonstration_corpus_sha256": corpus["manifest_sha256"],
        "split_manifest_sha256": split["manifest_sha256"],
        "warm_start": asdict(WarmStartConfig()),
        "self_play_learner": asdict(LearnerConfig()),
        "role": "runtime_precision_compile_actor_and_resume_gates_only",
        "strength_evidence_eligible": False,
    }
    contract["manifest_sha256"] = semantic_sha256(contract)
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    bundle_root = building / "bundle"
    bundle_root.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    model = initialize_model()
    model_path = bundle_root / "policy.ts"
    export_torchscript(model, model_path)
    checkpoint_sha256 = semantic_state_sha256(model.state_dict())
    manifest = create_manifest(
        model_path,
        generation=0,
        run_seed=RUN_SEED,
        checkpoint_sha256=checkpoint_sha256,
        training_mix_sha256=contract["manifest_sha256"],
    )
    write_manifest(bundle_root, manifest)
    contract_path = building / "training-contract.json"
    descriptor = os.open(contract_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(contract, indent=2, sort_keys=True))
        target.write("\n")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    return {
        "bundle_sha256": manifest["bundle_sha256"],
        "checkpoint_sha256": checkpoint_sha256,
        "training_mix_sha256": contract["manifest_sha256"],
        "bundle": str(output / "bundle"),
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--corpus-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-train-index-v1/manifest.json"
        ),
    )
    result.add_argument(
        "--split-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1"
            / "demonstration-split-v1/manifest.json"
        ),
    )
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/ai-training/rapid-da-is-exit-v1/bootstrap-policy-v1",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        report = prepare(arguments)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"bootstrap preparation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
