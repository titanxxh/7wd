from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

from .bundle import (
    HEURISTIC_LEAF_SEARCH_CONTRACT,
    SEARCH_CONTRACT,
    create_manifest,
    load_bundle,
    write_manifest,
)
from .split import RUN_SEED, semantic_sha256
from .warmstart import semantic_state_sha256


HEURISTIC_LEAF_CONTRACT_ID = "rapid-v14-neural-prior-heuristic-leaf-v1"
HEURISTIC_LEAF_PROFILE_ID = "v6-neural-prior-heuristic-leaf-8192"
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_SOURCE_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_SOURCE_MODEL_FILE_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_SOURCE_MODEL_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_SOURCE_CHECKPOINT_SHA256 = (
    "0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b"
)
EXPECTED_SOURCE_TRAINING_MIX_SHA256 = (
    "453a841b75734cf91e93ad671ef5d27f46a2a49887bf4531e55e31d8e3d3a4d6"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_V6_REPORT_SHA256 = (
    "85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f"
)
EXPECTED_V7_REPORT_SHA256 = (
    "5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "f32e12c370e0161dd596ff3c7a5773d85926cefa48d816806268e5a475365854"
)
EXPECTED_CANDIDATE_POLICY_ID = "17522963830766835229"
SCREEN_EVALUATION_SET = "learner-neural-prior-heuristic-leaf-v1-screen"
SCREEN_ROOT_START = 53_376
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = (
    "learner-neural-prior-heuristic-leaf-v1-confirmation"
)
CONFIRMATION_ROOT_START = 53_504
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


class HeuristicLeafError(RuntimeError):
    pass


def validate_source_bundle(bundle_root: Path) -> dict[str, object]:
    bundle_root = Path(bundle_root).resolve()
    manifest = load_bundle(bundle_root)
    model_path = bundle_root / "policy.ts"
    if (
        manifest.get("bundle_sha256") != EXPECTED_SOURCE_BUNDLE_SHA256
        or manifest.get("model", {}).get("sha256")
        != EXPECTED_SOURCE_MODEL_FILE_SHA256
        or manifest.get("search") != SEARCH_CONTRACT
        or manifest.get("training")
        != {
            "generation": 1,
            "run_seed": RUN_SEED,
            "checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
            "training_mix_sha256": EXPECTED_SOURCE_TRAINING_MIX_SHA256,
        }
        or not model_path.is_file()
        or model_path.is_symlink()
    ):
        raise HeuristicLeafError("Rapid v14 source bundle identity differs")
    module = torch.jit.load(str(model_path), map_location="cpu")
    state = module.state_dict()
    model_state_sha256 = semantic_state_sha256(state)
    value_state = {
        key.removeprefix("value."): value
        for key, value in state.items()
        if key.startswith("value.")
    }
    value_state_sha256 = semantic_state_sha256(value_state)
    if (
        model_state_sha256 != EXPECTED_SOURCE_MODEL_STATE_SHA256
        or value_state_sha256 != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise HeuristicLeafError("Rapid v14 source model state differs")
    return {
        "manifest": manifest,
        "model_path": model_path,
        "model_state_sha256": model_state_sha256,
        "value_state_sha256": value_state_sha256,
    }


def construct_heuristic_leaf_manifest(
    source_bundle: Path,
) -> dict[str, object]:
    source = validate_source_bundle(source_bundle)
    manifest = source["manifest"]
    candidate = create_manifest(
        source["model_path"],
        generation=manifest["training"]["generation"],
        run_seed=manifest["training"]["run_seed"],
        checkpoint_sha256=manifest["training"]["checkpoint_sha256"],
        training_mix_sha256=manifest["training"]["training_mix_sha256"],
        search_contract=HEURISTIC_LEAF_SEARCH_CONTRACT,
    )
    if (
        candidate["bundle_sha256"] != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate["policy_id"] != EXPECTED_CANDIDATE_POLICY_ID
        or candidate["model"]["sha256"]
        != EXPECTED_SOURCE_MODEL_FILE_SHA256
    ):
        raise HeuristicLeafError("Rapid v14 candidate identity differs")
    return candidate


def construction_identity(
    source_bundle: Path, candidate: dict[str, object]
) -> dict[str, object]:
    source = validate_source_bundle(source_bundle)
    if (
        candidate.get("bundle_sha256") != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or candidate.get("model", {}).get("sha256")
        != EXPECTED_SOURCE_MODEL_FILE_SHA256
        or candidate.get("search") != HEURISTIC_LEAF_SEARCH_CONTRACT
    ):
        raise HeuristicLeafError("Rapid v14 construction identity differs")
    return {
        "contract_id": HEURISTIC_LEAF_CONTRACT_ID,
        "profile_id": HEURISTIC_LEAF_PROFILE_ID,
        "source_bundle_sha256": source["manifest"]["bundle_sha256"],
        "source_model_file_sha256": source["manifest"]["model"]["sha256"],
        "source_model_state_sha256": source["model_state_sha256"],
        "source_value_state_sha256": source["value_state_sha256"],
        "source_checkpoint_sha256": source["manifest"]["training"][
            "checkpoint_sha256"
        ],
        "source_training_mix_sha256": source["manifest"]["training"][
            "training_mix_sha256"
        ],
        "search_contract": candidate["search"],
        "candidate_bundle_sha256": candidate["bundle_sha256"],
        "candidate_policy_id": candidate["policy_id"],
        "model_bytes_reused": True,
        "model_reexported": False,
        "model_retrained": False,
    }


def create_derivation_record(
    source_bundle: Path, candidate: dict[str, object]
) -> dict[str, object]:
    record = {
        "contract_id": "rapid-v14-search-derivation-v1",
        "schema_version": 1,
        **construction_identity(source_bundle, candidate),
        "root_domains": {
            SCREEN_EVALUATION_SET: [
                SCREEN_ROOT_START,
                SCREEN_ROOT_START + SCREEN_ROOT_COUNT,
            ],
            CONFIRMATION_EVALUATION_SET: [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        },
    }
    record["record_sha256"] = semantic_sha256(record)
    return record


def publish_heuristic_leaf_bundle(
    *, source_bundle: Path, output: Path
) -> dict[str, object]:
    source_bundle = Path(source_bundle).resolve()
    output = Path(output).resolve()
    candidate = construct_heuristic_leaf_manifest(source_bundle)
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise HeuristicLeafError("Rapid v14 bundle output already exists")
    building.mkdir(parents=True, mode=0o700)
    shutil.copyfile(source_bundle / "policy.ts", building / "policy.ts")
    os.chmod(building / "policy.ts", 0o600)
    write_manifest(building, candidate)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.rename(building, output)
    published = load_bundle(output)
    if published != candidate:
        raise HeuristicLeafError("Rapid v14 published bundle differs")
    return published
