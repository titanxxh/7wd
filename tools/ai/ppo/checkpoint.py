import copy
import hashlib
import json
import os
import random
import shutil
import struct
import tempfile
from pathlib import Path

import torch

from tools.ai.ppo.contract import STREAM_TAGS, ContractError, validate_runtime
from tools.ai.ppo.learner import (
    ENTROPY_COEFFICIENT,
    LEARNING_RATE,
    MAX_GRADIENT_NORM,
    MINIBATCH_SIZE,
    OPTIMIZER_EPOCHS,
    PPO_CLIP,
    VALUE_COEFFICIENT,
    PpoLearner,
)
from tools.ai.ppo.model import (
    ACTION_COUNT,
    INPUT_PREPROCESSING_VERSION,
    MaskedPolicy,
    SharedActorCritic,
)


CHECKPOINT_VERSION = 1


class CheckpointError(RuntimeError):
    pass


def _sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _update_digest(digest, value):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode())
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _update_digest(digest, key)
            _update_digest(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(type(value).__name__.encode() + b"\0")
        for item in value:
            _update_digest(digest, item)
    elif isinstance(value, bool):
        digest.update(b"bool\0" + (b"1" if value else b"0"))
    elif isinstance(value, int):
        digest.update(b"int\0" + str(value).encode() + b"\0")
    elif isinstance(value, float):
        digest.update(b"float\0" + struct.pack(">d", value))
    elif isinstance(value, str):
        encoded = value.encode()
        digest.update(b"str\0" + str(len(encoded)).encode() + b"\0" + encoded)
    elif value is None:
        digest.update(b"none\0")
    else:
        raise CheckpointError(f"cannot hash checkpoint value of type {type(value).__name__}")


def _logical_hash(value):
    digest = hashlib.sha256()
    _update_digest(digest, value)
    return digest.hexdigest()


def _runtime_fingerprint(runtime):
    try:
        validate_runtime(runtime)
    except ContractError as error:
        raise CheckpointError(f"invalid runtime contract: {error}") from error
    fingerprint = copy.deepcopy(runtime)
    fingerprint["pyspiel"].pop("module_path", None)
    fingerprint["dependencies"].pop("installed", None)
    return fingerprint


def _canonical_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def export_torchscript(model, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    policy = MaskedPolicy(copy.deepcopy(model).cpu().eval())
    scripted = torch.jit.script(policy)
    torch.jit.save(scripted, str(output))


def validate_torchscript_parity(
    model, policy_path, cases, expected_count, batch_size=128
):
    if expected_count <= 0 or batch_size <= 0:
        raise CheckpointError("TorchScript parity sizes must be positive")
    eager = MaskedPolicy(copy.deepcopy(model).cpu().eval())
    scripted = torch.jit.load(str(policy_path), map_location="cpu").eval()
    digest = hashlib.sha256()
    batch = []
    state_count = 0
    maximum_probability_error = 0.0
    maximum_value_error = 0.0
    illegal_probability_mass = 0.0
    action_ordering_exact = True

    def compare(items):
        nonlocal maximum_probability_error
        nonlocal maximum_value_error
        nonlocal illegal_probability_mass
        nonlocal action_ordering_exact
        states = torch.stack([item[2] for item in items]).to(torch.float32)
        masks = torch.zeros((len(items), ACTION_COUNT), dtype=torch.bool)
        for row, (_, _, _, legal_actions) in enumerate(items):
            ordered = tuple(sorted(set(legal_actions)))
            action_ordering_exact = action_ordering_exact and ordered == legal_actions
            masks[row, list(legal_actions)] = True
        with torch.inference_mode():
            eager_probabilities, eager_values = eager(states, masks)
            scripted_probabilities, scripted_values = scripted(states, masks)
        maximum_probability_error = max(
            maximum_probability_error,
            float(
                torch.max(
                    torch.abs(eager_probabilities - scripted_probabilities)
                ).item()
            ),
        )
        maximum_value_error = max(
            maximum_value_error,
            float(torch.max(torch.abs(eager_values - scripted_values)).item()),
        )
        illegal_probability_mass += float(
            eager_probabilities[~masks].sum().item()
            + scripted_probabilities[~masks].sum().item()
        )
        action_ordering_exact = action_ordering_exact and (
            eager_probabilities.shape == scripted_probabilities.shape
            and eager_probabilities.shape[1] == ACTION_COUNT
        )

    for case in cases:
        root_seed, decision_index, state, legal_actions = case
        if not 30000 <= root_seed <= 30255 or decision_index < 0:
            raise CheckpointError("TorchScript parity case is outside Validation")
        if state.dtype != torch.int16 or state.shape != (18134,):
            raise CheckpointError("TorchScript parity state violates tensor contract")
        if not legal_actions:
            raise CheckpointError("TorchScript parity case has no legal actions")
        _update_digest(digest, case)
        batch.append(case)
        state_count += 1
        if len(batch) == batch_size:
            compare(batch)
            batch.clear()
    if batch:
        compare(batch)
    if state_count != expected_count:
        raise CheckpointError(
            f"TorchScript parity expected {expected_count} states, got {state_count}"
        )
    report = {
        "state_count": state_count,
        "max_probability_error": maximum_probability_error,
        "max_value_error": maximum_value_error,
        "illegal_probability_mass": illegal_probability_mass,
        "action_ordering_exact": action_ordering_exact,
        "cases_sha256": digest.hexdigest(),
    }
    if (
        maximum_probability_error > 1e-6
        or maximum_value_error > 1e-6
        or illegal_probability_mass != 0.0
        or not action_ordering_exact
    ):
        raise CheckpointError(f"TorchScript parity failed: {report}")
    return report


def _checkpoint_payload(learner, history_pool, rollout_manifest):
    return {
        "model": learner.model.state_dict(),
        "optimizer": learner.optimizer.state_dict(),
        "update_index": learner.update_index,
        "complete_games": learner.complete_games,
        "current_policy_decisions": learner.current_policy_decisions,
        "master_seed": learner.master_seed,
        "torch_threads": learner.torch_threads,
        "parent_bc_checkpoint_id": learner.parent_bc_checkpoint_id,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "history_pool": history_pool,
        "last_rollout": rollout_manifest,
    }


def _manifest(learner, runtime, payload, files):
    manifest = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "algorithm_id": "masked_ppo",
        "update": learner.update_index,
        "complete_games": learner.complete_games,
        "current_policy_decisions": learner.current_policy_decisions,
        "initialization": (
            {
                "kind": "behavior_cloning",
                "parent_checkpoint_id": learner.parent_bc_checkpoint_id,
            }
            if learner.parent_bc_checkpoint_id is not None
            else {"kind": "random"}
        ),
        "config": {
            "hidden_layers": [256, 256],
            "input_preprocessing": INPUT_PREPROCESSING_VERSION,
            "learning_rate": LEARNING_RATE,
            "ppo_clip": PPO_CLIP,
            "value_coefficient": VALUE_COEFFICIENT,
            "entropy_coefficient": ENTROPY_COEFFICIENT,
            "optimizer_epochs": OPTIMIZER_EPOCHS,
            "minibatch_size": MINIBATCH_SIZE,
            "max_gradient_norm": MAX_GRADIENT_NORM,
            "games_per_update": 256,
            "device": "cpu",
            "workers": 1,
            "torch_threads": learner.torch_threads,
        },
        "random_streams": {
            "version": 1,
            "master_seed": learner.master_seed,
            "tags": STREAM_TAGS,
            "derivation": "splitmix64_v1",
        },
        "runtime": _runtime_fingerprint(runtime),
        "history_pool": payload["history_pool"],
        "last_rollout": payload["last_rollout"],
        "logical_hashes": {
            "model": _logical_hash(payload["model"]),
            "optimizer": _logical_hash(payload["optimizer"]),
            "torch_rng": _logical_hash(payload["torch_rng_state"]),
            "python_rng": _logical_hash(payload["python_rng_state"]),
        },
        "files": files,
    }
    manifest["checkpoint_id"] = _canonical_hash(manifest)
    return manifest


def save_checkpoint(
    learner, target, runtime, history_pool=None, rollout_manifest=None
):
    target = Path(target)
    if target.exists():
        raise CheckpointError(f"checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    )
    try:
        if history_pool is None:
            history_pool = {"previous_champion": None, "milestones": []}
        if rollout_manifest is None:
            rollout_manifest = []
        payload = _checkpoint_payload(
            learner, copy.deepcopy(history_pool), copy.deepcopy(rollout_manifest)
        )
        training_path = temporary / "training.pt"
        policy_path = temporary / "policy.ts"
        torch.save(payload, training_path)
        export_torchscript(learner.model, policy_path)
        files = {
            "training.pt": _sha256_file(training_path),
            "policy.ts": _sha256_file(policy_path),
        }
        manifest = _manifest(learner, runtime, payload, files)
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, target)
        return manifest
    except Exception as error:
        shutil.rmtree(temporary, ignore_errors=True)
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError(f"checkpoint save failed atomically: {error}") from error


def _read_manifest(checkpoint):
    try:
        manifest = json.loads((checkpoint / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"cannot read checkpoint manifest: {error}") from error
    checkpoint_id = manifest.pop("checkpoint_id", None)
    if checkpoint_id != _canonical_hash(manifest):
        raise CheckpointError("checkpoint manifest hash mismatch")
    manifest["checkpoint_id"] = checkpoint_id
    return manifest


def load_checkpoint(checkpoint, runtime):
    checkpoint = Path(checkpoint)
    manifest = _read_manifest(checkpoint)
    if manifest.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise CheckpointError("unsupported checkpoint version")
    if manifest.get("config", {}).get("input_preprocessing") != INPUT_PREPROCESSING_VERSION:
        raise CheckpointError("checkpoint input preprocessing contract mismatch")
    for name, expected_hash in manifest.get("files", {}).items():
        path = checkpoint / name
        if not path.is_file() or _sha256_file(path) != expected_hash:
            raise CheckpointError(f"checkpoint file content hash mismatch: {name}")
    if manifest.get("runtime") != _runtime_fingerprint(runtime):
        raise CheckpointError("checkpoint runtime contract mismatch")
    try:
        payload = torch.load(
            checkpoint / "training.pt", map_location="cpu", weights_only=False
        )
        torch.jit.load(str(checkpoint / "policy.ts"), map_location="cpu")
    except Exception as error:
        raise CheckpointError(f"cannot load checkpoint payload: {error}") from error
    logical_hashes = {
        "model": _logical_hash(payload["model"]),
        "optimizer": _logical_hash(payload["optimizer"]),
        "torch_rng": _logical_hash(payload["torch_rng_state"]),
        "python_rng": _logical_hash(payload["python_rng_state"]),
    }
    if logical_hashes != manifest.get("logical_hashes"):
        raise CheckpointError("checkpoint logical content hash mismatch")
    learner = PpoLearner(
        SharedActorCritic(),
        master_seed=payload["master_seed"],
        torch_threads=payload.get("torch_threads", 1),
        parent_bc_checkpoint_id=payload.get("parent_bc_checkpoint_id"),
    )
    learner.model.load_state_dict(payload["model"])
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.update_index = payload["update_index"]
    learner.complete_games = payload["complete_games"]
    learner.current_policy_decisions = payload["current_policy_decisions"]
    empty_pool = {"previous_champion": None, "milestones": []}
    payload_pool = payload.get("history_pool", empty_pool)
    manifest_pool = manifest.get("history_pool", empty_pool)
    payload_rollout = payload.get("last_rollout", [])
    manifest_rollout = manifest.get("last_rollout", [])
    if payload_pool != manifest_pool:
        raise CheckpointError("checkpoint history pool does not match manifest")
    if payload_rollout != manifest_rollout:
        raise CheckpointError("checkpoint rollout manifest does not match")
    learner.history_pool_manifest = payload_pool
    learner.last_rollout_manifest = payload_rollout
    expected_initialization = (
        {
            "kind": "behavior_cloning",
            "parent_checkpoint_id": learner.parent_bc_checkpoint_id,
        }
        if learner.parent_bc_checkpoint_id is not None
        else {"kind": "random"}
    )
    if manifest.get("initialization", {"kind": "random"}) != expected_initialization:
        raise CheckpointError("checkpoint initialization does not match payload")
    torch.set_rng_state(payload["torch_rng_state"])
    random.setstate(payload["python_rng_state"])
    if (
        learner.update_index != manifest["update"]
        or learner.complete_games != manifest["complete_games"]
        or learner.current_policy_decisions != manifest["current_policy_decisions"]
    ):
        raise CheckpointError("checkpoint counters do not match manifest")
    return learner
