from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

import torch

from tools.ai.neural_search.model import DenseResMlp, export_torchscript
from tools.ai.neural_search.warmstart import semantic_state_sha256

from .learner import DenseRegularizedPpoLearner
from .contract import frozen_contract


CHECKPOINT_VERSION = 1


class RegularizedCheckpointError(RuntimeError):
    pass


MANIFEST_FIELDS = {
    "checkpoint_version",
    "algorithm_id",
    "arm_id",
    "config",
    "master_seed",
    "device",
    "update",
    "complete_games",
    "current_policy_decisions",
    "history_pool",
    "run_identity",
    "metrics_prefix_sha256",
    "last_rollout_manifest_sha256",
    "model_state_sha256",
    "training_state_sha256",
    "policy_export_sha256",
    "runtime",
    "files",
    "checkpoint_id",
    "manifest_sha256",
}


def _is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_private_directory(path):
    path = Path(path)
    try:
        metadata = path.lstat()
    except OSError as error:
        raise RegularizedCheckpointError(
            f"checkpoint parent is unavailable: {path}"
        ) from error
    if (
        path.is_symlink()
        or not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o700
        or metadata.st_uid != os.getuid()
    ):
        raise RegularizedCheckpointError(
            f"checkpoint directory must be owned mode 0700: {path}"
        )


def _validate_run_identity(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"contract_id", "output_root", "plan_sha256"}
        or value.get("contract_id") != "regularized-pg-run-identity-v1"
        or not isinstance(value.get("output_root"), str)
        or not Path(value["output_root"]).is_absolute()
        or not isinstance(value.get("plan_sha256"), str)
        or len(value["plan_sha256"]) != 64
        or any(
            character not in "0123456789abcdef" for character in value["plan_sha256"]
        )
    ):
        raise RegularizedCheckpointError("checkpoint run identity differs")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _semantic_object_hash(value) -> str:
    digest = hashlib.sha256()

    def append(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            descriptor = json.dumps(
                {
                    "kind": "tensor",
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            digest.update(len(descriptor).to_bytes(8, "little"))
            digest.update(descriptor)
            data = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
        elif isinstance(item, dict):
            digest.update(b"dict" + len(item).to_bytes(8, "little"))
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                append(key)
                append(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"list" if isinstance(item, list) else b"tuple")
            digest.update(len(item).to_bytes(8, "little"))
            for child in item:
                append(child)
        else:
            encoded = json.dumps(
                {"type": type(item).__name__, "value": item},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)

    append(value)
    return digest.hexdigest()


def _checkpoint_identity(manifest) -> str:
    semantic = {
        name: value
        for name, value in manifest.items()
        if name not in {"checkpoint_id", "files", "manifest_sha256"}
    }
    return _canonical_hash(semantic)


def _cpu_state_dict(model):
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def save_regularized_checkpoint(
    learner,
    target,
    *,
    runtime,
    parent_policy_path=None,
    metrics_prefix_sha256,
    last_rollout_manifest,
    run_identity,
):
    _validate_run_identity(run_identity)
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise RegularizedCheckpointError(f"checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    _require_private_directory(target.parent)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    temporary.chmod(0o700)
    try:
        payload = {
            "model": _cpu_state_dict(learner.model),
            "optimizer": learner.optimizer.state_dict(),
            "update_index": learner.update_index,
            "complete_games": learner.complete_games,
            "current_policy_decisions": learner.current_policy_decisions,
            "arm_id": learner.arm["id"],
            "master_seed": learner.master_seed,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "last_rollout_manifest": last_rollout_manifest,
            "run_identity": run_identity,
        }
        training_path = temporary / "training.pt"
        policy_path = temporary / "policy.ts"
        torch.save(payload, training_path)
        training_path.chmod(0o600)
        if learner.update_index == 0:
            if parent_policy_path is None:
                raise RegularizedCheckpointError(
                    "update zero checkpoint requires exact parent policy"
                )
            shutil.copyfile(parent_policy_path, policy_path)
        else:
            export_torchscript(learner.model, policy_path)
        policy_path.chmod(0o600)
        files = {
            "policy.ts": _sha256_file(policy_path),
            "training.pt": _sha256_file(training_path),
        }
        manifest = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "algorithm_id": "regularized_dense_resmlp_ppo",
            "arm_id": learner.arm["id"],
            "config": dict(learner.arm),
            "master_seed": learner.master_seed,
            "device": str(learner.device),
            "update": learner.update_index,
            "complete_games": learner.complete_games,
            "current_policy_decisions": learner.current_policy_decisions,
            "history_pool": {"policies": []},
            "run_identity": run_identity,
            "metrics_prefix_sha256": metrics_prefix_sha256,
            "last_rollout_manifest_sha256": _canonical_hash(last_rollout_manifest),
            "model_state_sha256": semantic_state_sha256(payload["model"]),
            "training_state_sha256": _semantic_object_hash(payload),
            "policy_export_sha256": files["policy.ts"],
            "runtime": runtime,
            "files": files,
        }
        manifest["checkpoint_id"] = _checkpoint_identity(manifest)
        manifest["manifest_sha256"] = _canonical_hash(manifest)
        manifest_path = temporary / "manifest.json"
        descriptor = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as target_file:
            target_file.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, target)
        return manifest
    except Exception as error:
        shutil.rmtree(temporary, ignore_errors=True)
        if isinstance(error, RegularizedCheckpointError):
            raise
        raise RegularizedCheckpointError(
            f"checkpoint save failed atomically: {error}"
        ) from error


def load_regularized_checkpoint(
    checkpoint,
    *,
    runtime,
    device,
    expected_arm_id,
    expected_master_seed,
    expected_metrics_prefix_sha256,
    expected_last_rollout_manifest_sha256,
    expected_run_identity,
):
    _validate_run_identity(expected_run_identity)
    checkpoint = Path(checkpoint)
    _require_private_directory(checkpoint)
    if {path.name for path in checkpoint.iterdir()} != {
        "manifest.json",
        "policy.ts",
        "training.pt",
    }:
        raise RegularizedCheckpointError("checkpoint file inventory differs")
    for path in checkpoint.iterdir():
        metadata = path.lstat()
        if (
            path.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_uid != os.getuid()
        ):
            raise RegularizedCheckpointError("checkpoint file mode or type differs")
    try:
        manifest = json.loads((checkpoint / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RegularizedCheckpointError(
            f"cannot read checkpoint manifest: {error}"
        ) from error
    manifest_sha256 = manifest.pop("manifest_sha256", None)
    if manifest_sha256 != _canonical_hash(manifest):
        raise RegularizedCheckpointError("checkpoint manifest hash mismatch")
    manifest["manifest_sha256"] = manifest_sha256
    if set(manifest) != MANIFEST_FIELDS:
        raise RegularizedCheckpointError("checkpoint manifest fields differ")
    checkpoint_id = manifest.get("checkpoint_id")
    if checkpoint_id != _checkpoint_identity(manifest):
        raise RegularizedCheckpointError("checkpoint semantic identity mismatch")
    if (
        manifest.get("checkpoint_version") != CHECKPOINT_VERSION
        or manifest.get("algorithm_id") != "regularized_dense_resmlp_ppo"
    ):
        raise RegularizedCheckpointError("unsupported checkpoint contract")
    expected_arm = next(
        (
            arm
            for arm in frozen_contract()["arms"]
            if arm["id"] == manifest.get("arm_id")
        ),
        None,
    )
    if (
        expected_arm is None
        or manifest.get("config") != expected_arm
        or manifest.get("history_pool") != {"policies": []}
        or set(manifest.get("files", {})) != {"policy.ts", "training.pt"}
        or manifest.get("policy_export_sha256") != manifest["files"].get("policy.ts")
        or any(
            not _is_sha256(manifest.get(field))
            for field in (
                "checkpoint_id",
                "manifest_sha256",
                "metrics_prefix_sha256",
                "last_rollout_manifest_sha256",
                "model_state_sha256",
                "training_state_sha256",
                "policy_export_sha256",
            )
        )
        or any(not _is_sha256(value) for value in manifest["files"].values())
        or any(
            not isinstance(manifest.get(field), int) or manifest[field] < 0
            for field in (
                "master_seed",
                "update",
                "complete_games",
                "current_policy_decisions",
            )
        )
    ):
        raise RegularizedCheckpointError("checkpoint manifest contract differs")
    if manifest.get("runtime") != runtime:
        raise RegularizedCheckpointError("checkpoint runtime differs")
    if manifest.get("device") != str(torch.device(device)):
        raise RegularizedCheckpointError("checkpoint device differs")
    if (
        manifest.get("arm_id") != expected_arm_id
        or manifest.get("master_seed") != expected_master_seed
        or manifest.get("metrics_prefix_sha256") != expected_metrics_prefix_sha256
        or manifest.get("last_rollout_manifest_sha256")
        != expected_last_rollout_manifest_sha256
        or manifest.get("run_identity") != expected_run_identity
    ):
        raise RegularizedCheckpointError("checkpoint resume identity differs")
    for name, expected in manifest.get("files", {}).items():
        path = checkpoint / name
        if not path.is_file() or path.is_symlink() or _sha256_file(path) != expected:
            raise RegularizedCheckpointError(f"checkpoint file content differs: {name}")
    try:
        payload = torch.load(
            checkpoint / "training.pt", map_location=device, weights_only=False
        )
        scripted = torch.jit.load(str(checkpoint / "policy.ts"), map_location="cpu")
    except Exception as error:
        raise RegularizedCheckpointError(
            f"cannot load checkpoint payload: {error}"
        ) from error
    required = {
        "update_index",
        "complete_games",
        "current_policy_decisions",
        "arm_id",
        "master_seed",
    }
    if any(
        payload.get(name) != manifest.get("update" if name == "update_index" else name)
        for name in required
    ):
        raise RegularizedCheckpointError("checkpoint payload counters differ")
    if semantic_state_sha256(payload["model"]) != manifest["model_state_sha256"]:
        raise RegularizedCheckpointError("checkpoint model state differs")
    if _semantic_object_hash(payload) != manifest["training_state_sha256"]:
        raise RegularizedCheckpointError("checkpoint training state differs")
    if (
        _canonical_hash(payload.get("last_rollout_manifest"))
        != manifest["last_rollout_manifest_sha256"]
    ):
        raise RegularizedCheckpointError("checkpoint rollout manifest differs")
    if payload.get("run_identity") != manifest["run_identity"]:
        raise RegularizedCheckpointError("checkpoint payload run identity differs")
    if semantic_state_sha256(scripted.state_dict()) != manifest["model_state_sha256"]:
        raise RegularizedCheckpointError("checkpoint policy export state differs")
    model = DenseResMlp()
    model.load_state_dict(payload["model"], strict=True)
    learner = DenseRegularizedPpoLearner(
        model,
        arm_id=payload["arm_id"],
        master_seed=payload["master_seed"],
        device=device,
    )
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.update_index = payload["update_index"]
    learner.complete_games = payload["complete_games"]
    learner.current_policy_decisions = payload["current_policy_decisions"]
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if torch.cuda.is_available() and payload["cuda_rng_state"]:
        torch.cuda.set_rng_state_all(
            [value.cpu() for value in payload["cuda_rng_state"]]
        )
    learner.metrics_prefix_sha256 = manifest["metrics_prefix_sha256"]
    learner.last_rollout_manifest = payload["last_rollout_manifest"]
    learner.run_identity = payload["run_identity"]
    learner.checkpoint_id = checkpoint_id
    return learner
