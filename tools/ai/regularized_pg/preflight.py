from __future__ import annotations

import hashlib
import io
import json
import math
import stat
from pathlib import Path

import numpy as np
import torch

from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.ppo.rollout import Decision, GameTrajectory

from .artifacts import (
    RegularizedArtifactError,
    canonical_bytes,
    canonical_sha256,
    file_sha256,
    seal_payload,
    validate_sealed_payload,
    write_private_bytes_once,
    write_private_json_once,
)
from .checkpoint import load_regularized_checkpoint, save_regularized_checkpoint
from .learner import DenseRegularizedPpoLearner


VALUE_PROBE_DATA = Path("runtime/value-probe.npz")
VALUE_PROBE_MANIFEST = Path("runtime/value-probe-manifest.json")
TERMINAL_IDS = {
    "military": 1,
    "science": 2,
    "political": 3,
    "civilian": 4,
    "draw": 5,
}


class RegularizedPreflightError(RuntimeError):
    pass


def _array_semantic_sha256(arrays) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        descriptor = canonical_bytes(
            {"name": name, "dtype": value.dtype.str, "shape": value.shape}
        )
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        data = value.tobytes(order="C")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def _trajectory_semantic_sha256(trajectories) -> str:
    digest = hashlib.sha256()
    for trajectory in trajectories:
        header = canonical_bytes(
            {
                "task_id": trajectory.task_id,
                "game_id": trajectory.game_id,
                "returns": trajectory.returns,
                "terminal_reason": trajectory.terminal_reason,
                "transcript": trajectory.transcript,
                "chance_count": trajectory.chance_count,
                "player_decision_count": trajectory.player_decision_count,
            }
        )
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        for decision in trajectory.decisions:
            state = decision.information_state.numpy().tobytes()
            metadata = canonical_bytes(
                {
                    "legal_actions": decision.legal_actions,
                    "action": decision.action,
                    "old_log_probability": decision.old_log_probability,
                    "old_value": decision.old_value,
                    "acting_player": decision.acting_player,
                    "phase": decision.phase,
                    "age": decision.age,
                    "policy_id": decision.policy_id,
                    "game_id": decision.game_id,
                    "decision_index": decision.decision_index,
                    "target_return": decision.target_return,
                    "old_legal_log_probabilities": (
                        decision.old_legal_log_probabilities
                    ),
                }
            )
            digest.update(len(state).to_bytes(8, "little"))
            digest.update(state)
            digest.update(len(metadata).to_bytes(8, "little"))
            digest.update(metadata)
    return digest.hexdigest()


def _probe_arrays(trajectories):
    trajectories = tuple(sorted(trajectories, key=lambda item: item.task_id))
    if not trajectories or len({item.task_id for item in trajectories}) != len(
        trajectories
    ):
        raise RegularizedPreflightError("value probe requires unique complete games")
    decisions = tuple(
        decision for trajectory in trajectories for decision in trajectory.decisions
    )
    if not decisions:
        raise RegularizedPreflightError("value probe contains no decisions")
    legal_offsets = [0]
    legal_actions = []
    behavior_logs = []
    game_offsets = [0]
    for trajectory in trajectories:
        if trajectory.terminal_reason not in TERMINAL_IDS:
            raise RegularizedPreflightError("value probe terminal reason differs")
        game_offsets.append(game_offsets[-1] + len(trajectory.decisions))
        for decision in trajectory.decisions:
            legal_actions.extend(decision.legal_actions)
            behavior_logs.extend(decision.old_legal_log_probabilities)
            legal_offsets.append(len(legal_actions))
    arrays = {
        "information_states": np.stack(
            [decision.information_state.numpy() for decision in decisions]
        ).astype("<i2", copy=False),
        "legal_offsets": np.asarray(legal_offsets, dtype="<i8"),
        "legal_actions": np.asarray(legal_actions, dtype="<i4"),
        "behavior_log_probabilities": np.asarray(behavior_logs, dtype="<f8"),
        "selected_actions": np.asarray(
            [decision.action for decision in decisions], dtype="<i4"
        ),
        "selected_old_log_probabilities": np.asarray(
            [decision.old_log_probability for decision in decisions], dtype="<f8"
        ),
        "old_values": np.asarray(
            [decision.old_value for decision in decisions], dtype="<f8"
        ),
        "terminal_returns": np.asarray(
            [decision.target_return for decision in decisions], dtype="<f8"
        ),
        "acting_players": np.asarray(
            [decision.acting_player for decision in decisions], dtype="i1"
        ),
        "phases": np.asarray([decision.phase for decision in decisions], dtype="<i2"),
        "ages": np.asarray([decision.age for decision in decisions], dtype="<i2"),
        "policy_ids": np.asarray(
            [decision.policy_id for decision in decisions], dtype="<u8"
        ),
        "game_ids": np.asarray(
            [decision.game_id for decision in decisions], dtype="<u8"
        ),
        "decision_indices": np.asarray(
            [decision.decision_index for decision in decisions], dtype="<i4"
        ),
        "game_task_ids": np.asarray(
            [trajectory.task_id for trajectory in trajectories], dtype="<u8"
        ),
        "game_decision_offsets": np.asarray(game_offsets, dtype="<i8"),
        "game_returns": np.asarray(
            [trajectory.returns for trajectory in trajectories], dtype="<f8"
        ),
        "terminal_reason_ids": np.asarray(
            [TERMINAL_IDS[trajectory.terminal_reason] for trajectory in trajectories],
            dtype="i1",
        ),
        "chance_counts": np.asarray(
            [trajectory.chance_count for trajectory in trajectories], dtype="<i4"
        ),
        "player_decision_counts": np.asarray(
            [trajectory.player_decision_count for trajectory in trajectories],
            dtype="<i4",
        ),
        "transcript_sha256": np.asarray(
            [
                hashlib.sha256(canonical_bytes(trajectory.transcript)).digest()
                for trajectory in trajectories
            ],
            dtype="V32",
        ),
    }
    return trajectories, decisions, arrays


def write_value_probe(output_root, trajectories):
    output_root = Path(output_root).resolve()
    trajectories, decisions, arrays = _probe_arrays(trajectories)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data_path = write_private_bytes_once(
        output_root, VALUE_PROBE_DATA, buffer.getvalue()
    )
    manifest = seal_payload(
        {
            "contract_id": "regularized-pg-value-probe-v1",
            "schema_version": 1,
            "rng_namespace": "training-diagnostic-v1",
            "complete_games": len(trajectories),
            "decisions": len(decisions),
            "task_ids": [list(trajectory.task_id) for trajectory in trajectories],
            "data_file": VALUE_PROBE_DATA.name,
            "data_sha256": file_sha256(data_path),
            "data_bytes": data_path.stat().st_size,
            "array_semantic_sha256": _array_semantic_sha256(arrays),
            "trajectory_semantic_sha256": _trajectory_semantic_sha256(trajectories),
            "arrays": {
                name: {"dtype": value.dtype.str, "shape": list(value.shape)}
                for name, value in sorted(arrays.items())
            },
        }
    )
    write_private_json_once(output_root, VALUE_PROBE_MANIFEST, manifest)
    return manifest


def validate_value_probe(output_root):
    output_root = Path(output_root).resolve()
    data_path = output_root / VALUE_PROBE_DATA
    manifest_path = output_root / VALUE_PROBE_MANIFEST
    try:
        manifest = validate_sealed_payload(json.loads(manifest_path.read_text()))
        if (
            data_path.is_symlink()
            or not data_path.is_file()
            or stat.S_IMODE(data_path.stat().st_mode) != 0o600
            or file_sha256(data_path) != manifest["data_sha256"]
        ):
            raise RegularizedPreflightError("value probe data hash differs")
        with np.load(data_path, allow_pickle=False) as archive:
            expected_names = set(manifest["arrays"])
            if set(archive.files) != expected_names:
                raise RegularizedPreflightError("value probe array inventory differs")
            arrays = {name: archive[name] for name in archive.files}
    except RegularizedPreflightError:
        raise
    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        RegularizedArtifactError,
    ) as error:
        raise RegularizedPreflightError(
            f"value probe cannot be validated: {error}"
        ) from error
    for name, descriptor in manifest["arrays"].items():
        value = arrays[name]
        if (
            value.dtype.str != descriptor["dtype"]
            or list(value.shape) != descriptor["shape"]
        ):
            raise RegularizedPreflightError("value probe array contract differs")
    if _array_semantic_sha256(arrays) != manifest["array_semantic_sha256"]:
        raise RegularizedPreflightError("value probe semantic hash differs")
    decision_count = manifest["decisions"]
    legal_offsets = arrays["legal_offsets"]
    game_offsets = arrays["game_decision_offsets"]
    if (
        arrays["information_states"].shape != (decision_count, 18134)
        or legal_offsets.shape != (decision_count + 1,)
        or legal_offsets[0] != 0
        or legal_offsets[-1] != len(arrays["legal_actions"])
        or game_offsets[0] != 0
        or game_offsets[-1] != decision_count
        or arrays["game_task_ids"].tolist() != manifest["task_ids"]
    ):
        raise RegularizedPreflightError("value probe offsets or counts differ")
    for index in range(decision_count):
        begin, end = legal_offsets[index : index + 2]
        actions = arrays["legal_actions"][begin:end]
        logs = arrays["behavior_log_probabilities"][begin:end]
        selected = arrays["selected_actions"][index]
        if (
            len(actions) == 0
            or not np.all(actions[1:] > actions[:-1])
            or selected not in actions
            or not np.all(np.isfinite(logs))
            or abs(math.fsum(math.exp(float(value)) for value in logs) - 1.0) > 1.0e-6
        ):
            raise RegularizedPreflightError("value probe legal distribution differs")
        offset = int(np.searchsorted(actions, selected))
        if arrays["selected_old_log_probabilities"][index] != logs[offset]:
            raise RegularizedPreflightError(
                "value probe selected log probability differs"
            )
    return manifest


def _synthetic_trajectory(batch_index):
    decisions = []
    legal_sets = ((0,), (1, 3), (7, 8, 9), (10, 11, 12, 13, 14))
    players = (0, 0, 1, 1)
    actions = (0, 3, 8, 13)
    for index, (legal_actions, player, action) in enumerate(
        zip(legal_sets, players, actions, strict=True)
    ):
        information_state = torch.zeros(18134, dtype=torch.int16)
        information_state[0] = batch_index
        information_state[index + 1] = index + 1
        probability = 1.0 / len(legal_actions)
        old_logs = (math.log(probability),) * len(legal_actions)
        decisions.append(
            Decision(
                information_state=information_state,
                legal_actions=legal_actions,
                action=action,
                old_log_probability=old_logs[legal_actions.index(action)],
                old_value=(-0.15 + 0.1 * index),
                acting_player=player,
                phase=9,
                age=index % 3,
                policy_id=3307946664679518717,
                game_id=batch_index,
                decision_index=index,
                target_return=1.0 if player == 0 else -1.0,
                old_legal_log_probabilities=old_logs,
            )
        )
    return GameTrajectory(
        task_id=(batch_index, 0),
        game_id=batch_index,
        decisions=tuple(decisions),
        returns=(1.0, -1.0),
        terminal_reason="civilian",
        transcript=(),
        chance_count=0,
        player_decision_count=len(decisions),
    )


def _semantic_object_sha256(value) -> str:
    digest = hashlib.sha256()

    def append(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            descriptor = canonical_bytes(
                {
                    "kind": "tensor",
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                }
            )
            digest.update(len(descriptor).to_bytes(8, "little"))
            digest.update(descriptor)
            data = tensor.numpy().tobytes()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                append(key)
                append(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"list" if isinstance(item, list) else b"tuple")
            for child in item:
                append(child)
        else:
            encoded = canonical_bytes({"type": type(item).__name__, "value": item})
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)

    append(value)
    return digest.hexdigest()


def run_deterministic_resume_probe(parent, runtime, working_root, *, device):
    working_root = Path(working_root)
    if device != "cuda:0" or not torch.cuda.is_available():
        raise RegularizedPreflightError("deterministic resume probe requires cuda:0")
    cuda_device = torch.device(device)
    torch.cuda.set_device(cuda_device)
    torch.empty(0, device=cuda_device)
    torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(0x5449444941470001)
    torch.cuda.manual_seed_all(0x5449444941470001)
    uninterrupted = DenseRegularizedPpoLearner(
        parent.model,
        arm_id="K025",
        master_seed=20260714,
        device=device,
    )
    interrupted = DenseRegularizedPpoLearner(
        parent.model,
        arm_id="K025",
        master_seed=20260714,
        device=device,
    )
    run_identity = {
        "contract_id": "regularized-pg-run-identity-v1",
        "output_root": "/regularized-pg-diagnostic",
        "plan_sha256": canonical_sha256(
            {"contract_id": "regularized-pg-deterministic-resume-probe-v1"}
        ),
    }
    empty_prefix = canonical_sha256([])
    update_zero = working_root / "update-zero"
    zero_manifest = save_regularized_checkpoint(
        interrupted,
        update_zero,
        runtime=runtime,
        parent_policy_path=parent.policy_path,
        metrics_prefix_sha256=empty_prefix,
        last_rollout_manifest=[],
        run_identity=run_identity,
    )
    load_regularized_checkpoint(
        update_zero,
        runtime=runtime,
        device=device,
        expected_arm_id="K025",
        expected_master_seed=20260714,
        expected_metrics_prefix_sha256=empty_prefix,
        expected_last_rollout_manifest_sha256=canonical_sha256([]),
        expected_run_identity=run_identity,
    )
    first_batch = (_synthetic_trajectory(1),)
    first_continuous = uninterrupted.update(first_batch)
    first_interrupted = interrupted.update(first_batch)
    if first_continuous != first_interrupted:
        raise RegularizedPreflightError("first deterministic update differs")
    first_manifest = [{"task_id": [1, 0], "synthetic": True}]
    first_prefix = canonical_sha256([first_interrupted])
    update_one = working_root / "update-one"
    save_regularized_checkpoint(
        interrupted,
        update_one,
        runtime=runtime,
        metrics_prefix_sha256=first_prefix,
        last_rollout_manifest=first_manifest,
        run_identity=run_identity,
    )
    restored = load_regularized_checkpoint(
        update_one,
        runtime=runtime,
        device=device,
        expected_arm_id="K025",
        expected_master_seed=20260714,
        expected_metrics_prefix_sha256=first_prefix,
        expected_last_rollout_manifest_sha256=canonical_sha256(first_manifest),
        expected_run_identity=run_identity,
    )
    second_batch = (_synthetic_trajectory(2),)
    continuous_metric = uninterrupted.update(second_batch)
    resumed_metric = restored.update(second_batch)
    continuous_model = semantic_state_sha256(uninterrupted.model.state_dict())
    resumed_model = semantic_state_sha256(restored.model.state_dict())
    continuous_optimizer = _semantic_object_sha256(uninterrupted.optimizer.state_dict())
    resumed_optimizer = _semantic_object_sha256(restored.optimizer.state_dict())
    if (
        continuous_metric != resumed_metric
        or continuous_model != resumed_model
        or continuous_optimizer != resumed_optimizer
    ):
        raise RegularizedPreflightError("continuous and resumed update differ")
    second_manifest = [{"task_id": [2, 0], "synthetic": True}]
    final_prefix = canonical_sha256([first_continuous, continuous_metric])
    continuous_checkpoint = save_regularized_checkpoint(
        uninterrupted,
        working_root / "continuous-final",
        runtime=runtime,
        metrics_prefix_sha256=final_prefix,
        last_rollout_manifest=second_manifest,
        run_identity=run_identity,
    )
    resumed_checkpoint = save_regularized_checkpoint(
        restored,
        working_root / "resumed-final",
        runtime=runtime,
        metrics_prefix_sha256=final_prefix,
        last_rollout_manifest=second_manifest,
        run_identity=run_identity,
    )
    if continuous_checkpoint["checkpoint_id"] != resumed_checkpoint["checkpoint_id"]:
        raise RegularizedPreflightError(
            "continuous and resumed checkpoint identities differ: "
            f"{continuous_checkpoint['checkpoint_id']} "
            f"{resumed_checkpoint['checkpoint_id']}; "
            f"files={continuous_checkpoint['files']} "
            f"{resumed_checkpoint['files']}"
        )
    return {
        "contract_id": "regularized-pg-deterministic-resume-probe-v1",
        "device": device,
        "update_zero_policy_sha256": zero_manifest["files"]["policy.ts"],
        "continuous_model_state_sha256": continuous_model,
        "resumed_model_state_sha256": resumed_model,
        "continuous_optimizer_sha256": continuous_optimizer,
        "resumed_optimizer_sha256": resumed_optimizer,
        "continuous_metric": continuous_metric,
        "resumed_metric": resumed_metric,
        "continuous_checkpoint_id": continuous_checkpoint["checkpoint_id"],
        "resumed_checkpoint_id": resumed_checkpoint["checkpoint_id"],
        "peak_cuda_allocation_bytes": torch.cuda.max_memory_allocated(0),
    }
