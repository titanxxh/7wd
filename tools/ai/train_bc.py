import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.ai.ppo.checkpoint import (
    _canonical_hash,
    _logical_hash,
    _read_manifest,
    _sha256_file,
    export_torchscript,
)
from tools.ai.ppo.learner import (
    LEARNING_RATE,
    MASTER_SEED,
    MAX_GRADIENT_NORM,
    MINIBATCH_SIZE,
    VALUE_COEFFICIENT,
    minibatch_indices,
)
from tools.ai.ppo.model import (
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
    INPUT_PREPROCESSING_VERSION,
    MaskedPolicy,
    SharedActorCritic,
    masked_distribution,
    preprocess_information_state,
)


POLICY_VALUE_ALGORITHM_ID = "behavior_cloning_policy_value_v1"
POLICY_ONLY_ALGORITHM_ID = "behavior_cloning_policy_only_v1"
CHECKPOINT_VERSION = 1
MAX_EPOCHS = 50
PATIENCE = 5
ROW_KEYS = {
    "action_family",
    "actor",
    "age",
    "decision_index",
    "expert_action_id",
    "game_id",
    "information_state",
    "legal_action_ids",
    "phase",
    "target_return",
    "terminal",
}
TERMINALS = {"civilian", "military", "political", "scientific"}


class BcError(RuntimeError):
    pass


@dataclass(frozen=True)
class CorpusSplit:
    information_states: torch.Tensor
    legal_actions: tuple
    expert_actions: torch.Tensor
    target_returns: torch.Tensor
    game_ids: tuple
    group_ids: tuple
    actors: tuple
    phases: tuple
    ages: tuple
    action_families: tuple
    terminals: tuple

    def __len__(self):
        return self.information_states.shape[0]


def _stream_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _read_corpus_manifest(path, subset):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BcError(f"cannot read corpus manifest: {error}") from error
    stored_hash = manifest.get("manifest_sha256")
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    if stored_hash != _canonical_hash(unhashed):
        raise BcError("corpus manifest hash mismatch")
    if (
        manifest.get("corpus_schema_version") != 1
        or manifest.get("dataset", {}).get("format") != "per-game-jsonl-v1"
        or manifest.get("dataset", {}).get("schema", {}).get("information_state")
        != {"dtype": "int16", "shape": [INFORMATION_STATE_SIZE]}
    ):
        raise BcError("unsupported corpus contract")
    games = manifest["dataset"].get("games", [])
    games_by_id = {game.get("game_id"): game for game in games}
    if len(games_by_id) != len(games):
        raise BcError("corpus game identities are not unique")
    dataset_files = [
        {
            "game_id": game["game_id"],
            "dataset_file": game["dataset_file"],
            "dataset_sha256": game["dataset_sha256"],
        }
        for game in sorted(games, key=lambda value: value["game_id"])
    ]
    if _canonical_hash(dataset_files) != manifest["dataset"].get("dataset_sha256"):
        raise BcError("corpus dataset identity mismatch")
    try:
        selected = manifest["split"]["subsets"][subset]
        train_ids = tuple(selected["game_ids"])
        holdout_ids = tuple(manifest["split"]["bc_holdout"]["game_ids"])
    except KeyError as error:
        raise BcError(f"unknown corpus subset: {subset}") from error
    if (
        not train_ids
        or not holdout_ids
        or len(set(train_ids)) != len(train_ids)
        or len(set(holdout_ids)) != len(holdout_ids)
        or set(train_ids) & set(holdout_ids)
        or not set(train_ids + holdout_ids) <= set(games_by_id)
    ):
        raise BcError("corpus split identities are invalid")
    train_groups = tuple(selected["group_ids"])
    holdout_groups = tuple(manifest["split"]["bc_holdout"]["group_ids"])
    if (
        set(train_groups) & set(holdout_groups)
        or {games_by_id[game_id]["group_id"] for game_id in train_ids}
        != set(train_groups)
        or {games_by_id[game_id]["group_id"] for game_id in holdout_ids}
        != set(holdout_groups)
        or any(games_by_id[game_id]["split"] != "bc_train" for game_id in train_ids)
        or any(
            games_by_id[game_id]["split"] != "bc_holdout"
            for game_id in holdout_ids
        )
    ):
        raise BcError("corpus split groups are invalid")
    contract = {
        "manifest_sha256": stored_hash,
        "dataset_sha256": manifest["dataset"]["dataset_sha256"],
        "split_version": manifest["split"]["version"],
        "subset": subset,
        "alias": f"bc-{subset}",
        "train_game_ids": train_ids,
        "train_group_ids": train_groups,
        "holdout_game_ids": holdout_ids,
        "holdout_group_ids": holdout_groups,
        "train_counts": selected["counts"],
        "holdout_counts": manifest["split"]["bc_holdout"]["counts"],
        "contracts": manifest["contracts"],
    }
    return manifest, games_by_id, contract


def _load_split(root, game_ids, games_by_id, observed_masks):
    sample_count = sum(games_by_id[game_id]["samples"] for game_id in game_ids)
    states = torch.empty(
        (sample_count, INFORMATION_STATE_SIZE), dtype=torch.int16
    )
    legal_actions = []
    expert_actions = torch.empty(sample_count, dtype=torch.int64)
    target_returns = torch.empty(sample_count, dtype=torch.float32)
    metadata = {
        "game_ids": [],
        "group_ids": [],
        "actors": [],
        "phases": [],
        "ages": [],
        "action_families": [],
        "terminals": [],
    }
    root = root.resolve()
    cursor = 0
    for game_id in game_ids:
        game = games_by_id[game_id]
        path = (root / game["dataset_file"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise BcError(f"corpus game file is missing: {game_id}")
        if (
            path.stat().st_size != game["dataset_bytes"]
            or _stream_sha256(path) != game["dataset_sha256"]
        ):
            raise BcError(f"corpus game content hash mismatch: {game_id}")
        rows = 0
        try:
            with path.open("rb") as source:
                for raw in source:
                    row = json.loads(raw)
                    if set(row) != ROW_KEYS:
                        raise BcError("corpus row fields violate the frozen schema")
                    if (
                        row["game_id"] != game_id
                        or not _is_int(row["decision_index"])
                        or row["decision_index"] != rows
                        or row["terminal"] != game["terminal"]
                        or row["terminal"] not in TERMINALS
                        or not _is_int(row["target_return"])
                        or row["target_return"] not in {-1, 0, 1}
                        or not _is_int(row["actor"])
                        or row["actor"] not in {0, 1}
                        or not _is_int(row["phase"])
                        or not _is_int(row["age"])
                        or not 0 <= row["age"] <= 3
                        or not isinstance(row["action_family"], str)
                    ):
                        raise BcError("corpus row metadata is invalid")
                    information_state = row["information_state"]
                    if (
                        not isinstance(information_state, list)
                        or len(information_state) != INFORMATION_STATE_SIZE
                    ):
                        raise BcError("information state violates the int16 tensor contract")
                    try:
                        state = torch.tensor(information_state, dtype=torch.int16)
                    except (RuntimeError, TypeError, ValueError) as error:
                        raise BcError(
                            "information state violates the int16 tensor contract"
                        ) from error
                    legal = tuple(row["legal_action_ids"])
                    action = row["expert_action_id"]
                    if (
                        not legal
                        or any(not _is_int(value) for value in legal)
                        or legal != tuple(sorted(set(legal)))
                        or legal[0] < 0
                        or legal[-1] >= ACTION_COUNT
                        or not _is_int(action)
                        or action not in legal
                    ):
                        raise BcError("expert action or legal mask is invalid")
                    state_digest = hashlib.sha256(state.numpy().tobytes()).digest()
                    previous = observed_masks.setdefault(state_digest, legal)
                    if previous != legal:
                        raise BcError(
                            "same information state has different legal masks"
                        )
                    states[cursor].copy_(state)
                    legal_actions.append(legal)
                    expert_actions[cursor] = action
                    target_returns[cursor] = row["target_return"]
                    metadata["game_ids"].append(game_id)
                    metadata["group_ids"].append(game["group_id"])
                    metadata["actors"].append(row["actor"])
                    metadata["phases"].append(row["phase"])
                    metadata["ages"].append(row["age"])
                    metadata["action_families"].append(row["action_family"])
                    metadata["terminals"].append(row["terminal"])
                    cursor += 1
                    rows += 1
        except (OSError, json.JSONDecodeError) as error:
            raise BcError(f"cannot read corpus game {game_id}: {error}") from error
        if rows != game["samples"]:
            raise BcError(f"corpus game sample count mismatch: {game_id}")
    if cursor != sample_count:
        raise BcError("corpus split sample count mismatch")
    return CorpusSplit(
        information_states=states,
        legal_actions=tuple(legal_actions),
        expert_actions=expert_actions,
        target_returns=target_returns,
        **{key: tuple(value) for key, value in metadata.items()},
    )


def load_corpus(manifest_path, subset):
    manifest_path = Path(manifest_path)
    manifest, games_by_id, contract = _read_corpus_manifest(
        manifest_path, subset
    )
    observed_masks = {}
    train = _load_split(
        manifest_path.parent,
        contract["train_game_ids"],
        games_by_id,
        observed_masks,
    )
    holdout = _load_split(
        manifest_path.parent,
        contract["holdout_game_ids"],
        games_by_id,
        observed_masks,
    )
    if (
        len(train) != contract["train_counts"]["samples"]
        or len(holdout) != contract["holdout_counts"]["samples"]
    ):
        raise BcError("corpus manifest sample counts do not match")
    return train, holdout, contract


def _batch(split, indices):
    selected = torch.tensor(indices, dtype=torch.int64)
    states = split.information_states.index_select(0, selected).to(torch.float32)
    masks = torch.zeros((len(indices), ACTION_COUNT), dtype=torch.bool)
    for row, index in enumerate(indices):
        masks[row, list(split.legal_actions[index])] = True
    return (
        states,
        masks,
        split.expert_actions.index_select(0, selected),
        split.target_returns.index_select(0, selected),
    )


def train_epoch(model, optimizer, split, epoch, policy_only=False):
    if epoch <= 0 or not len(split):
        raise BcError("BC epoch and corpus must be non-empty")
    model_before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    totals = defaultdict(float)
    try:
        model.train()
        for indices in minibatch_indices(
            len(split), MINIBATCH_SIZE, MASTER_SEED + epoch - 1
        ):
            states, masks, actions, returns = _batch(split, indices)
            logits, values = model(states)
            distribution = masked_distribution(logits, masks)
            policy = -distribution.log_probabilities.gather(
                1, actions.unsqueeze(1)
            ).squeeze(1).mean()
            value = torch.square(values - returns).mean()
            total = policy if policy_only else policy + VALUE_COEFFICIENT * value
            if (
                not all(torch.isfinite(item).item() for item in (policy, value, total))
                or distribution.probabilities[~masks].sum().item() != 0.0
            ):
                raise BcError("BC loss or legal-mask contract failed")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if any(
                parameter.grad is not None
                and not torch.all(torch.isfinite(parameter.grad)).item()
                for parameter in model.parameters()
            ):
                raise BcError("BC gradients must remain finite")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), MAX_GRADIENT_NORM
            )
            if not torch.isfinite(gradient_norm).item():
                raise BcError("BC gradient norm must remain finite")
            optimizer.step()
            if any(
                not torch.all(torch.isfinite(parameter)).item()
                for parameter in model.parameters()
            ):
                raise BcError("BC parameters must remain finite")
            weight = len(indices)
            totals["samples"] += weight
            totals["policy"] += float(policy.item()) * weight
            totals["value"] += float(value.item()) * weight
            totals["total"] += float(total.item()) * weight
            totals["steps"] += 1
            totals["max_gradient_norm"] = max(
                totals["max_gradient_norm"], float(gradient_norm.item())
            )
    except Exception as error:
        model.load_state_dict(model_before)
        optimizer.load_state_dict(optimizer_before)
        if isinstance(error, BcError):
            raise
        raise BcError(f"BC epoch failed atomically: {error}") from error
    denominator = totals["samples"]
    return {
        "samples": int(denominator),
        "optimizer_steps": int(totals["steps"]),
        "masked_nll": totals["policy"] / denominator,
        "value_mse": totals["value"] / denominator,
        "loss": totals["total"] / denominator,
        "maximum_gradient_norm_before_clip": totals["max_gradient_norm"],
        "illegal_probability_mass": 0.0,
    }


def _frozen_features(model, split):
    features = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(split), MINIBATCH_SIZE):
            batch = split.information_states[
                offset : offset + MINIBATCH_SIZE
            ].to(torch.float32)
            batch = preprocess_information_state(batch)
            for layer in model.hidden:
                batch = torch.relu(layer(batch))
            features.append(batch)
    return torch.cat(features)


def _value_mse(value_head, features, target_returns):
    squared_error = []
    value_head.eval()
    with torch.inference_mode():
        for offset in range(0, len(features), MINIBATCH_SIZE):
            values = torch.tanh(
                value_head(features[offset : offset + MINIBATCH_SIZE])
            ).squeeze(-1)
            squared_error.extend(
                float(value)
                for value in torch.square(
                    values - target_returns[offset : offset + MINIBATCH_SIZE]
                ).tolist()
            )
    if not squared_error or not all(math.isfinite(value) for value in squared_error):
        raise BcError("BC value-head evaluation failed")
    return math.fsum(squared_error) / len(squared_error)


def _train_value_head_epoch(
    value_head,
    optimizer,
    features,
    target_returns,
    epoch,
):
    if epoch <= 0 or not len(features) or len(features) != len(target_returns):
        raise BcError("BC value-head epoch and corpus must be non-empty")
    model_before = copy.deepcopy(value_head.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    totals = defaultdict(float)
    try:
        value_head.train()
        for indices in minibatch_indices(
            len(features), MINIBATCH_SIZE, MASTER_SEED + epoch - 1
        ):
            selected = torch.tensor(indices, dtype=torch.int64)
            values = torch.tanh(
                value_head(features.index_select(0, selected))
            ).squeeze(-1)
            loss = torch.square(
                values - target_returns.index_select(0, selected)
            ).mean()
            if not torch.isfinite(loss).item():
                raise BcError("BC value-head loss must remain finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(
                parameter.grad is not None
                and not torch.all(torch.isfinite(parameter.grad)).item()
                for parameter in value_head.parameters()
            ):
                raise BcError("BC value-head gradients must remain finite")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                value_head.parameters(), MAX_GRADIENT_NORM
            )
            if not torch.isfinite(gradient_norm).item():
                raise BcError("BC value-head gradient norm must remain finite")
            optimizer.step()
            if any(
                not torch.all(torch.isfinite(parameter)).item()
                for parameter in value_head.parameters()
            ):
                raise BcError("BC value-head parameters must remain finite")
            weight = len(indices)
            totals["samples"] += weight
            totals["loss"] += float(loss.item()) * weight
            totals["steps"] += 1
            totals["max_gradient_norm"] = max(
                totals["max_gradient_norm"], float(gradient_norm.item())
            )
    except Exception as error:
        value_head.load_state_dict(model_before)
        optimizer.load_state_dict(optimizer_before)
        if isinstance(error, BcError):
            raise
        raise BcError(f"BC value-head epoch failed atomically: {error}") from error
    return {
        "samples": int(totals["samples"]),
        "optimizer_steps": int(totals["steps"]),
        "value_mse": totals["loss"] / totals["samples"],
        "maximum_gradient_norm_before_clip": totals["max_gradient_norm"],
    }


def _mean_metric(indices, nll, top1, top3, squared_error):
    return {
        "count": len(indices),
        "masked_nll": math.fsum(nll[index] for index in indices) / len(indices),
        "top1_accuracy": math.fsum(top1[index] for index in indices) / len(indices),
        "top3_accuracy": math.fsum(top3[index] for index in indices) / len(indices),
        "value_mse": math.fsum(squared_error[index] for index in indices)
        / len(indices),
    }


def _group_metrics(keys, nll, top1, top3, squared_error):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[str(key)].append(index)
    return {
        key: _mean_metric(indices, nll, top1, top3, squared_error)
        for key, indices in sorted(groups.items())
    }


def _macro_nll(keys, nll):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(nll[index])
    values = [
        math.fsum(items) / len(items)
        for _, items in sorted(groups.items())
    ]
    return {"count": len(values), "masked_nll": math.fsum(values) / len(values)}


def evaluate(model, split):
    if not len(split):
        raise BcError("BC evaluation corpus must be non-empty")
    nll = []
    top1 = []
    top3 = []
    squared_error = []
    illegal_probability_mass = 0.0
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(split), MINIBATCH_SIZE):
            indices = tuple(range(offset, min(offset + MINIBATCH_SIZE, len(split))))
            states, masks, actions, returns = _batch(split, indices)
            logits, values = model(states)
            distribution = masked_distribution(logits, masks)
            losses = -distribution.log_probabilities.gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)
            predictions = torch.topk(
                distribution.log_probabilities, k=3, dim=1
            ).indices
            nll.extend(float(value) for value in losses.tolist())
            top1.extend(
                float(value)
                for value in predictions[:, 0].eq(actions).tolist()
            )
            top3.extend(
                float(value)
                for value in predictions.eq(actions.unsqueeze(1)).any(dim=1).tolist()
            )
            squared_error.extend(
                float(value)
                for value in torch.square(values - returns).tolist()
            )
            illegal_probability_mass += float(
                distribution.probabilities[~masks].sum().item()
            )
    if illegal_probability_mass != 0.0 or not all(
        math.isfinite(value) for value in nll + squared_error
    ):
        raise BcError("BC evaluation contract failed")
    all_indices = tuple(range(len(split)))
    return {
        "decision_micro": _mean_metric(
            all_indices, nll, top1, top3, squared_error
        ),
        "game_macro": _macro_nll(split.game_ids, nll),
        "pair_group_macro": _macro_nll(split.group_ids, nll),
        "by_seat": _group_metrics(
            split.actors, nll, top1, top3, squared_error
        ),
        "by_phase": _group_metrics(
            split.phases, nll, top1, top3, squared_error
        ),
        "by_age": _group_metrics(split.ages, nll, top1, top3, squared_error),
        "by_action_family": _group_metrics(
            split.action_families, nll, top1, top3, squared_error
        ),
        "by_terminal": _group_metrics(
            split.terminals, nll, top1, top3, squared_error
        ),
        "illegal_probability_mass": illegal_probability_mass,
    }


def _policy_fixture():
    states = torch.zeros((2, INFORMATION_STATE_SIZE), dtype=torch.float32)
    states[1, 0] = 7
    masks = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
    masks[0, [0, 1]] = True
    masks[1, [7, ACTION_COUNT - 1]] = True
    return states, masks


def _zero_value_head(model):
    with torch.no_grad():
        model.value_head.weight.zero_()
        model.value_head.bias.zero_()


def _fresh_value_head_report(model, policy_path):
    states, masks = _policy_fixture()
    scripted = torch.jit.load(str(policy_path), map_location="cpu").eval()
    with torch.inference_mode():
        _, values = scripted(states, masks)
    report = {
        "maximum_absolute_parameter": max(
            float(torch.max(torch.abs(value)).item())
            for value in model.value_head.parameters()
        ),
        "maximum_absolute_torchscript_output": float(
            torch.max(torch.abs(values)).item()
        ),
    }
    if any(value != 0.0 for value in report.values()):
        raise BcError(f"BC fresh value head contract failed: {report}")
    return report


def _policy_parity(model, policy_path):
    states, masks = _policy_fixture()
    eager = MaskedPolicy(copy.deepcopy(model).cpu().eval())
    scripted = torch.jit.load(str(policy_path), map_location="cpu").eval()
    with torch.inference_mode():
        expected_probabilities, expected_values = eager(states, masks)
        actual_probabilities, actual_values = scripted(states, masks)
    report = {
        "state_count": 2,
        "max_probability_error": float(
            torch.max(
                torch.abs(expected_probabilities - actual_probabilities)
            ).item()
        ),
        "max_value_error": float(
            torch.max(torch.abs(expected_values - actual_values)).item()
        ),
        "illegal_probability_mass": float(
            expected_probabilities[~masks].sum().item()
            + actual_probabilities[~masks].sum().item()
        ),
    }
    if (
        report["max_probability_error"] > 1e-6
        or report["max_value_error"] > 1e-6
        or report["illegal_probability_mass"] != 0.0
    ):
        raise BcError(f"BC TorchScript parity failed: {report}")
    return report


def training_config(
    torch_threads,
    weight_decay=0.0,
    policy_only=False,
    fixed_epochs=None,
):
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(weight_decay)
        or weight_decay < 0
    ):
        raise BcError("BC weight decay must be finite and non-negative")
    if not isinstance(policy_only, bool):
        raise BcError("BC policy-only flag must be boolean")
    if policy_only and weight_decay != 0:
        raise BcError("BC policy-only mode does not support weight decay")
    if fixed_epochs is not None and (
        not policy_only
        or not _is_int(fixed_epochs)
        or not 1 <= fixed_epochs <= MAX_EPOCHS
    ):
        raise BcError(
            "BC fixed epochs require policy-only mode and a valid epoch count"
        )
    optimizer = {
        "class": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": MINIBATCH_SIZE,
        "max_gradient_norm": MAX_GRADIENT_NORM,
    }
    if weight_decay != 0:
        optimizer["weight_decay"] = weight_decay
    objective = {
        "policy": "masked_cross_entropy",
        "value": "mean_squared_error",
        "value_coefficient": VALUE_COEFFICIENT,
        "entropy_coefficient": 0.0,
        "sample_weight": "equal_per_decision",
    }
    if policy_only:
        objective["value"] = "not_trained_zeroed_for_fresh_ppo"
        objective["value_coefficient"] = 0.0
    budget = {
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "selection": "lowest_heldout_decision_micro_masked_nll",
        "tie_break": "earliest_epoch",
    }
    if fixed_epochs is not None:
        budget = {
            "max_epochs": fixed_epochs,
            "early_stopping_patience": 0,
            "selection": "fixed_epoch_from_diagnostic",
            "tie_break": "not_applicable",
            "train_only_repeats_before_heldout": 2,
        }
    return {
        "model": {
            "class": "SharedActorCritic",
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "hidden_layers": [256, 256],
            "input_preprocessing": INPUT_PREPROCESSING_VERSION,
        },
        "objective": objective,
        "optimizer": optimizer,
        "budget": budget,
        "random": {
            "master_seed": MASTER_SEED,
            "shuffle": "torch_randperm_seed_plus_epoch_v1",
        },
        "runtime": {
            "device": "cpu",
            "torch_threads": torch_threads,
        },
    }


def _content_hashes(corpus_contract, config, metrics, weights_hash):
    split_contract = {
        key: corpus_contract[key]
        for key in (
            "split_version",
            "subset",
            "train_game_ids",
            "train_group_ids",
            "holdout_game_ids",
            "holdout_group_ids",
        )
    }
    return {
        "dataset": corpus_contract["dataset_sha256"],
        "split": _canonical_hash(split_contract),
        "config": _canonical_hash(config),
        "metrics": _canonical_hash(metrics),
        "weights": weights_hash,
    }


def save_bc_checkpoint(
    model,
    target,
    corpus_contract,
    selected_epoch,
    metrics,
    selection_history,
    torch_threads,
    weight_decay=0.0,
    policy_only=False,
    fixed_epochs=None,
):
    target = Path(target)
    if target.exists():
        raise BcError(f"checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    )
    try:
        weights_path = temporary / "weights.pt"
        policy_path = temporary / "policy.ts"
        torch.save(model.state_dict(), weights_path)
        export_torchscript(model, policy_path)
        parity = _policy_parity(model, policy_path)
        config = training_config(
            torch_threads, weight_decay, policy_only, fixed_epochs
        )
        files = {
            "policy.ts": _sha256_file(policy_path),
            "weights.pt": _sha256_file(weights_path),
        }
        weights_hash = _logical_hash(model.state_dict())
        manifest = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "algorithm_id": (
                POLICY_ONLY_ALGORITHM_ID
                if policy_only
                else POLICY_VALUE_ALGORITHM_ID
            ),
            "dataset": corpus_contract,
            "config": config,
            "selected_epoch": selected_epoch,
            "heldout_metrics": metrics,
            "selection_history": selection_history,
            "torchscript_parity": parity,
            "content_hashes": _content_hashes(
                corpus_contract, config, metrics, weights_hash
            ),
            "files": files,
        }
        if policy_only:
            manifest["fresh_value_head"] = _fresh_value_head_report(
                model, policy_path
            )
        manifest["checkpoint_id"] = _canonical_hash(manifest)
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
        return manifest
    except Exception as error:
        shutil.rmtree(temporary, ignore_errors=True)
        if isinstance(error, BcError):
            raise
        raise BcError(f"BC checkpoint save failed atomically: {error}") from error


def _validate_runtime(manifest, runtime):
    contracts = manifest["dataset"]["contracts"]
    schemas = runtime.get("schemas", {})
    pyspiel = runtime.get("pyspiel", {})
    if (
        schemas.get("schema_version") != contracts.get("schema_version")
        or schemas.get("action_count") != contracts.get("action_count")
        or schemas.get("action_sha256") != contracts.get(
            "action_registry_sha256"
        )
        or pyspiel.get("num_distinct_actions") != ACTION_COUNT
        or pyspiel.get("information_state_tensor_size")
        != INFORMATION_STATE_SIZE
    ):
        raise BcError("BC checkpoint runtime contract mismatch")


def load_bc_checkpoint(checkpoint, runtime=None):
    checkpoint = Path(checkpoint)
    try:
        manifest = _read_manifest(checkpoint)
    except Exception as error:
        raise BcError(f"cannot read BC checkpoint: {error}") from error
    algorithm_id = manifest.get("algorithm_id")
    if (
        manifest.get("checkpoint_version") != CHECKPOINT_VERSION
        or algorithm_id
        not in {POLICY_VALUE_ALGORITHM_ID, POLICY_ONLY_ALGORITHM_ID}
        or manifest.get("config", {}).get("model", {}).get(
            "input_preprocessing"
        )
        != INPUT_PREPROCESSING_VERSION
        or set(manifest.get("files", {})) != {"policy.ts", "weights.pt"}
    ):
        raise BcError("unsupported BC checkpoint contract")
    for name, expected_hash in manifest["files"].items():
        path = checkpoint / name
        if not path.is_file() or _sha256_file(path) != expected_hash:
            raise BcError(f"BC checkpoint file content hash mismatch: {name}")
    try:
        weights = torch.load(
            checkpoint / "weights.pt", map_location="cpu", weights_only=True
        )
        model = SharedActorCritic()
        model.load_state_dict(weights, strict=True)
    except Exception as error:
        raise BcError(f"cannot load BC checkpoint weights: {error}") from error
    try:
        policy_only = algorithm_id == POLICY_ONLY_ALGORITHM_ID
        torch_threads = manifest["config"]["runtime"]["torch_threads"]
        if not _is_int(torch_threads) or not 1 <= torch_threads <= 24:
            raise BcError("BC checkpoint Torch thread contract is invalid")
        weight_decay = manifest["config"]["optimizer"].get("weight_decay", 0.0)
        budget = manifest["config"]["budget"]
        fixed_epochs = (
            budget.get("max_epochs")
            if budget.get("selection") == "fixed_epoch_from_diagnostic"
            else None
        )
        expected_config = training_config(
            torch_threads, weight_decay, policy_only, fixed_epochs
        )
        expected_hashes = _content_hashes(
            manifest["dataset"],
            manifest["config"],
            manifest["heldout_metrics"],
            _logical_hash(weights),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise BcError("BC checkpoint content contract is incomplete") from error
    if (
        manifest["config"] != expected_config
        or manifest.get("content_hashes") != expected_hashes
    ):
        raise BcError("BC checkpoint logical content contract mismatch")
    if policy_only:
        baseline = manifest["heldout_metrics"].get(
            "uniform_policy_baseline", {}
        )
        selected_nll = baseline.get("selected_model_masked_nll")
        baseline_nll = baseline.get("heldout_masked_nll")
        if (
            baseline.get("strictly_better") is not True
            or isinstance(selected_nll, bool)
            or not isinstance(selected_nll, (int, float))
            or not math.isfinite(selected_nll)
            or isinstance(baseline_nll, bool)
            or not isinstance(baseline_nll, (int, float))
            or not math.isfinite(baseline_nll)
            or not selected_nll < baseline_nll
        ):
            raise BcError("BC checkpoint logical content contract mismatch")
        recovery_gate = manifest["heldout_metrics"].get("recovery_gate")
        if fixed_epochs is not None:
            history = manifest.get("selection_history", [])
            if (
                not isinstance(recovery_gate, dict)
                or recovery_gate.get("fixed_epochs") != fixed_epochs
                or recovery_gate.get("train_only_repeats") != 2
                or recovery_gate.get("preheldout_repeat_exact") is not True
                or recovery_gate.get("heldout_content_loads") != 1
                or recovery_gate.get("heldout_loaded_after_weight_lock")
                is not True
                or recovery_gate.get("preheldout_weights_logical_sha256")
                != expected_hashes["weights"]
                or manifest.get("selected_epoch") != fixed_epochs
                or len(history) != fixed_epochs
                or [record.get("epoch") for record in history]
                != list(range(1, fixed_epochs + 1))
                or manifest["heldout_metrics"]
                .get("decision_micro", {})
                .get("count")
                != manifest["dataset"]["holdout_counts"]["samples"]
            ):
                raise BcError("BC recovery checkpoint contract mismatch")
        elif recovery_gate is not None:
            raise BcError("BC checkpoint logical content contract mismatch")
    else:
        baseline = manifest["heldout_metrics"].get(
            "constant_value_baseline", {}
        )
        selected_value_mse = baseline.get("selected_model_value_mse")
        baseline_value_mse = baseline.get("heldout_value_mse")
        if (
            baseline.get("strictly_better") is not True
            or not isinstance(selected_value_mse, (int, float))
            or not isinstance(baseline_value_mse, (int, float))
            or not selected_value_mse < baseline_value_mse
            or "fresh_value_head" in manifest
        ):
            raise BcError("BC checkpoint logical content contract mismatch")
    parity = _policy_parity(model, checkpoint / "policy.ts")
    if parity != manifest.get("torchscript_parity"):
        raise BcError("BC checkpoint TorchScript parity report mismatch")
    if policy_only:
        fresh_value_head = _fresh_value_head_report(
            model, checkpoint / "policy.ts"
        )
        if fresh_value_head != manifest.get("fresh_value_head"):
            raise BcError("BC fresh value head report mismatch")
    if runtime is not None:
        _validate_runtime(manifest, runtime)
    return model.eval(), manifest


def _train_fixed_policy_only(train, fixed_epochs, torch_threads):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)
    random.seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)
    model = SharedActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    for epoch in range(1, fixed_epochs + 1):
        history.append(
            {
                "epoch": epoch,
                "train": train_epoch(
                    model,
                    optimizer,
                    train,
                    epoch,
                    policy_only=True,
                ),
            }
        )
    _zero_value_head(model)
    return model.eval(), history


def _train_policy_then_value_head(train, holdout, torch_threads):
    model, policy_history = _train_fixed_policy_only(train, 2, torch_threads)
    policy_before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("value_head.")
    }
    train_features = _frozen_features(model, train)
    holdout_features = _frozen_features(model, holdout)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.value_head.parameters():
        parameter.requires_grad_(True)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if trainable_parameters != 257:
        raise BcError("BC value-head trainable parameter contract failed")
    optimizer = torch.optim.Adam(model.value_head.parameters(), lr=LEARNING_RATE)
    best_mse = math.inf
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    value_history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = _train_value_head_epoch(
            model.value_head,
            optimizer,
            train_features,
            train.target_returns,
            epoch,
        )
        heldout_mse = _value_mse(
            model.value_head,
            holdout_features,
            holdout.target_returns,
        )
        value_history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "heldout_value_mse": heldout_mse,
            }
        )
        if heldout_mse < best_mse:
            best_mse = heldout_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.value_head.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    model.value_head.load_state_dict(best_state)
    policy_after = {
        name: value
        for name, value in model.state_dict().items()
        if not name.startswith("value_head.")
    }
    policy_weights_unchanged = (
        policy_before.keys() == policy_after.keys()
        and all(
            torch.equal(value, policy_after[name])
            for name, value in policy_before.items()
        )
    )
    if not policy_weights_unchanged:
        raise BcError("BC value-head training changed frozen policy weights")
    selected_metrics = evaluate(model, holdout)
    selected_mse = selected_metrics["decision_micro"]["value_mse"]
    if selected_mse != best_mse:
        raise BcError("BC selected value changed during handoff")
    train_mean_return = math.fsum(train.target_returns.tolist()) / len(train)
    baseline_mse = math.fsum(
        (value - train_mean_return) ** 2
        for value in holdout.target_returns.tolist()
    ) / len(holdout)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    result = {
        "constant_value_baseline": {
            "train_mean_return": train_mean_return,
            "heldout_value_mse": baseline_mse,
        },
        "policy_history": policy_history,
        "policy_weights_logical_sha256": _logical_hash(policy_before),
        "policy_weights_unchanged": True,
        "selected": {
            "epoch": best_epoch,
            "heldout_masked_nll": selected_metrics["decision_micro"]["masked_nll"],
            "heldout_value_mse": selected_mse,
            "illegal_probability_mass": selected_metrics[
                "illegal_probability_mass"
            ],
        },
        "trainable_value_parameters": trainable_parameters,
        "value_head_changed": any(
            torch.count_nonzero(value).item()
            for value in model.value_head.state_dict().values()
        ),
        "value_history": value_history,
        "weights_logical_sha256": _logical_hash(model.state_dict()),
    }
    return model.eval(), result


def run_value_head_probe(
    corpus_manifest,
    subset,
    output,
    torch_threads,
):
    if not 1 <= torch_threads <= 24:
        raise BcError("Torch thread count must be between 1 and 24")
    output = Path(output)
    if output.exists():
        raise BcError(f"report already exists: {output}")
    corpus_manifest = Path(corpus_manifest)
    manifest, _, corpus_contract = _read_corpus_manifest(
        corpus_manifest, subset
    )
    diagnostic_contract = manifest.get("diagnostic_contract", {})
    if (
        diagnostic_contract.get("kind") != "bc_train_only_value_repro"
        or diagnostic_contract.get("source_domain") != "v1_bc_train_only"
        or diagnostic_contract.get("candidate_use") != "forbidden"
    ):
        raise BcError("BC value-head diagnostic corpus contract mismatch")
    train, holdout, loaded_contract = load_corpus(corpus_manifest, subset)
    if loaded_contract != corpus_contract:
        raise BcError("BC value-head corpus contract changed during load")
    first_model, first = _train_policy_then_value_head(
        train, holdout, torch_threads
    )
    second_model, second = _train_policy_then_value_head(
        train, holdout, torch_threads
    )
    repeat_exact = (
        first == second
        and first_model.state_dict().keys() == second_model.state_dict().keys()
        and all(
            torch.equal(first_model.state_dict()[name], value)
            for name, value in second_model.state_dict().items()
        )
    )
    if not repeat_exact:
        raise BcError("BC value-head diagnostic repeat mismatch")
    baseline = first["constant_value_baseline"]
    selected = first["selected"]
    status = (
        "go"
        if first["value_head_changed"]
        and selected["heldout_value_mse"] < baseline["heldout_value_mse"]
        else "no_go"
    )
    report = {
        "candidate_use": "forbidden_diagnostic_only",
        "checkpoint_created": False,
        "config": {
            "early_stopping_patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "master_seed": MASTER_SEED,
            "max_gradient_norm": MAX_GRADIENT_NORM,
            "minibatch_size": MINIBATCH_SIZE,
            "policy_epochs": 2,
            "value_max_epochs": MAX_EPOCHS,
        },
        "constant_value_baseline": baseline,
        "diagnostic_holdout": {
            key: corpus_contract["holdout_counts"][key]
            for key in ("games", "groups", "samples")
        },
        "diagnostic_manifest_sha256": corpus_contract["manifest_sha256"],
        "formal_heldout_samples_read": False,
        "kind": "bc-frozen-policy-value-head-diagnostic",
        "one_step_or_ppo_development_run": False,
        "policy_history": first["policy_history"],
        "policy_weights_logical_sha256": first[
            "policy_weights_logical_sha256"
        ],
        "policy_weights_unchanged": first["policy_weights_unchanged"],
        "repeat_exact": True,
        "selected": selected,
        "source_domain": diagnostic_contract["source_domain"],
        "status": status,
        "train": {
            key: corpus_contract["train_counts"][key]
            for key in ("games", "groups", "samples")
        },
        "trainable_value_parameters": first["trainable_value_parameters"],
        "validation_or_test_run": False,
        "value_head_changed": first["value_head_changed"],
        "value_history": first["value_history"],
        "version": 1,
        "weights_logical_sha256": first["weights_logical_sha256"],
    }
    report["report_sha256"] = _canonical_hash(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(
        output,
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as target:
        target.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "heldout_value_mse": selected["heldout_value_mse"],
                "selected_epoch": selected["epoch"],
                "status": status,
                "train_mean_constant_heldout_mse": baseline[
                    "heldout_value_mse"
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report


def run_fixed_policy_only_recovery(
    corpus_manifest,
    subset,
    output,
    torch_threads,
    fixed_epochs,
):
    if not 1 <= torch_threads <= 24:
        raise BcError("Torch thread count must be between 1 and 24")
    training_config(
        torch_threads,
        policy_only=True,
        fixed_epochs=fixed_epochs,
    )
    output = Path(output)
    if output.exists():
        raise BcError(f"checkpoint already exists: {output}")
    corpus_manifest = Path(corpus_manifest)
    manifest, games_by_id, corpus_contract = _read_corpus_manifest(
        corpus_manifest, subset
    )
    recovery_contract = manifest.get("recovery_contract", {})
    if (
        recovery_contract.get("kind")
        != "policy_only_fixed_epoch_recovery"
        or recovery_contract.get("fixed_epochs") != fixed_epochs
        or recovery_contract.get("heldout_content_policy")
        != "load_once_after_two_exact_train_only_runs"
    ):
        raise BcError("BC recovery corpus contract mismatch")
    observed_masks = {}
    train = _load_split(
        corpus_manifest.parent,
        corpus_contract["train_game_ids"],
        games_by_id,
        observed_masks,
    )
    if len(train) != corpus_contract["train_counts"]["samples"]:
        raise BcError("BC recovery train sample count mismatch")
    first_model, first_history = _train_fixed_policy_only(
        train, fixed_epochs, torch_threads
    )
    second_model, second_history = _train_fixed_policy_only(
        train, fixed_epochs, torch_threads
    )
    first_weights_hash = _logical_hash(first_model.state_dict())
    second_weights_hash = _logical_hash(second_model.state_dict())
    if (
        first_history != second_history
        or first_weights_hash != second_weights_hash
        or first_model.state_dict().keys() != second_model.state_dict().keys()
        or any(
            not torch.equal(first_model.state_dict()[name], value)
            for name, value in second_model.state_dict().items()
        )
    ):
        raise BcError("BC fixed-epoch pre-heldout repeat mismatch")
    del second_model
    holdout = _load_split(
        corpus_manifest.parent,
        corpus_contract["holdout_game_ids"],
        games_by_id,
        observed_masks,
    )
    if len(holdout) != corpus_contract["holdout_counts"]["samples"]:
        raise BcError("BC recovery heldout sample count mismatch")
    heldout_metrics = evaluate(first_model, holdout)
    selected_nll = heldout_metrics["decision_micro"]["masked_nll"]
    uniform_nll = math.fsum(
        math.log(len(actions)) for actions in holdout.legal_actions
    ) / len(holdout)
    heldout_metrics["uniform_policy_baseline"] = {
        "heldout_masked_nll": uniform_nll,
        "selected_model_masked_nll": selected_nll,
        "strictly_better": selected_nll < uniform_nll,
    }
    heldout_metrics["recovery_gate"] = {
        "fixed_epochs": fixed_epochs,
        "train_only_repeats": 2,
        "preheldout_repeat_exact": True,
        "preheldout_history_sha256": _canonical_hash(first_history),
        "preheldout_weights_logical_sha256": first_weights_hash,
        "heldout_content_loads": 1,
        "heldout_loaded_after_weight_lock": True,
    }
    if not selected_nll < uniform_nll:
        raise BcError(
            json.dumps(
                {
                    "alias": corpus_contract["alias"],
                    "heldout_masked_nll": selected_nll,
                    "reason": "selected_policy_not_better_than_uniform_baseline",
                    "selected_epoch": fixed_epochs,
                    "status": "no_go",
                    "uniform_legal_heldout_masked_nll": uniform_nll,
                },
                sort_keys=True,
            )
        )
    checkpoint = save_bc_checkpoint(
        first_model,
        output,
        corpus_contract,
        fixed_epochs,
        heldout_metrics,
        first_history,
        torch_threads,
        policy_only=True,
        fixed_epochs=fixed_epochs,
    )
    result = {
        "alias": corpus_contract["alias"],
        "checkpoint_id": checkpoint["checkpoint_id"],
        "heldout_masked_nll": selected_nll,
        "heldout_value_mse": heldout_metrics["decision_micro"]["value_mse"],
        "objective": "policy_only_fixed_epoch_recovery",
        "selected_epoch": fixed_epochs,
        "uniform_legal_heldout_masked_nll": uniform_nll,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return checkpoint


def run_training(
    corpus_manifest,
    subset,
    output,
    torch_threads,
    weight_decay=0.0,
    policy_only=False,
):
    if not 1 <= torch_threads <= 24:
        raise BcError("Torch thread count must be between 1 and 24")
    training_config(torch_threads, weight_decay, policy_only)
    output = Path(output)
    if output.exists():
        raise BcError(f"checkpoint already exists: {output}")
    train, holdout, corpus_contract = load_corpus(corpus_manifest, subset)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)
    random.seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)
    model = SharedActorCritic()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay
    )
    best_nll = math.inf
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = train_epoch(
            model, optimizer, train, epoch, policy_only=policy_only
        )
        heldout_metrics = evaluate(model, holdout)
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "heldout": {
                "decision_micro": heldout_metrics["decision_micro"],
                "game_macro": heldout_metrics["game_macro"],
                "pair_group_macro": heldout_metrics["pair_group_macro"],
            },
        }
        history.append(record)
        nll = heldout_metrics["decision_micro"]["masked_nll"]
        if nll < best_nll:
            best_nll = nll
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    model.load_state_dict(best_state)
    if policy_only:
        _zero_value_head(model)
    selected_metrics = evaluate(model, holdout)
    selected_nll = selected_metrics["decision_micro"]["masked_nll"]
    model_mse = selected_metrics["decision_micro"]["value_mse"]
    if selected_nll != best_nll:
        raise BcError("BC selected policy changed during handoff")
    if policy_only:
        uniform_nll = math.fsum(
            math.log(len(actions)) for actions in holdout.legal_actions
        ) / len(holdout)
        selected_metrics["uniform_policy_baseline"] = {
            "heldout_masked_nll": uniform_nll,
            "selected_model_masked_nll": selected_nll,
            "strictly_better": selected_nll < uniform_nll,
        }
        if not selected_nll < uniform_nll:
            raise BcError(
                json.dumps(
                    {
                        "alias": corpus_contract["alias"],
                        "heldout_masked_nll": selected_nll,
                        "reason": "selected_policy_not_better_than_uniform_baseline",
                        "selected_epoch": best_epoch,
                        "status": "no_go",
                        "uniform_legal_heldout_masked_nll": uniform_nll,
                    },
                    sort_keys=True,
                )
            )
    else:
        train_mean_return = math.fsum(train.target_returns.tolist()) / len(train)
        baseline_mse = math.fsum(
            (value - train_mean_return) ** 2
            for value in holdout.target_returns.tolist()
        ) / len(holdout)
        selected_metrics["constant_value_baseline"] = {
            "train_mean_return": train_mean_return,
            "heldout_value_mse": baseline_mse,
            "selected_model_value_mse": model_mse,
            "strictly_better": model_mse < baseline_mse,
        }
        if not model_mse < baseline_mse:
            raise BcError(
                json.dumps(
                    {
                        "alias": corpus_contract["alias"],
                        "heldout_masked_nll": best_nll,
                        "heldout_value_mse": model_mse,
                        "reason": "selected_value_not_better_than_constant_baseline",
                        "selected_epoch": best_epoch,
                        "status": "no_go",
                        "train_mean_constant_heldout_mse": baseline_mse,
                    },
                    sort_keys=True,
                )
            )
    manifest = save_bc_checkpoint(
        model,
        output,
        corpus_contract,
        best_epoch,
        selected_metrics,
        history,
        torch_threads,
        weight_decay,
        policy_only,
    )
    result = {
        "alias": corpus_contract["alias"],
        "checkpoint_id": manifest["checkpoint_id"],
        "selected_epoch": best_epoch,
        "heldout_masked_nll": best_nll,
        "heldout_value_mse": model_mse,
    }
    if policy_only:
        result["objective"] = "policy_only"
        result["uniform_legal_heldout_masked_nll"] = uniform_nll
    print(
        json.dumps(result, sort_keys=True),
        flush=True,
    )
    return manifest


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        default=root / "artifacts/bga-canonical/corpus/manifest.json",
    )
    parser.add_argument("--subset", choices=("32", "128", "all"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--torch-threads", type=int, default=min(24, os.cpu_count() or 1)
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--policy-only", action="store_true")
    parser.add_argument("--fixed-epochs", type=int)
    parser.add_argument("--value-head-probe", action="store_true")
    arguments = parser.parse_args()
    try:
        if arguments.value_head_probe:
            if (
                arguments.fixed_epochs is not None
                or arguments.policy_only
                or arguments.weight_decay != 0
            ):
                raise BcError(
                    "BC value-head probe does not accept other training modes"
                )
            run_value_head_probe(
                arguments.corpus_manifest,
                arguments.subset,
                arguments.output,
                arguments.torch_threads,
            )
        elif arguments.fixed_epochs is None:
            run_training(
                arguments.corpus_manifest,
                arguments.subset,
                arguments.output,
                arguments.torch_threads,
                arguments.weight_decay,
                arguments.policy_only,
            )
        else:
            training_config(
                arguments.torch_threads,
                arguments.weight_decay,
                arguments.policy_only,
                arguments.fixed_epochs,
            )
            run_fixed_policy_only_recovery(
                arguments.corpus_manifest,
                arguments.subset,
                arguments.output,
                arguments.torch_threads,
                arguments.fixed_epochs,
            )
    except BcError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
