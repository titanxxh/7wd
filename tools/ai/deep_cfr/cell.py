import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import resource
import shutil
import tempfile
import time
from pathlib import Path

import pyspiel
import torch

from tools.ai.deep_cfr.solver import (
    STREAM_TAGS,
    DeepCfrConfig,
    DeepCfrError,
    DeepCfrSolver,
    SOLVER_SEEDS,
    validate_policy_mapping,
)
from tools.ai.ppo.contract import (
    ContractError,
    _source_bundle_hash,
    collect_runtime,
    validate_runtime,
)


CELL_VERSION = 1
POLICY_BATCH_SIZE = 128
STAGE3_REFERENCES = {
    "age_three_hidden_building": {
        "uniform_exploitability": 0.575000000000,
        "tabular_mccfr_median_exploitability": 0.000017679245,
        "tabular_cfr_value": 0.999999143880,
    },
    "private_conspiracy": {
        "uniform_exploitability": 0.254184704185,
        "tabular_mccfr_median_exploitability": 0.000000000003,
        "tabular_cfr_value": 0.999998494565,
    },
    "pantheon_private_selection": {
        "uniform_exploitability": 0.592208194906,
        "tabular_mccfr_median_exploitability": 0.000000000091,
        "tabular_cfr_value": 0.999994077918,
    },
    "agora_senate_endgame": {
        "uniform_exploitability": 0.555555555556,
        "tabular_mccfr_median_exploitability": 0.000001952322,
        "tabular_cfr_value": -0.999994444444,
    },
}
MODEL_FILES = (
    "advantage-player-0.pt",
    "advantage-player-1.pt",
    "strategy.pt",
)


class CellError(RuntimeError):
    pass


@dataclass(frozen=True)
class CellArtifact:
    path: Path
    manifest: dict
    metrics: dict
    policy: dict


def _canonical_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _json_bytes(value):
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_fingerprint(runtime):
    try:
        validate_runtime(runtime)
    except ContractError as error:
        raise CellError(f"invalid runtime contract: {error}") from error
    fingerprint = copy.deepcopy(runtime)
    fingerprint["pyspiel"].pop("module_path", None)
    fingerprint["dependencies"].pop("installed", None)
    return fingerprint


def collect_cell_runtime(root, build_dir):
    root = Path(root).resolve()
    runtime = collect_runtime(root, build_dir)
    runtime["source"]["engine_source_sha256"] = _source_bundle_hash(
        root,
        (
            "CMakeLists.txt",
            "cpp/cmake/*.cmake",
            "cpp/game/*.cc",
            "cpp/game/*.h",
            "cpp/generated/*",
            "cpp/testing/duel_fixture_builder.cc",
            "cpp/testing/duel_fixture_builder.h",
            "cpp/testing/duel_subgame.cc",
            "cpp/testing/duel_subgame.h",
            "cpp/testing/duel_subgame_fixtures.cc",
            "cpp/testing/duel_subgame_fixtures.h",
        ),
    )
    runtime["source"]["training_source_sha256"] = _source_bundle_hash(
        root,
        (
            "requirements-ai.lock",
            "tools/ai/deep_cfr/*.py",
            "tools/ai/deep_cfr/*.json",
            "tools/ai/run_deep_cfr.py",
            "docs/specs/ai-training/2026-07-14-04-deep-cfr-single-machine-training.md",
        ),
    )
    validate_runtime(runtime)
    return runtime


def _load_game(fixture):
    if fixture not in STAGE3_REFERENCES:
        raise CellError(f"unknown Duel subgame fixture: {fixture}")
    game = pyspiel.load_game(
        "seven_wonders_duel_subgame", {"fixture": fixture}
    )
    if (
        game.get_type().short_name != "seven_wonders_duel_subgame"
        or game.get_parameters() != {"fixture": fixture}
    ):
        raise CellError("Duel subgame factory returned the wrong game")
    return game


def _config_payload(config):
    return json.loads(json.dumps(asdict(config), allow_nan=False))


def _policy_payload(mapping):
    return {
        "version": 1,
        "entries": [
            {
                "information_state": key,
                "actions": [
                    [int(action), float(probability)]
                    for action, probability in actions
                ],
            }
            for key, actions in sorted(mapping.items())
        ],
    }


def _policy_mapping(policy):
    if not isinstance(policy, dict) or policy.get("version") != 1:
        raise CellError("cell policy version is invalid")
    entries = policy.get("entries")
    if not isinstance(entries, list) or not entries:
        raise CellError("cell policy is empty")
    mapping = {}
    previous = None
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "information_state",
            "actions",
        }:
            raise CellError("cell policy entry is invalid")
        key = entry["information_state"]
        actions = entry["actions"]
        if (
            not isinstance(key, str)
            or key in mapping
            or (previous is not None and key <= previous)
            or not isinstance(actions, list)
            or not actions
        ):
            raise CellError("cell policy ordering is invalid")
        parsed = []
        for action in actions:
            if (
                not isinstance(action, list)
                or len(action) != 2
                or isinstance(action[0], bool)
                or not isinstance(action[0], int)
                or isinstance(action[1], bool)
                or not isinstance(action[1], (int, float))
            ):
                raise CellError("cell policy action is invalid")
            parsed.append((action[0], float(action[1])))
        mapping[key] = parsed
        previous = key
    return mapping


def _policy_diagnostics(mapping):
    entropies = []
    maximum_error = 0.0
    for actions in mapping.values():
        probabilities = [probability for _, probability in actions]
        maximum_error = max(
            maximum_error, abs(sum(probabilities) - 1.0)
        )
        entropies.append(
            -sum(
                probability * math.log(probability)
                for probability in probabilities
                if probability > 0.0
            )
        )
    return {
        "information_sets": len(mapping),
        "mean_entropy": sum(entropies) / len(entropies),
        "max_probability_error": maximum_error,
        "illegal_probability_mass": 0.0,
    }


def _save_state_dict(state_dict, path):
    torch.save(state_dict, path)


def _validate_state_dict(path):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CellError(f"cannot load model state: {path.name}") from error
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(value, torch.Tensor)
            and torch.all(torch.isfinite(value))
            for value in state.values()
        )
    ):
        raise CellError(f"model state is invalid: {path.name}")


def _commit_cell(
    target,
    solver,
    fixture,
    seed,
    config,
    runtime,
    metrics,
    policy,
    started_at,
    paused_at_start,
    pause_reader,
):
    target = Path(target)
    if target.exists():
        raise CellError(f"cell already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    )
    try:
        _save_state_dict(
            solver.advantage_networks[0].state_dict(),
            temporary / MODEL_FILES[0],
        )
        _save_state_dict(
            solver.advantage_networks[1].state_dict(),
            temporary / MODEL_FILES[1],
        )
        _save_state_dict(
            solver.strategy_network.state_dict(),
            temporary / MODEL_FILES[2],
        )
        (temporary / "metrics.json").write_bytes(_json_bytes(metrics))
        (temporary / "policy.json").write_bytes(_json_bytes(policy))
        files = {
            name: _sha256_file(temporary / name)
            for name in (*MODEL_FILES, "metrics.json", "policy.json")
        }
        paused = (
            float(pause_reader()) - paused_at_start
            if pause_reader is not None
            else 0.0
        )
        elapsed = time.monotonic() - started_at
        if (
            not math.isfinite(paused)
            or paused < 0.0
            or paused > elapsed
        ):
            raise CellError("cell paused wall time is invalid")
        active = elapsed - paused
        traversals = metrics["training"]["completed_traversals"]
        nodes = metrics["training"]["visited_nodes"]
        execution = {
            "elapsed_wall_seconds": elapsed,
            "paused_wall_seconds": paused,
            "active_wall_seconds": active,
            "completed_traversals": traversals,
            "visited_nodes": nodes,
            "completed_traversals_per_second": traversals / active,
            "visited_nodes_per_second": nodes / active,
            "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "torch_threads": config.torch_threads,
        }
        manifest = {
            "cell_version": CELL_VERSION,
            "algorithm_id": "deep_cfr",
            "fixture": fixture,
            "seed": seed,
            "config": _config_payload(config),
            "random_streams": {
                "version": 1,
                "derivation": "splitmix64_v1",
                "tags": STREAM_TAGS,
            },
            "runtime": runtime_fingerprint(runtime),
            "policy_sha256": _canonical_hash(policy),
            "algorithm_metrics_sha256": _canonical_hash(metrics),
            "execution": execution,
            "files": files,
        }
        manifest["cell_id"] = _canonical_hash(manifest)
        (temporary / "manifest.json").write_bytes(_json_bytes(manifest))
        os.replace(temporary, target)
        return CellArtifact(target, manifest, metrics, policy)
    except Exception as error:
        shutil.rmtree(temporary, ignore_errors=True)
        if isinstance(error, CellError):
            raise
        raise CellError(f"cell save failed atomically: {error}") from error


def run_duel_cell(
    fixture,
    seed,
    config,
    target,
    runtime,
    pause_reader=None,
):
    if not isinstance(config, DeepCfrConfig):
        raise CellError("cell requires a DeepCfrConfig")
    if isinstance(seed, bool) or seed not in SOLVER_SEEDS:
        raise CellError(f"unregistered solver seed: {seed}")
    target = Path(target)
    if target.exists():
        raise CellError(f"cell already exists: {target}")
    runtime_fingerprint(runtime)
    started_at = time.monotonic()
    paused_at_start = (
        float(pause_reader()) if pause_reader is not None else 0.0
    )
    if not math.isfinite(paused_at_start) or paused_at_start < 0.0:
        raise CellError("cell pause clock is invalid")
    game = _load_game(fixture)
    try:
        solver = DeepCfrSolver(game, config, seed).solve()
    except DeepCfrError as error:
        raise CellError(f"cell training failed: {error}") from error
    mapping = solver.policy_mapping(batch_size=POLICY_BATCH_SIZE)
    policy = _policy_payload(mapping)
    exact = solver.exact_metrics(mapping)
    if abs(exact.nash_conv - 2.0 * exact.exploitability) > 1e-12:
        raise CellError("native exact evaluation violates the zero-sum contract")
    uniform_policy = pyspiel.UniformRandomPolicy(game)
    uniform_exploitability = pyspiel.exploitability(game, uniform_policy)
    uniform_nash_conv = pyspiel.nash_conv(game, uniform_policy)
    reference = STAGE3_REFERENCES[fixture]
    if (
        abs(
            uniform_exploitability
            - reference["uniform_exploitability"]
        )
        > 1e-9
        or abs(uniform_nash_conv - 2.0 * uniform_exploitability) > 1e-12
    ):
        raise CellError("native uniform reference does not match Stage 3")
    metrics = {
        "version": 1,
        "fixture": fixture,
        "seed": seed,
        "config": _config_payload(config),
        "random_streams": {
            "version": 1,
            "derivation": "splitmix64_v1",
            "tags": STREAM_TAGS,
        },
        "training": solver.training_metrics(),
        "policy": {
            **_policy_diagnostics(mapping),
            "sha256": _canonical_hash(policy),
        },
        "evaluation": {
            "exploitability": exact.exploitability,
            "nash_conv": exact.nash_conv,
        },
        "references": {
            **reference,
            "uniform_exploitability": uniform_exploitability,
            "uniform_nash_conv": uniform_nash_conv,
        },
    }
    return _commit_cell(
        target,
        solver,
        fixture,
        seed,
        config,
        runtime,
        metrics,
        policy,
        started_at,
        paused_at_start,
        pause_reader,
    )


def load_duel_cell(target, runtime):
    target = Path(target)
    try:
        manifest = json.loads((target / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CellError(f"cannot read cell manifest: {error}") from error
    cell_id = manifest.pop("cell_id", None)
    if cell_id != _canonical_hash(manifest):
        raise CellError("cell manifest hash mismatch")
    manifest["cell_id"] = cell_id
    if (
        manifest.get("cell_version") != CELL_VERSION
        or manifest.get("algorithm_id") != "deep_cfr"
        or manifest.get("fixture") not in STAGE3_REFERENCES
        or manifest.get("seed") not in SOLVER_SEEDS
        or manifest.get("runtime") != runtime_fingerprint(runtime)
    ):
        raise CellError("cell manifest contract mismatch")
    files = manifest.get("files")
    expected_files = {*MODEL_FILES, "metrics.json", "policy.json"}
    if not isinstance(files, dict) or set(files) != expected_files:
        raise CellError("cell file manifest is incomplete")
    for name, expected in files.items():
        path = target / name
        if not path.is_file() or _sha256_file(path) != expected:
            raise CellError(f"cell content hash mismatch: {name}")
    try:
        metrics = json.loads((target / "metrics.json").read_text())
        policy = json.loads((target / "policy.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CellError(f"cannot read cell content: {error}") from error
    if (
        _canonical_hash(metrics)
        != manifest.get("algorithm_metrics_sha256")
        or _canonical_hash(policy) != manifest.get("policy_sha256")
        or metrics.get("fixture") != manifest["fixture"]
        or metrics.get("seed") != manifest["seed"]
        or metrics.get("config") != manifest.get("config")
        or metrics.get("policy", {}).get("sha256")
        != manifest["policy_sha256"]
    ):
        raise CellError("cell logical content hash mismatch")
    for name in MODEL_FILES:
        _validate_state_dict(target / name)
    mapping = _policy_mapping(policy)
    game = _load_game(manifest["fixture"])
    try:
        diagnostics = validate_policy_mapping(game, mapping)
    except DeepCfrError as error:
        raise CellError(f"cell policy is invalid: {error}") from error
    policy_metrics = metrics.get("policy", {})
    if (
        diagnostics["information_sets"]
        != policy_metrics.get("information_sets")
        or diagnostics["illegal_probability_mass"]
        != policy_metrics.get("illegal_probability_mass")
        or abs(
            diagnostics["max_probability_error"]
            - policy_metrics.get("max_probability_error", math.inf)
        )
        > 1e-12
    ):
        raise CellError("cell policy diagnostics do not match")
    return CellArtifact(target, manifest, metrics, policy)
