import hashlib
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BUNDLE_SCHEMA_VERSION = 2
CANDIDATE_KIND = "neural_search_deterministic"
ALGORITHM_ID = "da_is_exit_v1"
MODEL_FILE = "policy.ts"
MODEL_ARCHITECTURE = "dense-resmlp-v1"
ANCHORED_STRUCTURED_MODEL_ARCHITECTURE = "anchored-structured-residual-v1"
SUPPORTED_MODEL_ARCHITECTURES = frozenset(
    (MODEL_ARCHITECTURE, ANCHORED_STRUCTURED_MODEL_ARCHITECTURE)
)
INFORMATION_STATE_SIZE = 18134
ACTION_COUNT = 4512
SEARCH_PARAMETERS = {
    "belief_worlds": 16,
    "simulations": 256,
    "maximum_choice_depth": 8,
    "c_puct": 1.5,
    "proof_transitions_per_root_action": 256,
    "root_actions": "all",
    "selection": "argmax_visits",
    "search_workers": 16,
}
RAPID_SEARCH_CONTRACT = {
    "id": "rapid-search-v1",
    **SEARCH_PARAMETERS,
}
SEARCH_CONTRACT = {
    "id": "release-search-v1",
    **SEARCH_PARAMETERS,
}
HEURISTIC_LEAF_SEARCH_CONTRACT = {
    "id": "release-search-neural-prior-heuristic-leaf-v1",
    **SEARCH_PARAMETERS,
    "leaf_evaluation": "player-zero-tanh-difference-v1",
    "leaf_scale": 8192,
    "neural_actor_value": "disabled-for-search-backup",
}
SUPPORTED_SEARCH_CONTRACTS = {
    contract["id"]: contract
    for contract in (SEARCH_CONTRACT, HEURISTIC_LEAF_SEARCH_CONTRACT)
}


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sealed_contract(value):
    return {
        **value,
        "contract_sha256": _sha256_bytes(_canonical_json(value).encode()),
    }


BELIEF_PROPOSAL_CONTRACT = _sealed_contract(
    {
        "id": "observation-closed-proposal-v1",
        "boundary": "acting-player-information-state",
        "sampler": "observation-closed-v1",
        "world_limit": 16,
        "small_domain": "enumerate-all-compatible-worlds",
        "large_domain": "deterministic-unique-up-to-16",
        "weights": "uniform-over-returned-worlds",
        "world_id": "duel-belief-world-v3",
        "belief_hash": "duel-conditioned-determinization-v2",
        "policy_conditioned": False,
    }
)

RNG_CONTRACT = _sealed_contract(
    {
        "id": "neural-search-splitmix64-v1",
        "algorithm": "splitmix64",
        "search_schedule": "fixed-worker-stride-v1",
        "belief_lane": "policy-id-knowledge-hash-simulation-index-v1",
        "chance_lane": (
            "policy-id-knowledge-hash-simulation-index-"
            "descriptor-ordinal-v1"
        ),
        "route_request_id": "game-seed-decision-index-worker-simulation-v1",
        "root_tie_break": "maximum-visits-lowest-action-v1",
    }
)

TARGET_CONTRACT = _sealed_contract(
    {
        "id": "da-is-exit-targets-v1",
        "demonstration_policy": "masked-expert-action-only",
        "self_play_policy": "full-root-visit-distribution-divided-by-256",
        "value": "complete-terminal-return-actor-perspective-only",
        "belief": "absent-v1",
    }
)


class BundleError(RuntimeError):
    pass


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _header_digest(source, name, seen=None):
    seen = set() if seen is None else set(seen)
    if name in seen:
        raise BundleError(f"cyclic header digest alias for {name}")
    seen.add(name)
    match = re.search(
        rf'{re.escape(name)}\s*=\s*(?:"([0-9a-f]{{64}})"|([A-Za-z_]\w*))',
        source,
    )
    if match is None:
        raise BundleError(f"cannot read {name} from the game header")
    if match.group(1) is not None:
        return match.group(1)
    return _header_digest(source, match.group(2), seen)


def repository_contracts(root=ROOT):
    root = Path(root)
    schema = json.loads(
        (root / "cpp/generated/schema_manifest.json").read_text(encoding="utf-8")
    )
    header = (root / "cpp/game/seven_wonders_duel.h").read_text(encoding="utf-8")
    contracts = {
        "state_schema_sha256": _header_digest(header, "kStateSchemaSha256"),
        "observation_schema_sha256": _header_digest(
            header, "kObservationSchemaSha256"
        ),
        "action_registry_sha256": _header_digest(
            header, "kGameActionRegistrySha256"
        ),
        "chance_scope_registry_sha256": _header_digest(
            header, "kChanceScopeRegistrySha256"
        ),
        "material_sha256": schema["material_sha256"],
        "wonder_contract_sha256": schema["wonder_contract_sha256"],
    }
    contracts["rules_contract_sha256"] = _sha256_bytes(
        _canonical_json(contracts).encode()
    )
    return contracts


def _require_digest(value, name):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BundleError(f"{name} must be a lowercase SHA256 digest")
    return value


def _require_exact_keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise BundleError(f"{name} fields do not match the frozen contract")


def _identity_payload(manifest):
    return {
        key: value
        for key, value in manifest.items()
        if key not in {"bundle_sha256", "policy_id"}
    }


def _bundle_sha256(manifest):
    return _sha256_bytes(_canonical_json(_identity_payload(manifest)).encode())


def create_manifest(
    model_path,
    *,
    generation,
    run_seed,
    checkpoint_sha256,
    training_mix_sha256,
    search_contract=SEARCH_CONTRACT,
    model_architecture=MODEL_ARCHITECTURE,
    root=ROOT,
):
    model_path = Path(model_path)
    if not model_path.is_file() or model_path.is_symlink():
        raise BundleError("bundle model must be a regular non-symlink file")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        raise BundleError("generation must be a non-negative integer")
    if not isinstance(run_seed, int) or isinstance(run_seed, bool) or run_seed < 1:
        raise BundleError("run seed must be a positive integer")
    if model_architecture not in SUPPORTED_MODEL_ARCHITECTURES:
        raise BundleError("model architecture is not supported")
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "candidate_kind": CANDIDATE_KIND,
        "algorithm_id": ALGORITHM_ID,
        "model": {
            "file": MODEL_FILE,
            "sha256": _sha256_file(model_path),
            "format": "torchscript",
            "architecture": model_architecture,
            "dtype": "float32",
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "output": "masked_policy_logits_actor_value",
        },
        "search": dict(search_contract),
        "belief_proposal": dict(BELIEF_PROPOSAL_CONTRACT),
        "rng": dict(RNG_CONTRACT),
        "targets": dict(TARGET_CONTRACT),
        "contracts": repository_contracts(root),
        "training": {
            "generation": generation,
            "run_seed": run_seed,
            "checkpoint_sha256": _require_digest(
                checkpoint_sha256, "checkpoint SHA256"
            ),
            "training_mix_sha256": _require_digest(
                training_mix_sha256, "training mix SHA256"
            ),
        },
    }
    manifest["bundle_sha256"] = _bundle_sha256(manifest)
    manifest["policy_id"] = str(int(manifest["bundle_sha256"][:16], 16))
    return validate_manifest(manifest, model_path=model_path, root=root)


def validate_manifest(manifest, *, model_path=None, root=ROOT):
    _require_exact_keys(
        manifest,
        (
            "schema_version",
            "candidate_kind",
            "algorithm_id",
            "model",
            "search",
            "belief_proposal",
            "rng",
            "targets",
            "contracts",
            "training",
            "bundle_sha256",
            "policy_id",
        ),
        "bundle manifest",
    )
    if manifest["schema_version"] != BUNDLE_SCHEMA_VERSION:
        raise BundleError("bundle schema version does not match")
    if manifest["candidate_kind"] != CANDIDATE_KIND:
        raise BundleError("candidate kind does not match")
    if manifest["algorithm_id"] != ALGORITHM_ID:
        raise BundleError("algorithm ID does not match")

    expected_model = {
        "file": MODEL_FILE,
        "sha256": None,
        "format": "torchscript",
        "architecture": None,
        "dtype": "float32",
        "information_state_size": INFORMATION_STATE_SIZE,
        "action_count": ACTION_COUNT,
        "output": "masked_policy_logits_actor_value",
    }
    _require_exact_keys(manifest["model"], expected_model, "model")
    for name, expected in expected_model.items():
        if expected is not None and manifest["model"].get(name) != expected:
            raise BundleError(f"model {name} does not match")
    if manifest["model"].get("architecture") not in SUPPORTED_MODEL_ARCHITECTURES:
        raise BundleError("model architecture is not supported")
    _require_digest(manifest["model"].get("sha256"), "model SHA256")

    search = manifest["search"]
    if not isinstance(search, dict):
        raise BundleError("search must be an object")
    expected_search = SUPPORTED_SEARCH_CONTRACTS.get(search.get("id"))
    if expected_search is None:
        raise BundleError("search contract is not supported")
    _require_exact_keys(search, expected_search, "search")
    if search != expected_search:
        raise BundleError("search contract does not match its frozen definition")

    for name, expected in (
        ("belief_proposal", BELIEF_PROPOSAL_CONTRACT),
        ("rng", RNG_CONTRACT),
        ("targets", TARGET_CONTRACT),
    ):
        _require_exact_keys(manifest[name], expected, name)
        if manifest[name] != expected:
            raise BundleError(f"{name} contract does not match")

    contracts = repository_contracts(root)
    _require_exact_keys(manifest["contracts"], contracts, "contracts")
    if manifest["contracts"] != contracts:
        raise BundleError("repository contracts do not match")

    _require_exact_keys(
        manifest["training"],
        ("generation", "run_seed", "checkpoint_sha256", "training_mix_sha256"),
        "training",
    )
    generation = manifest["training"].get("generation")
    run_seed = manifest["training"].get("run_seed")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        raise BundleError("generation must be a non-negative integer")
    if not isinstance(run_seed, int) or isinstance(run_seed, bool) or run_seed < 1:
        raise BundleError("run seed must be a positive integer")
    _require_digest(
        manifest["training"].get("checkpoint_sha256"), "checkpoint SHA256"
    )
    _require_digest(
        manifest["training"].get("training_mix_sha256"), "training mix SHA256"
    )

    bundle_sha256 = _require_digest(
        manifest.get("bundle_sha256"), "bundle SHA256"
    )
    if bundle_sha256 != _bundle_sha256(manifest):
        raise BundleError("bundle SHA256 does not match canonical manifest")
    expected_policy_id = str(int(bundle_sha256[:16], 16))
    if manifest.get("policy_id") != expected_policy_id:
        raise BundleError("policy ID does not match bundle SHA256")
    if model_path is not None and _sha256_file(Path(model_path)) != manifest["model"]["sha256"]:
        raise BundleError("bundle model SHA256 does not match")
    return manifest


def write_manifest(bundle_dir, manifest):
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir() or bundle_dir.is_symlink():
        raise BundleError("bundle root must be a regular directory")
    model_path = bundle_dir / MODEL_FILE
    validate_manifest(manifest, model_path=model_path)
    path = bundle_dir / "manifest.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    return path


def load_bundle(bundle_dir, *, root=ROOT):
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    model_path = bundle_dir / MODEL_FILE
    if (
        not bundle_dir.is_dir()
        or bundle_dir.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
        or not model_path.is_file()
        or model_path.is_symlink()
    ):
        raise BundleError("bundle paths must be regular and non-symlinked")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read bundle manifest: {error}") from error
    return validate_manifest(manifest, model_path=model_path, root=root)
