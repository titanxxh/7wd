from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from .bundle import BundleError, load_bundle


SEAT_ROUTER_CONTRACT_ID = "seat-routed-neural-search-v1"
SEAT_ROUTER_SCHEMA_VERSION = 1
SEAT_ROUTER_KIND = "neural_search_deterministic"
SEAT_ROUTING_ID = "absolute-acting-seat-v1"
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_V11_BUNDLE_SHA256 = (
    "379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec"
)
EXPECTED_V11_CANDIDATE_LOCK_SHA256 = (
    "41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4"
)
EXPECTED_V11_REPORT_SHA256 = (
    "a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6"
)
EXPECTED_ROUTER_BUNDLE_SHA256 = (
    "e5fb8e711029520f0492be1b2d6c0843b4031f57cb1229053a1d04b27d14e761"
)
EXPECTED_ROUTER_POLICY_ID = "16571995870093464079"
SCREEN_EVALUATION_SET = "learner-seat-router-v1-screen"
SCREEN_ROOT_START = 52_864
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-seat-router-v1-confirmation"
CONFIRMATION_ROOT_START = 52_992
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _require_exact_keys(value: object, keys: tuple[str, ...], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise BundleError(f"{name} fields do not match")
    return value


def _require_digest(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BundleError(f"{name} is not a lowercase SHA256")
    return value


def create_seat_router_manifest() -> dict[str, object]:
    manifest: dict[str, object] = {
        "contract_id": SEAT_ROUTER_CONTRACT_ID,
        "schema_version": SEAT_ROUTER_SCHEMA_VERSION,
        "candidate_kind": SEAT_ROUTER_KIND,
        "routing": SEAT_ROUTING_ID,
        "children": {
            "0": {
                "directory": "seat-0",
                "bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
            },
            "1": {
                "directory": "seat-1",
                "bundle_sha256": EXPECTED_V11_BUNDLE_SHA256,
            },
        },
        "source": {
            "rapid_v11_report_sha256": EXPECTED_V11_REPORT_SHA256,
            "rapid_v11_candidate_lock_sha256": (
                EXPECTED_V11_CANDIDATE_LOCK_SHA256
            ),
        },
    }
    digest = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    if digest != EXPECTED_ROUTER_BUNDLE_SHA256:
        raise BundleError("seat router preregistered identity differs")
    manifest["bundle_sha256"] = digest
    manifest["policy_id"] = str(int(digest[:16], 16))
    return manifest


def validate_seat_router_manifest(
    manifest: object,
    *,
    bundle_dir: Path | None = None,
) -> dict[str, object]:
    value = _require_exact_keys(
        manifest,
        (
            "contract_id",
            "schema_version",
            "candidate_kind",
            "routing",
            "children",
            "source",
            "bundle_sha256",
            "policy_id",
        ),
        "seat router manifest",
    )
    if (
        value["contract_id"] != SEAT_ROUTER_CONTRACT_ID
        or value["schema_version"] != SEAT_ROUTER_SCHEMA_VERSION
        or value["candidate_kind"] != SEAT_ROUTER_KIND
        or value["routing"] != SEAT_ROUTING_ID
    ):
        raise BundleError("seat router contract differs")
    children = _require_exact_keys(value["children"], ("0", "1"), "children")
    expected = {
        "0": ("seat-0", EXPECTED_G0_BUNDLE_SHA256),
        "1": ("seat-1", EXPECTED_V11_BUNDLE_SHA256),
    }
    for seat, (directory, digest) in expected.items():
        child = _require_exact_keys(
            children[seat], ("directory", "bundle_sha256"), f"seat {seat} child"
        )
        if child["directory"] != directory:
            raise BundleError(f"seat {seat} child directory differs")
        if _require_digest(child["bundle_sha256"], "child bundle SHA256") != digest:
            raise BundleError(f"seat {seat} child identity differs")
    source = _require_exact_keys(
        value["source"],
        ("rapid_v11_report_sha256", "rapid_v11_candidate_lock_sha256"),
        "seat router source",
    )
    if (
        _require_digest(source["rapid_v11_report_sha256"], "v11 report SHA256")
        != EXPECTED_V11_REPORT_SHA256
        or _require_digest(
            source["rapid_v11_candidate_lock_sha256"], "v11 lock SHA256"
        )
        != EXPECTED_V11_CANDIDATE_LOCK_SHA256
    ):
        raise BundleError("seat router source identity differs")
    claimed = _require_digest(value["bundle_sha256"], "router bundle SHA256")
    identity = dict(value)
    identity.pop("bundle_sha256")
    identity.pop("policy_id")
    observed = hashlib.sha256(_canonical_bytes(identity)).hexdigest()
    if claimed != observed or claimed != EXPECTED_ROUTER_BUNDLE_SHA256:
        raise BundleError("seat router bundle SHA256 differs")
    if value["policy_id"] != str(int(claimed[:16], 16)) or value[
        "policy_id"
    ] != EXPECTED_ROUTER_POLICY_ID:
        raise BundleError("seat router policy ID differs")
    if bundle_dir is not None:
        root = Path(bundle_dir)
        for seat, (directory, digest) in expected.items():
            child_root = root / directory
            child = load_bundle(child_root)
            if child["bundle_sha256"] != digest:
                raise BundleError(f"seat {seat} copied child differs")
    return value


def load_seat_router_bundle(bundle_dir: Path) -> dict[str, object]:
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if (
        not root.is_dir()
        or root.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
    ):
        raise BundleError("seat router paths must be regular and non-symlinked")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read seat router manifest: {error}") from error
    return validate_seat_router_manifest(manifest, bundle_dir=root)


def load_neural_policy_bundle(bundle_dir: Path) -> dict[str, object]:
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    try:
        header = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read neural policy manifest: {error}") from error
    if (
        isinstance(header, dict)
        and header.get("contract_id") == SEAT_ROUTER_CONTRACT_ID
    ):
        return load_seat_router_bundle(root)
    from .age_router import AGE_ROUTER_CONTRACT_ID, load_age_router_bundle

    if (
        isinstance(header, dict)
        and header.get("contract_id") == AGE_ROUTER_CONTRACT_ID
    ):
        return load_age_router_bundle(root)
    return load_bundle(root)


def publish_seat_router_bundle(
    *,
    output: Path,
    seat_zero_bundle: Path,
    seat_one_bundle: Path,
) -> dict[str, object]:
    output = Path(output).resolve()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise BundleError("seat router output already exists")
    children = (
        (Path(seat_zero_bundle).resolve(), "seat-0", EXPECTED_G0_BUNDLE_SHA256),
        (Path(seat_one_bundle).resolve(), "seat-1", EXPECTED_V11_BUNDLE_SHA256),
    )
    for source, _, digest in children:
        if load_bundle(source)["bundle_sha256"] != digest:
            raise BundleError("seat router source child differs")
    building.mkdir(parents=True, mode=0o700)
    try:
        for source, directory, _ in children:
            destination = building / directory
            destination.mkdir(mode=0o700)
            for name in ("manifest.json", "policy.ts"):
                source_path = source / name
                if not source_path.is_file() or source_path.is_symlink():
                    raise BundleError("seat router child file is not regular")
                shutil.copy2(source_path, destination / name)
        manifest = create_seat_router_manifest()
        descriptor = os.open(
            building / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.write(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
            )
            target.write("\n")
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.rename(building, output)
    except BaseException:
        if building.exists():
            shutil.rmtree(building)
        raise
    return load_seat_router_bundle(output)
