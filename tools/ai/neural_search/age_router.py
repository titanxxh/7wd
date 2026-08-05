from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

from .bundle import BundleError, load_bundle


AGE_ROUTER_CONTRACT_ID = "public-age-routed-neural-onestep-v1"
AGE_ROUTER_SCHEMA_VERSION = 1
AGE_ROUTER_KIND = "neural_search_deterministic"
AGE_ROUTING_ID = "public-duel-age-v1"
AGE_PUBLIC_SOURCE = "DuelState::Age()"
EARLY_AGE_MAX = 2
LATE_AGE = 3
EARLY_DIRECTORY = "early-neural"
EXPECTED_EARLY_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_EARLY_MODEL_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_LATE_POLICY = "one_step:v1"
EXPECTED_LATE_POLICY_HASH = "770259415840d80e"
EXPECTED_RAPID_V6_REPORT_SHA256 = (
    "acd6987a73f41f34f4eb6c52284bdcbceaebd22de2f95c5450c5d0854c52c113"
)
EXPECTED_RAPID_V7_REPORT_SHA256 = (
    "2d1125ab39f3b4008c64a633a42eb8e8c17c0548840d6ddd9b35832bdf643db1"
)
EXPECTED_AGE_BOUNDARY_REPORT_SHA256 = (
    "069df7239f07422fab59978d215e3399e3656b1433597061b9b8d64da809532c"
)
EXPECTED_ROUTER_BUNDLE_SHA256 = (
    "f485cbf549c98fe3cce007be9936cdeaaa69c1c046e05e46268fcc16ff8b32e4"
)
EXPECTED_ROUTER_POLICY_ID = "17619713371522306019"
SCREEN_EVALUATION_SET = "learner-public-age-router-v1-screen"
SCREEN_ROOT_START = 54_016
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-public-age-router-v1-confirmation"
CONFIRMATION_ROOT_START = 54_144
CONFIRMATION_ROOT_COUNT = 32
REPLICATION_EVALUATION_SET = "learner-public-age-router-v1-replication"
REPLICATION_ROOT_START = 54_272
REPLICATION_ROOT_COUNT = 64
SCREEN_CONFIRMATION_MAXIMUM_SECONDS = 45 * 60
REPLICATION_MAXIMUM_SECONDS = 65 * 60
MAXIMUM_DECISION_P95_NS = 500_000_000
MAXIMUM_PEAK_RSS_KB = 4 * 1024 * 1024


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strength_summary(report: object) -> tuple[float, float, float]:
    try:
        summary = report["summary"]
        values = (
            float(summary["paired_mean_score"]),
            float(summary["by_seat"]["0"]["mean_score"]),
            float(summary["by_seat"]["1"]["mean_score"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise BundleError("age router strength summary is invalid") from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise BundleError("age router strength score is invalid")
    return values


def screen_passes(report: object) -> bool:
    overall, seat_zero, seat_one = strength_summary(report)
    return overall >= 0.5625 and seat_zero >= 0.5 and seat_one >= 0.5


def resources_pass(report: object) -> bool:
    try:
        summary = report["summary"]
        candidate = float(summary["timings_ns"]["candidate"]["decision"]["p95"])
        opponent = float(summary["timings_ns"]["opponent"]["decision"]["p95"])
        peak_rss = int(report["peak_rss_kb"])
    except (KeyError, TypeError, ValueError) as error:
        raise BundleError("age router resource summary is invalid") from error
    return (
        math.isfinite(candidate)
        and math.isfinite(opponent)
        and candidate <= MAXIMUM_DECISION_P95_NS
        and opponent <= MAXIMUM_DECISION_P95_NS
        and 0 < peak_rss < MAXIMUM_PEAK_RSS_KB
    )


def create_age_router_manifest() -> dict[str, object]:
    manifest: dict[str, object] = {
        "contract_id": AGE_ROUTER_CONTRACT_ID,
        "schema_version": AGE_ROUTER_SCHEMA_VERSION,
        "candidate_kind": AGE_ROUTER_KIND,
        "routing": {
            "id": AGE_ROUTING_ID,
            "early_age_max": EARLY_AGE_MAX,
            "late_age": LATE_AGE,
            "public_source": AGE_PUBLIC_SOURCE,
        },
        "children": {
            "early": {
                "directory": EARLY_DIRECTORY,
                "bundle_sha256": EXPECTED_EARLY_BUNDLE_SHA256,
            },
            "late": {
                "policy": EXPECTED_LATE_POLICY,
                "policy_hash": EXPECTED_LATE_POLICY_HASH,
            },
        },
        "source": {
            "rapid_v6_report_sha256": EXPECTED_RAPID_V6_REPORT_SHA256,
            "rapid_v7_report_sha256": EXPECTED_RAPID_V7_REPORT_SHA256,
            "age_boundary_report_sha256": EXPECTED_AGE_BOUNDARY_REPORT_SHA256,
        },
    }
    digest = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    if digest != EXPECTED_ROUTER_BUNDLE_SHA256:
        raise BundleError("age router preregistered identity differs")
    manifest["bundle_sha256"] = digest
    manifest["policy_id"] = str(int(digest[:16], 16))
    return manifest


def validate_age_router_manifest(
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
        "age router manifest",
    )
    if (
        value["contract_id"] != AGE_ROUTER_CONTRACT_ID
        or value["schema_version"] != AGE_ROUTER_SCHEMA_VERSION
        or value["candidate_kind"] != AGE_ROUTER_KIND
    ):
        raise BundleError("age router contract differs")
    routing = _require_exact_keys(
        value["routing"],
        ("id", "early_age_max", "late_age", "public_source"),
        "age router routing",
    )
    if routing != {
        "id": AGE_ROUTING_ID,
        "early_age_max": EARLY_AGE_MAX,
        "late_age": LATE_AGE,
        "public_source": AGE_PUBLIC_SOURCE,
    }:
        raise BundleError("age router routing differs")
    children = _require_exact_keys(
        value["children"], ("early", "late"), "age router children"
    )
    early = _require_exact_keys(
        children["early"], ("directory", "bundle_sha256"), "early child"
    )
    if (
        early["directory"] != EARLY_DIRECTORY
        or _require_digest(early["bundle_sha256"], "early bundle SHA256")
        != EXPECTED_EARLY_BUNDLE_SHA256
    ):
        raise BundleError("age router early child differs")
    late = _require_exact_keys(
        children["late"], ("policy", "policy_hash"), "late child"
    )
    if late != {
        "policy": EXPECTED_LATE_POLICY,
        "policy_hash": EXPECTED_LATE_POLICY_HASH,
    }:
        raise BundleError("age router late child differs")
    source = _require_exact_keys(
        value["source"],
        (
            "rapid_v6_report_sha256",
            "rapid_v7_report_sha256",
            "age_boundary_report_sha256",
        ),
        "age router source",
    )
    expected_source = {
        "rapid_v6_report_sha256": EXPECTED_RAPID_V6_REPORT_SHA256,
        "rapid_v7_report_sha256": EXPECTED_RAPID_V7_REPORT_SHA256,
        "age_boundary_report_sha256": EXPECTED_AGE_BOUNDARY_REPORT_SHA256,
    }
    for name, digest in expected_source.items():
        if _require_digest(source[name], name) != digest:
            raise BundleError("age router source identity differs")
    claimed = _require_digest(value["bundle_sha256"], "router bundle SHA256")
    identity = dict(value)
    identity.pop("bundle_sha256")
    identity.pop("policy_id")
    observed = hashlib.sha256(_canonical_bytes(identity)).hexdigest()
    if claimed != observed or claimed != EXPECTED_ROUTER_BUNDLE_SHA256:
        raise BundleError("age router bundle SHA256 differs")
    if (
        value["policy_id"] != str(int(claimed[:16], 16))
        or value["policy_id"] != EXPECTED_ROUTER_POLICY_ID
    ):
        raise BundleError("age router policy ID differs")
    if bundle_dir is not None:
        root = Path(bundle_dir)
        child_root = root / EARLY_DIRECTORY
        child = load_bundle(child_root)
        model_path = child_root / "policy.ts"
        if child["bundle_sha256"] != EXPECTED_EARLY_BUNDLE_SHA256:
            raise BundleError("age router copied early child differs")
        if (
            not model_path.is_file()
            or model_path.is_symlink()
            or _sha256_file(model_path) != EXPECTED_EARLY_MODEL_SHA256
        ):
            raise BundleError("age router copied early model differs")
    return value


def load_age_router_bundle(bundle_dir: Path) -> dict[str, object]:
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if (
        not root.is_dir()
        or root.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
    ):
        raise BundleError("age router paths must be regular and non-symlinked")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"cannot read age router manifest: {error}") from error
    return validate_age_router_manifest(manifest, bundle_dir=root)


def publish_age_router_bundle(
    *,
    output: Path,
    early_bundle: Path,
) -> dict[str, object]:
    output = Path(output).resolve()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise BundleError("age router output already exists")
    source = Path(early_bundle).resolve()
    child = load_bundle(source)
    if child["bundle_sha256"] != EXPECTED_EARLY_BUNDLE_SHA256:
        raise BundleError("age router source child differs")
    model_path = source / "policy.ts"
    if _sha256_file(model_path) != EXPECTED_EARLY_MODEL_SHA256:
        raise BundleError("age router source model differs")
    building.mkdir(parents=True, mode=0o700)
    try:
        destination = building / EARLY_DIRECTORY
        destination.mkdir(mode=0o700)
        for name in ("manifest.json", "policy.ts"):
            source_path = source / name
            if not source_path.is_file() or source_path.is_symlink():
                raise BundleError("age router child file is not regular")
            shutil.copy2(source_path, destination / name)
        manifest = create_age_router_manifest()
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
    return load_age_router_bundle(output)
