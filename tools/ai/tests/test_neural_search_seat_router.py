import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.bundle import BundleError
from tools.ai.neural_search.seat_router import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_ROUTER_BUNDLE_SHA256,
    EXPECTED_ROUTER_POLICY_ID,
    EXPECTED_V11_BUNDLE_SHA256,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    create_seat_router_manifest,
    load_seat_router_bundle,
    validate_seat_router_manifest,
)


class SeatRouterManifestTest(unittest.TestCase):
    def test_manifest_freezes_absolute_seat_children_and_identity(self):
        manifest = create_seat_router_manifest()

        self.assertEqual(
            manifest["children"]["0"]["bundle_sha256"],
            EXPECTED_G0_BUNDLE_SHA256,
        )
        self.assertEqual(
            manifest["children"]["1"]["bundle_sha256"],
            EXPECTED_V11_BUNDLE_SHA256,
        )
        self.assertEqual(manifest["routing"], "absolute-acting-seat-v1")
        self.assertEqual(manifest["bundle_sha256"], EXPECTED_ROUTER_BUNDLE_SHA256)
        self.assertEqual(manifest["policy_id"], EXPECTED_ROUTER_POLICY_ID)
        self.assertEqual(validate_seat_router_manifest(manifest), manifest)

    def test_manifest_rejects_route_child_hash_and_outer_hash_drift(self):
        cases = []
        route = create_seat_router_manifest()
        route["routing"] = "observation-inferred-seat"
        cases.append(route)
        child = create_seat_router_manifest()
        child["children"]["0"]["bundle_sha256"] = "0" * 64
        cases.append(child)
        outer = create_seat_router_manifest()
        outer["bundle_sha256"] = "0" * 64
        cases.append(outer)
        policy = create_seat_router_manifest()
        policy["policy_id"] = "1"
        cases.append(policy)

        for manifest in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(BundleError):
                    validate_seat_router_manifest(manifest)

    def test_manifest_rejects_source_identity_drift(self):
        report = create_seat_router_manifest()
        report["source"]["rapid_v11_report_sha256"] = "0" * 64
        lock = create_seat_router_manifest()
        lock["source"]["rapid_v11_candidate_lock_sha256"] = "0" * 64

        for manifest in (report, lock):
            with self.assertRaises(BundleError):
                validate_seat_router_manifest(manifest)

    def test_manifest_rejects_path_escape_and_unknown_fields(self):
        escaped = create_seat_router_manifest()
        escaped["children"]["1"]["directory"] = "../seat-1"
        extra = copy.deepcopy(create_seat_router_manifest())
        extra["fallback"] = "seat-0"

        with self.assertRaises(BundleError):
            validate_seat_router_manifest(escaped)
        with self.assertRaises(BundleError):
            validate_seat_router_manifest(extra)

    def test_loader_rejects_symlinked_outer_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            real = root / "real"
            real.mkdir()
            descriptor = real / "router.json"
            descriptor.write_text(
                json.dumps(create_seat_router_manifest()), encoding="utf-8"
            )
            (real / "manifest.json").symlink_to(descriptor)
            with self.assertRaises(BundleError):
                load_seat_router_bundle(real)

            linked = root / "linked"
            linked.symlink_to(real, target_is_directory=True)
            with self.assertRaises(BundleError):
                load_seat_router_bundle(linked)

    def test_root_domains_are_fresh_and_frozen(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-seat-router-v1-screen", 52864, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-seat-router-v1-confirmation", 52992, 32),
        )


if __name__ == "__main__":
    unittest.main()
