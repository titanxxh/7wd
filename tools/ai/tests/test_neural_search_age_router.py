import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.ai.neural_search.age_router import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_EARLY_BUNDLE_SHA256,
    EXPECTED_LATE_POLICY_HASH,
    EXPECTED_ROUTER_BUNDLE_SHA256,
    EXPECTED_ROUTER_POLICY_ID,
    REPLICATION_EVALUATION_SET,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    create_age_router_manifest,
    load_age_router_bundle,
    resources_pass,
    screen_passes,
    validate_age_router_manifest,
)
from tools.ai.neural_search.bundle import BundleError


class AgeRouterManifestTest(unittest.TestCase):
    @staticmethod
    def strength_report(
        overall=0.5625,
        seat_zero=0.5,
        seat_one=0.5,
        p95=500_000_000,
        peak_rss=4 * 1024 * 1024 - 1,
    ):
        return {
            "peak_rss_kb": peak_rss,
            "summary": {
                "paired_mean_score": overall,
                "by_seat": {
                    "0": {"mean_score": seat_zero},
                    "1": {"mean_score": seat_one},
                },
                "timings_ns": {
                    "candidate": {"decision": {"p95": p95}},
                    "opponent": {"decision": {"p95": p95}},
                },
            },
        }

    def test_manifest_freezes_public_age_route_and_identity(self):
        manifest = create_age_router_manifest()

        self.assertEqual(
            manifest["routing"],
            {
                "id": "public-duel-age-v1",
                "early_age_max": 2,
                "late_age": 3,
                "public_source": "DuelState::Age()",
            },
        )
        self.assertEqual(
            manifest["children"]["early"]["bundle_sha256"],
            EXPECTED_EARLY_BUNDLE_SHA256,
        )
        self.assertEqual(
            manifest["children"]["late"],
            {"policy": "one_step:v1", "policy_hash": EXPECTED_LATE_POLICY_HASH},
        )
        self.assertEqual(manifest["bundle_sha256"], EXPECTED_ROUTER_BUNDLE_SHA256)
        self.assertEqual(manifest["policy_id"], EXPECTED_ROUTER_POLICY_ID)
        self.assertEqual(validate_age_router_manifest(manifest), manifest)

    def test_manifest_rejects_route_child_hash_and_outer_identity_drift(self):
        cases = []
        route = create_age_router_manifest()
        route["routing"]["early_age_max"] = 1
        cases.append(route)
        public_source = create_age_router_manifest()
        public_source["routing"]["public_source"] = "InformationStateTensor[6]"
        cases.append(public_source)
        early = create_age_router_manifest()
        early["children"]["early"]["bundle_sha256"] = "0" * 64
        cases.append(early)
        late = create_age_router_manifest()
        late["children"]["late"]["policy_hash"] = "0" * 16
        cases.append(late)
        outer = create_age_router_manifest()
        outer["bundle_sha256"] = "0" * 64
        cases.append(outer)
        policy = create_age_router_manifest()
        policy["policy_id"] = "1"
        cases.append(policy)

        for manifest in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(BundleError):
                    validate_age_router_manifest(manifest)

    def test_manifest_rejects_source_path_escape_and_unknown_fields(self):
        cases = []
        source = create_age_router_manifest()
        source["source"]["age_boundary_report_sha256"] = "0" * 64
        cases.append(source)
        escaped = create_age_router_manifest()
        escaped["children"]["early"]["directory"] = "../early-neural"
        cases.append(escaped)
        extra = copy.deepcopy(create_age_router_manifest())
        extra["fallback"] = "one_step:v1"
        cases.append(extra)

        for manifest in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(BundleError):
                    validate_age_router_manifest(manifest)

    def test_loader_rejects_symlinked_outer_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            real = root / "real"
            real.mkdir()
            descriptor = real / "router.json"
            descriptor.write_text(
                json.dumps(create_age_router_manifest()), encoding="utf-8"
            )
            (real / "manifest.json").symlink_to(descriptor)
            with self.assertRaises(BundleError):
                load_age_router_bundle(real)

            linked = root / "linked"
            linked.symlink_to(real, target_is_directory=True)
            with self.assertRaises(BundleError):
                load_age_router_bundle(linked)

    def test_root_domains_are_fresh_and_frozen(self):
        self.assertEqual(
            (SCREEN_EVALUATION_SET, SCREEN_ROOT_START, SCREEN_ROOT_COUNT),
            ("learner-public-age-router-v1-screen", 54016, 16),
        )
        self.assertEqual(
            (
                CONFIRMATION_EVALUATION_SET,
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_COUNT,
            ),
            ("learner-public-age-router-v1-confirmation", 54144, 32),
        )
        self.assertEqual(
            (
                REPLICATION_EVALUATION_SET,
                REPLICATION_ROOT_START,
                REPLICATION_ROOT_COUNT,
            ),
            ("learner-public-age-router-v1-replication", 54272, 64),
        )

    def test_screen_and_resource_thresholds_are_inclusive(self):
        self.assertTrue(screen_passes(self.strength_report()))
        self.assertTrue(resources_pass(self.strength_report()))
        self.assertFalse(screen_passes(self.strength_report(overall=0.53125)))
        self.assertFalse(screen_passes(self.strength_report(seat_zero=0.4375)))
        self.assertFalse(resources_pass(self.strength_report(p95=500_000_001)))
        self.assertFalse(
            resources_pass(self.strength_report(peak_rss=4 * 1024 * 1024))
        )


if __name__ == "__main__":
    unittest.main()
