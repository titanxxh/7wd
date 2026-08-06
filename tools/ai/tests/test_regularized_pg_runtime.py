import os
import unittest
from pathlib import Path

import torch

from tools.ai.regularized_pg.runtime import collect_runtime_attestation


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))


class RegularizedPgRuntimeTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "formal runtime requires CUDA")
    def test_pinned_offline_arm64_cuda_runtime_is_attested(self):
        attestation = collect_runtime_attestation(ROOT, BUILD_DIR)
        report = attestation.report

        self.assertEqual(report["contract_id"], "regularized-pg-runtime-v1")
        self.assertEqual(
            report["container"]["image_id"],
            "sha256:"
            + "5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13",
        )
        self.assertTrue(report["container"]["dockerenv"])
        self.assertEqual(report["container"]["network_interfaces"], ["lo"])
        self.assertTrue(report["container"]["source_mount_read_only"])
        self.assertEqual(report["platform"]["machine"], "aarch64")
        self.assertEqual(report["python"]["version"], "3.12.3")
        self.assertEqual(report["torch"]["version"], "2.10.0a0+b558c986e8.nv25.11")
        self.assertEqual(report["torch"]["device"], "cuda:0")
        self.assertEqual(report["torch"]["device_name"], "NVIDIA GB10")
        self.assertEqual(report["torch"]["compute_capability"], [12, 1])
        self.assertTrue(report["torch"]["deterministic_algorithms"])
        self.assertEqual(report["torch"]["float32_matmul_precision"], "highest")
        self.assertFalse(report["torch"]["matmul_tf32"])
        self.assertFalse(report["torch"]["cudnn_tf32"])
        self.assertEqual(report["torch"]["intraop_threads"], 1)
        self.assertEqual(report["torch"]["interop_threads"], 1)
        self.assertEqual(
            report["packages"]["inventory_sha256"],
            "2c83f4ebd4550c977f89adf3e9dad633ceae8cd8a288b8cd998781a59078808a",
        )
        self.assertEqual(report["toolchain"]["build_type"], "Release")
        self.assertEqual(Path(report["toolchain"]["c_compiler"]).name, "clang-17")
        self.assertEqual(Path(report["toolchain"]["cxx_compiler"]).name, "clang++-17")
        self.assertEqual(report["pyspiel"]["game"], "seven_wonders_duel")
        self.assertEqual(report["pyspiel"]["num_distinct_actions"], 4512)
        self.assertEqual(report["pyspiel"]["information_state_size"], 18134)
        self.assertEqual(report["schemas"]["schema_version"], 1)
        self.assertEqual(report["schemas"]["action_count"], 4506)
        self.assertEqual(
            len(attestation.package_inventory), report["packages"]["bytes"]
        )


if __name__ == "__main__":
    unittest.main()
