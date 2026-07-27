import hashlib
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from tools.ai.ppo.contract import (
    STREAM_TAGS,
    ContractError,
    _cmake_tool_name,
    collect_runtime,
    derive_seed,
    splitmix64,
    validate_runtime,
    write_preflight,
)


ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = Path(os.environ.get("DUEL_AI_BUILD_DIR", "/tmp/seven-wonders-duel-clang"))


def valid_runtime():
    return {
        "contract_version": 1,
        "python": {"version": "3.11.2"},
        "platform": {"machine": "x86_64"},
        "torch": {"version": "2.9.0+cpu", "cuda_available": False},
        "toolchain": {
            "c_compiler": "clang-17",
            "cxx_compiler": "clang++-17",
            "build_type": "Release",
        },
        "pyspiel": {
            "game": "seven_wonders_duel",
            "module_path": "/tmp/build/open_spiel-build/python/pyspiel.so",
            "num_distinct_actions": 4512,
            "information_state_tensor_size": 18134,
            "max_game_length": 512,
            "max_history_length": 1024,
        },
        "schemas": {
            "valid": True,
            "schema_version": 1,
            "action_count": 4506,
            "action_sha256": "a" * 64,
            "material_sha256": "b" * 64,
            "wonder_contract_sha256": "c" * 64,
            "chance_scope_registry_sha256": "3" * 64,
        },
        "dependencies": {
            "lock_sha256": "d" * 64,
            "lock_matches_environment": True,
        },
        "source": {
            "engine_commit": "e" * 40,
            "engine_source_sha256": "1" * 64,
            "open_spiel_commit": "6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f",
            "training_source_sha256": "2" * 64,
        },
        "gates": {"stage2_sha256": "f" * 64, "stage3_sha256": "0" * 64},
    }


class PpoContractTest(unittest.TestCase):
    def test_normalizes_cmake_compiler_paths(self):
        cache = (
            "CMAKE_C_COMPILER:FILEPATH=/usr/bin/clang-17\n"
            "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/clang++-17\n"
        )
        self.assertEqual(
            _cmake_tool_name(cache, "CMAKE_C_COMPILER"), "clang-17"
        )
        self.assertEqual(
            _cmake_tool_name(cache, "CMAKE_CXX_COMPILER"), "clang++-17"
        )

    def test_splitmix64_v1_fixed_vectors(self):
        self.assertEqual(splitmix64(0), 0xE220A8397B1DCDAF)
        self.assertEqual(splitmix64(1), 0x910A2DEC89025CC1)
        self.assertEqual(splitmix64(20260714), 0xE0C12AB31AB25545)
        self.assertEqual(splitmix64(0xFFFFFFFFFFFFFFFF), 0xE4D971771B652C20)

    def test_training_random_streams_are_distinct_and_stable(self):
        self.assertEqual(
            STREAM_TAGS,
            {
                "chance": 0x4348414E43450001,
                "policy": 0x504F4C4943590001,
                "history_pool": 0x48495354504F0001,
                "minibatch": 0x4D494E4942410001,
            },
        )
        seeds = {
            name: derive_seed(20260714, tag, 3, 17)
            for name, tag in STREAM_TAGS.items()
        }
        self.assertEqual(
            seeds,
            {
                "chance": 0xA298242A912F6A79,
                "policy": 0x02A3B6F67D482675,
                "history_pool": 0x7155581FD96133D9,
                "minibatch": 0x013C68FC642D4EFE,
            },
        )
        self.assertEqual(len(set(seeds.values())), len(seeds))

    def test_valid_runtime_contract_passes(self):
        validate_runtime(valid_runtime())

    def test_runtime_contract_rejects_each_training_boundary_mismatch(self):
        cases = (
            (("python", "version"), "3.12.0"),
            (("platform", "machine"), "aarch64"),
            (("torch", "version"), "2.9.1+cpu"),
            (("torch", "cuda_available"), True),
            (("toolchain", "c_compiler"), "gcc"),
            (("toolchain", "cxx_compiler"), "g++"),
            (("toolchain", "build_type"), "Debug"),
            (("pyspiel", "game"), "other_game"),
            (("pyspiel", "num_distinct_actions"), 4506),
            (("pyspiel", "information_state_tensor_size"), 1),
            (("schemas", "valid"), False),
            (("schemas", "schema_version"), 2),
            (("schemas", "action_count"), 4512),
            (("dependencies", "lock_sha256"), "bad"),
            (("schemas", "chance_scope_registry_sha256"), "bad"),
            (("dependencies", "lock_matches_environment"), False),
            (("source", "engine_commit"), "bad"),
            (("source", "engine_source_sha256"), "bad"),
            (("source", "open_spiel_commit"), "bad"),
            (("source", "training_source_sha256"), "bad"),
            (("gates", "stage2_sha256"), "bad"),
            (("gates", "stage3_sha256"), "bad"),
        )
        for path, value in cases:
            with self.subTest(path=path):
                runtime = deepcopy(valid_runtime())
                runtime[path[0]][path[1]] = value
                with self.assertRaisesRegex(ContractError, "\\.".join(path)):
                    validate_runtime(runtime)

    def test_collects_and_writes_real_training_preflight(self):
        runtime = collect_runtime(ROOT, BUILD_DIR)
        validate_runtime(runtime)
        self.assertEqual(
            runtime["dependencies"]["lock_sha256"],
            hashlib.sha256((ROOT / "requirements-ai.lock").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            runtime["gates"]["stage2_sha256"],
            hashlib.sha256(
                (ROOT / "docs/reports/ai-training/2026-07-15-stage2-validation.md").read_bytes()
            ).hexdigest(),
        )
        self.assertEqual(
            runtime["gates"]["stage3_sha256"],
            hashlib.sha256(
                (ROOT / "docs/reports/ai-training/2026-07-15-stage3-validation.md").read_bytes()
            ).hexdigest(),
        )
        self.assertEqual(
            runtime["schemas"]["chance_scope_registry_sha256"],
            "ce6e5b115bac55781672c828b8bea4f800a7907068d3253827f4ab7749ed89b0",
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "preflight.json"
            write_preflight(runtime, output)
            self.assertEqual(json.loads(output.read_text()), runtime)

    def test_training_source_contract_binds_bc_loader(self):
        baseline = collect_runtime(ROOT, BUILD_DIR)
        target = (ROOT / "tools/ai/train_bc.py").resolve()
        read_bytes = Path.read_bytes

        def changed_read_bytes(path):
            contents = read_bytes(path)
            return contents + b"\n" if path.resolve() == target else contents

        with patch.object(Path, "read_bytes", changed_read_bytes):
            changed = collect_runtime(ROOT, BUILD_DIR)

        self.assertNotEqual(
            baseline["source"]["training_source_sha256"],
            changed["source"]["training_source_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
