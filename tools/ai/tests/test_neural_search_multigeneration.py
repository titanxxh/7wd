import unittest
from types import SimpleNamespace

from tools.ai.neural_search.multigeneration import (
    BALANCED_STREAM,
    DEMONSTRATION_ROWS_PER_UPDATE,
    EXPECTED_SELF_PLAY_SHA256,
    GENERATIONS,
    MULTIGENERATION_EVALUATION_SET,
    MULTIGENERATION_RETRY_EVALUATION_SET,
    MULTIGENERATION_RETRY_ROOT_COUNT,
    MULTIGENERATION_RETRY_ROOT_START,
    MULTIGENERATION_ROOT_COUNT,
    MULTIGENERATION_ROOT_START,
    SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE,
    UPDATES,
    MultigenerationError,
    balanced_generation_samplers,
    balanced_references,
    create_multigeneration_mix,
)


class NeuralSearchMultigenerationTest(unittest.TestCase):
    def setUp(self):
        self.window = SimpleNamespace(
            generations={
                generation: SimpleNamespace(
                    manifest={
                        "training_shard": {
                            "games": [
                                {"row_start": generation * 100, "decisions": 37},
                                {
                                    "row_start": generation * 100 + 37,
                                    "decisions": 41,
                                },
                            ]
                        }
                    }
                )
                for generation in GENERATIONS
            }
        )

    def test_frozen_contract(self):
        self.assertEqual(
            MULTIGENERATION_EVALUATION_SET,
            "learner-multigeneration-v1-confirmation",
        )
        self.assertEqual(
            (MULTIGENERATION_ROOT_START, MULTIGENERATION_ROOT_COUNT),
            (51456, 32),
        )
        self.assertEqual(
            MULTIGENERATION_RETRY_EVALUATION_SET,
            "learner-multigeneration-v2-confirmation",
        )
        self.assertEqual(
            (
                MULTIGENERATION_RETRY_ROOT_START,
                MULTIGENERATION_RETRY_ROOT_COUNT,
            ),
            (51584, 32),
        )
        self.assertEqual(UPDATES, 256)
        self.assertEqual(DEMONSTRATION_ROWS_PER_UPDATE, 512)
        self.assertEqual(SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE, 384)
        self.assertEqual(BALANCED_STREAM, "multi-generation-balanced-v1")

    def test_each_batch_is_exactly_balanced(self):
        samplers = balanced_generation_samplers(self.window)
        references = balanced_references(samplers, 255)
        self.assertEqual(len(references), 1536)
        for generation in GENERATIONS:
            rows = [
                reference.row
                for reference in references
                if reference.generation == generation
            ]
            self.assertEqual(len(rows), 384)
            self.assertTrue(
                all(generation * 100 <= row < generation * 100 + 78 for row in rows)
            )

    def test_generation_set_and_counter_are_closed(self):
        missing = SimpleNamespace(
            generations={
                generation: mapped
                for generation, mapped in self.window.generations.items()
                if generation != 4
            }
        )
        with self.assertRaises(MultigenerationError):
            balanced_generation_samplers(missing)
        samplers = balanced_generation_samplers(self.window)
        with self.assertRaises(MultigenerationError):
            balanced_references(samplers, UPDATES)

    def test_mix_binds_all_inputs_and_counters(self):
        digest = "a" * 64
        manifest = create_multigeneration_mix(
            v5_run_manifest_sha256=digest,
            warm_start_checkpoint_sha256="b" * 64,
            demonstration_corpus_sha256="c" * 64,
            split_manifest_sha256="d" * 64,
            self_play_manifest_sha256=EXPECTED_SELF_PLAY_SHA256.copy(),
        )
        self.assertEqual(manifest["v5_run_manifest_sha256"], digest)
        self.assertEqual(
            [item["generation"] for item in manifest["self_play"]],
            list(GENERATIONS),
        )
        self.assertTrue(
            all(
                item["counter_stop"] == 98_304
                and item["rows_per_update"] == 384
                for item in manifest["self_play"]
            )
        )
        self.assertEqual(len(manifest["manifest_sha256"]), 64)
        with self.assertRaises(MultigenerationError):
            create_multigeneration_mix(
                v5_run_manifest_sha256=digest,
                warm_start_checkpoint_sha256="b" * 64,
                demonstration_corpus_sha256="c" * 64,
                split_manifest_sha256="d" * 64,
                self_play_manifest_sha256={1: digest},
            )


if __name__ == "__main__":
    unittest.main()
