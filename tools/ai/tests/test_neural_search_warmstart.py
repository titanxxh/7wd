import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.model import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.warmstart import (
    WarmStartConfig,
    WarmStartProgress,
    build_optimizer,
    create_run_manifest,
    initialize_model,
    load_checkpoint,
    policy_parameters,
    save_checkpoint,
    warm_start_step,
)


IMAGE_ID = "sha256:" + "1" * 64


class NeuralSearchWarmStartTest(unittest.TestCase):
    def setUp(self):
        self.model = initialize_model()
        self.optimizer = build_optimizer(self.model)
        self.information = torch.randn(2, INFORMATION_STATE_SIZE)
        self.mask = torch.zeros(2, ACTION_COUNT, dtype=torch.bool)
        self.mask[:, [3, 11]] = True
        self.expert = torch.tensor([3, 11], dtype=torch.long)

    def test_frozen_optimizer_excludes_value_and_step_preserves_zero_head(self):
        optimized = {
            id(parameter)
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(optimized, {id(parameter) for parameter in policy_parameters(self.model)})
        self.assertFalse(any(id(parameter) in optimized for parameter in self.model.value.parameters()))

        metric = warm_start_step(
            self.model,
            self.optimizer,
            self.information,
            self.mask,
            self.expert,
        )

        self.assertGreater(metric.loss, 0)
        self.assertGreater(metric.gradient_norm, 0)
        self.assertTrue(
            all(torch.count_nonzero(parameter) == 0 for parameter in self.model.value.parameters())
        )

    def test_checkpoint_round_trip_binds_progress_and_payload_hashes(self):
        warm_start_step(
            self.model,
            self.optimizer,
            self.information,
            self.mask,
            self.expert,
        )
        run_manifest = create_run_manifest(
            rapid_run_manifest_sha256="0" * 64,
            corpus_manifest_sha256="2" * 64,
            runtime_image_id=IMAGE_ID,
            device="cpu",
            use_bfloat16=False,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = save_checkpoint(
                root,
                model=self.model,
                optimizer=self.optimizer,
                progress=WarmStartProgress(1, WarmStartConfig().batch_size),
                run_manifest_sha256=run_manifest["manifest_sha256"],
            )
            loaded, optimizer, progress = load_checkpoint(
                checkpoint,
                device=torch.device("cpu"),
                run_manifest_sha256=run_manifest["manifest_sha256"],
            )

            self.assertEqual(progress.step, 1)
            self.assertTrue(
                all(
                    torch.equal(value, loaded.state_dict()[name])
                    for name, value in self.model.state_dict().items()
                )
            )
            self.assertEqual(len(optimizer.state), len(self.optimizer.state))


if __name__ == "__main__":
    unittest.main()
