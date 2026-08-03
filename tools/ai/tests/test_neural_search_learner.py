import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.learner import (
    LearnerProgress,
    build_learner_optimizer,
    create_training_mix_manifest,
    learner_step,
    load_learner_checkpoint,
    save_learner_checkpoint,
)
from tools.ai.neural_search.generation import (
    advance_to_next_generation,
    initial_progress,
    run_generation_updates,
)
from tools.ai.neural_search.warmstart import initialize_model


class NeuralSearchLearnerTest(unittest.TestCase):
    def test_mixed_step_trains_policy_and_terminal_value(self):
        model = initialize_model()
        optimizer = build_learner_optimizer(model)
        information = torch.randn(4, INFORMATION_STATE_SIZE)
        mask = torch.zeros(4, ACTION_COUNT, dtype=torch.bool)
        mask[:, [3, 11]] = True
        visits = torch.zeros(3, ACTION_COUNT)
        visits[:, 3] = 0.25
        visits[:, 11] = 0.75

        metric = learner_step(
            model,
            optimizer,
            information[:1],
            mask[:1],
            torch.tensor([3]),
            information[1:],
            mask[1:],
            visits,
            torch.tensor([1.0, -1.0, 1.0]),
        )

        self.assertGreater(metric.total_loss, 0)
        self.assertGreater(metric.value_loss, 0)
        self.assertTrue(any(torch.count_nonzero(parameter) for parameter in model.value.parameters()))

    def test_training_mix_and_checkpoint_round_trip(self):
        mix = create_training_mix_manifest(
            run_manifest_sha256="0" * 64,
            demonstration_corpus_sha256="1" * 64,
            split_manifest_sha256="2" * 64,
            active_generation_manifests=[
                (1, "3" * 64),
                (2, "4" * 64),
            ],
        )
        self.assertEqual(
            [row["weight"] for row in mix["self_play"]["generations"]],
            [3 / 7, 4 / 7],
        )
        model = initialize_model()
        optimizer = build_learner_optimizer(model)
        progress = initial_progress(2)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = save_learner_checkpoint(
                Path(temporary),
                model=model,
                optimizer=optimizer,
                progress=progress,
                training_mix_sha256=mix["manifest_sha256"],
            )
            loaded, _, actual = load_learner_checkpoint(
                checkpoint,
                device=torch.device("cpu"),
                expected_training_mix_sha256=mix["manifest_sha256"],
            )
            self.assertEqual(actual, progress)
            self.assertTrue(
                all(
                    torch.equal(value, loaded.state_dict()[name])
                    for name, value in model.state_dict().items()
                )
            )

    def test_generation_progress_is_contiguous_and_counter_derived(self):
        first = initial_progress(1)
        self.assertEqual(first, LearnerProgress(1, 0, 0, 0, 0))
        completed = LearnerProgress(1, 64, 64, 32_768, 98_304)
        self.assertEqual(advance_to_next_generation(completed), initial_progress(2))
        with self.assertRaisesRegex(Exception, "inconsistent"):
            LearnerProgress(2, 0, 0, 0, 0).validate()

    def test_complete_checkpoint_can_resume_only_to_atomic_publication(self):
        model = initialize_model()
        optimizer = build_learner_optimizer(model)
        progress = LearnerProgress(1, 64, 64, 32_768, 98_304)
        corpus = SimpleNamespace(manifest={"manifest_sha256": "1" * 64})
        generation = SimpleNamespace(manifest={"manifest_sha256": "2" * 64})
        self_play = SimpleNamespace(generations={1: generation})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mix = create_training_mix_manifest(
                run_manifest_sha256="0" * 64,
                demonstration_corpus_sha256="1" * 64,
                split_manifest_sha256="3" * 64,
                active_generation_manifests=[(1, "2" * 64)],
            )
            checkpoint = save_learner_checkpoint(
                root / "checkpoint",
                model=model,
                optimizer=optimizer,
                progress=progress,
                training_mix_sha256=mix["manifest_sha256"],
            )

            result = run_generation_updates(
                run_manifest_sha256="0" * 64,
                corpus=corpus,
                self_play=self_play,
                split_manifest_sha256="3" * 64,
                output=root / "publication-resume",
                device=torch.device("cpu"),
                resume_checkpoint=checkpoint,
            )

            self.assertTrue(result["complete"])
            self.assertEqual(result["checkpoint"], checkpoint.resolve())
            self.assertEqual(result["metrics"], [])


if __name__ == "__main__":
    unittest.main()
