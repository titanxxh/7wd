import unittest
from collections import Counter

from tools.ai.neural_search.sampling import (
    DemonstrationGame,
    DemonstrationSampler,
    SelfPlayWindowSampler,
    active_generation_weights,
    learner_batch_composition,
)
from tools.ai.neural_search.split import (
    CONSUMED_LEGACY_HOLDOUT,
    LEGACY_TRAIN,
    PREVIOUSLY_UNSEEN,
    GroupProfile,
    SplitError,
    create_split_manifest,
    freeze_demonstration_split,
)
from tools.ai.neural_search.actor_sweep import select_actor_count


def profile(index, exposure):
    games = 1 + index % 5
    samples = games * (80 + index % 71)
    terminal = ("civilian", "military", "political", "scientific")[index % 4]
    ages = {
        "0": samples // 16,
        "1": samples * 6 // 16,
        "2": samples * 6 // 16,
    }
    ages["3"] = samples - sum(ages.values())
    family_a = samples * ((index % 7) + 1) // 10
    families = {f"family-{index % 41:02d}": family_a, "common": samples - family_a}
    low = ("1800-1899", "1900-1999", "2000-2099", "2100+")[index % 4]
    high = ("1900-1999", "2000-2099", "2100+", "2100+")[index % 4]
    return GroupProfile(
        group_id=f"group-{index:04d}",
        exposure=exposure,
        game_ids=tuple(f"game-{index:04d}-{game:02d}" for game in range(games)),
        samples=samples,
        terminal_games=((terminal, games),),
        elo_games=((f"high:{high}", games), (f"low:{low}", games)),
        ages=tuple(sorted(ages.items())),
        action_families=tuple(sorted(families.items())),
    )


def frozen_profiles():
    result = []
    for index in range(521):
        if index < 138:
            exposure = LEGACY_TRAIN
        elif index < 156:
            exposure = CONSUMED_LEGACY_HOLDOUT
        else:
            exposure = PREVIOUSLY_UNSEEN
        result.append(profile(index, exposure))
    return tuple(result)


class DemonstrationSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = frozen_profiles()
        cls.split = freeze_demonstration_split(cls.profiles)

    def test_frozen_split_is_deterministic_group_closed_and_457_64(self):
        repeated = freeze_demonstration_split(self.profiles)

        self.assertEqual(repeated, self.split)
        self.assertEqual(len(self.split.train_group_ids), 457)
        self.assertEqual(len(self.split.recovery_heldout_group_ids), 64)
        self.assertFalse(
            set(self.split.train_group_ids) & set(self.split.recovery_heldout_group_ids)
        )
        exposure = {item.group_id: item.exposure for item in self.profiles}
        self.assertEqual(
            {exposure[group] for group in self.split.recovery_heldout_group_ids},
            {PREVIOUSLY_UNSEEN},
        )

    def test_manifest_binds_source_and_marks_heldout_unread(self):
        manifest = create_split_manifest(
            self.profiles,
            self.split,
            source_audit_manifest_sha256="1" * 64,
            source_dataset_sha256="2" * 64,
        )

        self.assertEqual(manifest["cross_partition_group_leakage"], 0)
        self.assertFalse(manifest["selection"]["sample_payloads_read"])
        self.assertFalse(
            manifest["recovery_supervised_heldout"]["sample_payloads_read"]
        )
        self.assertFalse(
            manifest["recovery_supervised_heldout"][
                "strength_selection_or_go_no_go_eligible"
            ]
        )
        self.assertEqual(len(manifest["manifest_sha256"]), 64)

    def test_exposure_count_drift_is_rejected(self):
        changed = list(self.profiles)
        changed[-1] = profile(520, LEGACY_TRAIN)
        with self.assertRaisesRegex(SplitError, "exposure counts changed"):
            freeze_demonstration_split(changed)


class DemonstrationSamplerTest(unittest.TestCase):
    def setUp(self):
        self.games = (
            DemonstrationGame("a", "a0", 2),
            DemonstrationGame("b", "b0", 3),
            DemonstrationGame("b", "b1", 5),
            DemonstrationGame("c", "c0", 7),
            DemonstrationGame("c", "c1", 11),
            DemonstrationGame("c", "c2", 13),
        )

    def test_counter_sampler_is_deterministic_and_samples_three_levels(self):
        first = DemonstrationSampler(self.games).sample_batch(0, 10_000)
        second = DemonstrationSampler(reversed(self.games)).sample_batch(0, 10_000)

        self.assertEqual(first, second)
        groups = Counter(reference.group_id for reference in first)
        self.assertLess(max(groups.values()) - min(groups.values()), 250)
        by_group = {game.game_id: game for game in self.games}
        self.assertTrue(
            all(
                0 <= reference.decision_offset < by_group[reference.game_id].decisions
                for reference in first
            )
        )

    def test_batch_mix_and_recent_generation_window_are_frozen(self):
        self.assertEqual(learner_batch_composition(2048), (512, 1536))
        self.assertEqual(
            active_generation_weights((1, 2, 3, 4, 5)),
            ((5, 0.4), (4, 0.3), (3, 0.2), (2, 0.1)),
        )
        self.assertEqual(active_generation_weights((1,)), ((1, 1.0),))
        self.assertEqual(active_generation_weights((1, 2)), ((2, 4 / 7), (1, 3 / 7)))

        sampler = SelfPlayWindowSampler(
            {
                1: ((0, 5),),
                2: ((0, 7),),
                3: ((0, 11),),
                4: ((0, 13),),
                5: ((0, 17),),
            }
        )
        repeated = SelfPlayWindowSampler(
            {5: ((0, 17),), 4: ((0, 13),), 3: ((0, 11),), 2: ((0, 7),), 1: ((0, 5),)}
        )
        first = sampler.sample_batch(0, 1000)
        self.assertEqual(first, repeated.sample_batch(0, 1000))
        self.assertEqual({reference.generation for reference in first}, {2, 3, 4, 5})
        self.assertTrue(all(reference.row >= 0 for reference in first))

    def test_actor_knee_selects_smallest_near_optimal_stable_count(self):
        rows = [
            {"actor_count": 8, "games_per_second": 1.0, "stable": True},
            {"actor_count": 12, "games_per_second": 1.04, "stable": True},
            {"actor_count": 16, "games_per_second": 1.03, "stable": True},
        ]
        self.assertEqual(select_actor_count(rows), 8)
        rows[1]["games_per_second"] = 1.06
        rows[2]["games_per_second"] = 1.20
        self.assertEqual(select_actor_count(rows), 16)


if __name__ == "__main__":
    unittest.main()
