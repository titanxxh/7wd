import json
import unittest

import pyspiel


class RegistrationTest(unittest.TestCase):
    def test_game_registration_contract(self):
        game = pyspiel.load_game("seven_wonders_duel")
        game_type = game.get_type()

        self.assertEqual(game_type.short_name, "seven_wonders_duel")
        self.assertEqual(game_type.long_name, "7 Wonders Duel")
        self.assertEqual(
            game_type.dynamics, pyspiel.GameType.Dynamics.SEQUENTIAL
        )
        self.assertEqual(
            game_type.chance_mode,
            pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
        )
        self.assertEqual(
            game_type.information,
            pyspiel.GameType.Information.IMPERFECT_INFORMATION,
        )
        self.assertEqual(game_type.utility, pyspiel.GameType.Utility.ZERO_SUM)
        self.assertEqual(
            game_type.reward_model, pyspiel.GameType.RewardModel.TERMINAL
        )
        self.assertEqual(game_type.min_num_players, 2)
        self.assertEqual(game_type.max_num_players, 2)
        self.assertTrue(game_type.provides_information_state_string)
        self.assertTrue(game_type.provides_information_state_tensor)
        self.assertTrue(game_type.provides_observation_string)
        self.assertTrue(game_type.provides_observation_tensor)
        self.assertEqual(game.num_players(), 2)
        self.assertEqual(game.num_distinct_actions(), 4512)

    def test_initial_chance_state_round_trip_and_projections(self):
        game = pyspiel.load_game("seven_wonders_duel")
        state = game.new_initial_state()

        self.assertFalse(state.is_terminal())
        self.assertEqual(state.current_player(), pyspiel.PlayerId.CHANCE)
        self.assertEqual(state.legal_actions(), list(range(16)))
        self.assertEqual(
            state.chance_outcomes(), [(slot, 1.0 / 16) for slot in range(16)]
        )
        self.assertEqual(state.returns(), [0.0, 0.0])
        self.assertEqual(game.max_game_length(), 512)
        self.assertEqual(game.max_chance_nodes_in_history(), 512)
        self.assertEqual(game.max_history_length(), 1024)
        self.assertEqual(game.max_chance_outcomes(), 25)

        serialized = state.serialize()
        restored = game.deserialize_state(serialized)
        self.assertEqual(restored.serialize(), serialized)
        state_schema = json.loads(serialized)["state_schema_hash"]
        for player in range(2):
            observation = json.loads(restored.observation_string(player))
            information = json.loads(
                restored.information_state_string(player)
            )
            self.assertEqual(observation["schema_hash"], state_schema)
            self.assertEqual(information["schema_hash"], state_schema)
            self.assertEqual(
                restored.observation_tensor(player),
                state.observation_tensor(player),
            )
            self.assertEqual(
                restored.information_state_tensor(player),
                state.information_state_tensor(player),
            )

    def test_information_state_resampling_contract(self):
        game = pyspiel.load_game("seven_wonders_duel")
        state = game.new_initial_state()
        while state.is_chance_node():
            state.apply_action(state.chance_outcomes()[0][0])

        player = state.current_player()
        calls = 0

        def rng():
            nonlocal calls
            calls += 1
            return 0.625

        sampled = state.resample_from_infostate(player, rng)
        self.assertEqual(calls, 1)
        self.assertEqual(sampled.current_player(), player)
        self.assertEqual(sampled.legal_actions(), state.legal_actions())
        self.assertEqual(
            sampled.information_state_string(player),
            state.information_state_string(player),
        )
        self.assertEqual(
            sampled.information_state_tensor(player),
            state.information_state_tensor(player),
        )

        with self.assertRaises(ValueError):
            state.resample_from_infostate(1 - player, lambda: 0.5)
        with self.assertRaises(ValueError):
            state.resample_from_infostate(player, lambda: 1.0)


if __name__ == "__main__":
    unittest.main()
