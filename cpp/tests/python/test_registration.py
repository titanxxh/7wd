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
        self.assertEqual(game.num_distinct_actions(), 4506)


if __name__ == "__main__":
    unittest.main()
