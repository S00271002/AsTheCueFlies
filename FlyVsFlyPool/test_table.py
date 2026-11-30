import unittest
from unittest.mock import patch

import numpy as np

import table


class ShotSelectionTests(unittest.TestCase):
    def setUp(self):
        # Isolate one side pocket so a blocked shot has no alternative pot.
        self.y = table.LENGTH / 2
        self.positions = {
            table.CUE: np.array([0.7, self.y]),
            "1": np.array([0.4, self.y]),
        }
        self.enterContext(patch.object(table, "POCKETS", {
            "side": np.array([0.0, self.y]),
        }))

    def test_clear_straight_pot(self):
        [shot] = table.list_options(self.positions, ["1"], ball_in_hand=False)

        self.assertEqual(shot["ball"], "1")
        self.assertEqual(shot["pocket"], "side")
        self.assertFalse(shot["safety"])
        self.assertAlmostEqual(shot["aim"], 180.0)
        self.assertAlmostEqual(shot["numbers"][1], 1.0)
        self.assertGreater(shot["speed"], 0)

    def test_blocked_pot_offers_a_safety_on_the_legal_ball(self):
        self.positions["2"] = np.array([0.2, self.y])

        [shot] = table.list_options(self.positions, ["1"], ball_in_hand=False)

        self.assertEqual(shot["ball"], "1")
        self.assertTrue(shot["safety"])

    def test_ball_in_hand_places_cue_for_a_straight_pot(self):
        old_cue = np.array([0.2, self.y + 0.2])
        self.positions[table.CUE] = old_cue.copy()

        [shot] = table.list_options(self.positions, ["1"], ball_in_hand=True)

        self.assertFalse(shot["safety"])
        self.assertTrue(table.free_spot(self.positions, shot["cue_xy"]))
        self.assertGreater(shot["cue_xy"][0], self.positions["1"][0])
        self.assertAlmostEqual(shot["cue_xy"][1], self.y)
        np.testing.assert_array_equal(self.positions[table.CUE], old_cue)

    def test_seeded_break_aims_at_front_ball(self):
        x = table.WIDTH / 2
        positions = {
            table.CUE: np.array([x, 0.3]),
            "1": np.array([x, 1.1]),
            "2": np.array([x, 1.2]),
        }

        shot = table.break_shot(positions, np.random.default_rng(7))

        self.assertEqual(shot, table.break_shot(positions, np.random.default_rng(7)))
        self.assertEqual(shot["ball"], "1")
        self.assertLessEqual(abs(shot["aim"] - 90), 0.4)
