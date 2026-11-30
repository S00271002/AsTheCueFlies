import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import scenario as sc
from compare_feedback import feedback_reward
from controlled_feedback import CHOICE_SEEDS, run_drill, shot_result
from decision import BallValueReadout


class RewardTests(unittest.TestCase):
    def test_rewards_for_pots_misses_and_scratches(self):
        cases = [
            ("sugar_only", "standard", (1.0, 0.0, 0.0)),
            ("sugar_only", "all-misses", (1.0, 0.0, 0.0)),
            ("sugar_bitter", "standard", (1.0, 0.0, -0.3)),
            ("sugar_bitter", "all-misses", (1.0, -0.3, -0.3)),
        ]
        for method, rule, expected in cases:
            with self.subTest(method=method, rule=rule):
                actual = tuple(feedback_reward(method, reward, rule)
                               for reward in (sc.SUGAR, sc.NOTHING, sc.BITTER))
                self.assertEqual(actual, expected)

    def test_pooltool_fixture_distinguishes_a_clean_pot_from_a_near_miss(self):
        positions = sc.random_layout(np.random.default_rng([9071, 4]))
        scores = [shot_result(positions, sc.plan_shot(positions, ball)) for ball in sc.BALLS]
        self.assertEqual(scores[0], (sc.NOTHING, "close, but not potted"))
        self.assertEqual(scores[1][0], sc.SUGAR)


class ReadoutTests(unittest.TestCase):
    inputs = np.eye(2, dtype=np.float32)

    def test_feedback_moves_the_chosen_probability_in_the_expected_direction(self):
        for reward, direction in ((1.0, 1), (0.0, 0), (-0.3, -1)):
            with self.subTest(reward=reward):
                policy = BallValueReadout(2)
                before = policy.probabilities(self.inputs)
                np.testing.assert_array_equal(before, [0.5, 0.5])
                policy.learn(self.inputs, before, chosen=0, reward=reward)
                after = policy.probabilities(self.inputs)
                self.assertEqual(np.sign(after[0] - before[0]), direction)
                self.assertAlmostEqual(after.sum(), 1.0)

    def test_checkpoint_round_trip_preserves_the_policy_and_progress(self):
        policy = BallValueReadout(2)
        policy.learn(self.inputs, policy.probabilities(self.inputs), chosen=0, reward=1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fly.npz"
            policy.save(path)
            restored = BallValueReadout.load_or_new(path, 2)
        np.testing.assert_array_equal(restored.probabilities(self.inputs),
                                      policy.probabilities(self.inputs))
        self.assertEqual(restored.baseline, policy.baseline)
        self.assertEqual(restored.shots_learned, 1)


class ControlledDrillTests(unittest.TestCase):
    def test_scratch_learning_and_frozen_checkpoints(self):
        # Two distinct activity vectors stand in for the expensive connectome.
        inputs = np.eye(2, dtype=np.float32)
        layout = (inputs, 0, [(sc.NOTHING, "close, but not potted"), (sc.BITTER, "scratch")])
        train = [layout] * 5
        per_shot_training = None
        for interval in (1, 2):
            with self.subTest(interval=interval):
                log, checkpoints = io.StringIO(), io.StringIO()
                run_drill(SimpleNamespace(size=2), "scratch_avoidance", train, [layout],
                          csv.writer(log), csv.writer(checkpoints), interval)
                if interval == 1:
                    per_shot_training = log.getvalue()
                else:
                    self.assertEqual(log.getvalue(), per_shot_training)

                rows = list(csv.reader(checkpoints.getvalue().splitlines()))
                steps = (0, 1, 2, 3, 4, 5) if interval == 1 else (0, 2, 4, 5)
                self.assertEqual(len(rows), len(CHOICE_SEEDS) * 2 * len(steps))
                for seed in CHOICE_SEEDS:
                    for method in ("sugar_only", "sugar_bitter"):
                        series = [r for r in rows if r[1:3] == [str(seed), method]]
                        self.assertEqual(tuple(int(r[3]) for r in series), steps)
                        self.assertEqual(float(series[0][-1]), 0.5)
                        self.assertTrue(all(float(r[-2]) == 0.0 for r in series))
                        if method == "sugar_only":
                            self.assertTrue(all(float(r[-1]) == 0.5 for r in series))

                bitter_final = [float(r[-1]) for r in rows if r[2:4] == ["sugar_bitter", "5"]]
                self.assertTrue(all(rate <= 0.5 for rate in bitter_final))
                self.assertLess(float(np.mean(bitter_final)), 0.5)


if __name__ == "__main__":
    unittest.main()
