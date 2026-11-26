"""decision.py - how the fly chooses a ball, and how rewards teach it.

THE IDEA
    The brain's response to a ball is a vector x of spike counts, one entry
    per neuron (~139,000). We add one "readout" neuron outside the
    connectome. It has a synapse from every brain neuron, with weights w.
    Its drive when the fly looks at ball k is

        drive_k = w . x_k        (a weighted sum of the brain's spikes)

    A higher drive means "this ball looks good". The same w is used for both
    balls, so what is learned is "what a good ball looks like", not "ball 1
    is good". This is the BallValueLayer from AsTheCueFlies/scenario1.

CHOOSING (softmax + a little exploration)
    The drives are turned into probabilities with a softmax,

        p_k = exp(drive_k) / sum_j exp(drive_j)

    then mixed with a uniform choice: p <- (1 - epsilon) p + epsilon / 2.
    With epsilon = 0.05 the fly always has at least a 2.5% chance of trying
    each ball, so it never stops exploring completely. The ball is then
    drawn at random from p.

LEARNING (reward-modulated, "three-factor" rule)
    After the shot, the reward r (sugar +1, nothing 0, bitter -0.3) is
    compared with what the fly has come to expect, a running average b
    called the baseline:

        advantage = r - b
        w <- w + learning_rate * advantage * (x_chosen - sum_k p_k x_k)
        b <- b + baseline_rate * (r - b)

    In words: synapses from neurons that fired MORE for the chosen ball than
    for an average ball are strengthened when the result was better than
    expected, and weakened when it was worse. The three factors are
    pre-synaptic activity (x), which option was chosen (post-synaptic), and
    a reward signal; in the real fly, dopamine neurons in the mushroom body
    carry that kind of reward signal.

    Mathematically, (x_chosen - sum_k p_k x_k) is the gradient of
    log p_chosen with respect to w for a softmax over linear scores (the
    epsilon mixing is ignored), so this is the REINFORCE policy-gradient
    algorithm with a baseline (Williams, 1992; Sutton & Barto, 2018,
    chapter 13). Subtracting the baseline does not change the direction
    learning goes on average, but makes it far less noisy.

NORMALISING
    Spike counts are scaled to length 1 (divided by their Euclidean norm)
    before use, so a look that happened to produce more spikes overall does
    not get a bigger say just for being louder.
"""

import os
import tempfile
from pathlib import Path

import numpy as np


def normalise(counts):
    """Scale a spike-count vector to length 1 (leave all-zero vectors alone)."""
    x = np.asarray(counts, dtype=np.float32)
    norm = float(np.linalg.norm(x))       # sqrt of the sum of squares
    return x / norm if norm > 0 else x    # can't divide by 0 if nothing fired


class BallValueReadout:
    def __init__(self, n_neurons, learning_rate=3.0, epsilon=0.05, baseline_rate=0.05):
        self.n_neurons = n_neurons            # one weight per brain neuron
        self.learning_rate = learning_rate    # how big each update is
        self.epsilon = epsilon                # share of choices spread evenly (exploration)
        self.baseline_rate = baseline_rate    # how fast the expected reward catches up
        self.w = np.zeros(n_neurons, dtype=np.float32)  # a new fly has no preference
        self.baseline = 0.0                   # expected reward; starts at "nothing"
        self.shots_learned = 0                # how many updates so far

    def probabilities(self, x_hats):
        """Softmax over the balls' drives, mixed with a little exploration."""
        drive = np.array([float(self.w @ x) for x in x_hats])  # one drive per ball
        # Subtracting the biggest drive doesn't change the softmax, but stops
        # exp() overflowing when drives get large.
        z = np.exp(drive - drive.max())
        p = z / z.sum()                       # softmax: positive, sums to 1
        # Blend in a uniform choice so every ball keeps some chance.
        return (1 - self.epsilon) * p + self.epsilon / len(x_hats)

    def choose(self, p, rng):
        """Pick a ball index at random according to p."""
        return int(rng.choice(len(p), p=p))

    def learn(self, x_hats, p, chosen, reward):
        """One REINFORCE-with-baseline update. Returns the advantage."""
        advantage = reward - self.baseline    # better (+) or worse (-) than expected
        # The "average ball" the fly was looking at, weighted by its choice probabilities.
        expected = sum(pk * x for pk, x in zip(p, x_hats))
        # Move w towards the chosen ball's pattern if it went well, away if not.
        self.w += (self.learning_rate * advantage) * (x_hats[chosen] - expected).astype(np.float32)
        # Nudge the expectation 5% of the way towards this reward.
        self.baseline += self.baseline_rate * (reward - self.baseline)
        self.shots_learned += 1
        return advantage

    # -- saving and loading --------------------------------------------------
    def save(self, path):
        """Save to .npz. Written to a temporary file first and then renamed,
        so a crash mid-save can never leave a half-written file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")  # temp file in the same folder
        os.close(fd)
        np.savez_compressed(tmp, w=self.w, baseline=self.baseline,
                            shots_learned=self.shots_learned)
        os.replace(tmp, path)                 # swap it in all at once

    @classmethod
    def load_or_new(cls, path, n_neurons, **settings):
        """Carry on from a saved fly if there is one, else start a new one."""
        readout = cls(n_neurons, **settings)  # a new, untrained fly
        path = Path(path)
        if path.exists():
            saved = np.load(path)
            # The weights only make sense for a brain of the same size.
            if saved["w"].shape != (n_neurons,):
                raise SystemExit(f"{path} was saved for a different brain size. "
                                 "Move it away or use --fresh.")
            readout.w = saved["w"].astype(np.float32)
            readout.baseline = float(saved["baseline"])
            readout.shots_learned = int(saved["shots_learned"])
        return readout
