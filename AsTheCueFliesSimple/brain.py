"""brain.py - load the fly brain once, then let it "look" at the table.

WHAT THIS FILE DOES
    `FlyBrain` loads the FlyWire connectome into the model from fly_model.py
    and offers one method, `look()`. You give it firing rates for a small
    set of sensory neurons; it runs the whole brain for a short time and
    returns how many times every neuron fired. Those spike counts are the
    brain's "response" to what it was shown, and they are what the decision
    layer (decision.py) learns from.

WHY WATER NEURONS?
    A fly has no neurons for pool tables. We need some real sensory neurons
    to carry information into the brain, so we borrow the fly's water-taste
    gustatory receptor neurons (GRNs). They are a good choice because they
    are real input neurons at the edge of the brain, and they are a
    different taste from sugar and bitter, which is what the original
    project uses for reward and punishment. The IDs below are the
    labellar water-sensing GRNs on the right side of the brain, as listed
    for Figure 4a in the Shiu et al. (2024) code (figures.ipynb in
    external/fly-brain/code/paper-phil-drosophila).

    We use 9 of them: 3 neurons for each of the 3 things the fly is told
    about a ball (see scenario.look_rates).

THE CONNECTOME IS NEVER CHANGED
    Nothing in this file changes a synapse. The same brain answers every
    question; learning happens only in the decision layer.
"""

from pathlib import Path

import numpy as np
import pyarrow  # noqa: F401  Import before torch (avoids a libarrow clash).
import torch

from fly_model import DT, MODEL_PARAMS, TorchModel, get_hash_tables, get_weights

DATA = Path(__file__).resolve().parent / "data"          # the data/ folder next to this file
NEURON_FILE = DATA / "2025_Completeness_783.csv"         # one row per neuron
CONNECTION_FILE = DATA / "2025_Connectivity_783.parquet"  # one row per connected pair

# Water-sensing gustatory receptor neurons (FlyWire IDs). The first 9 of the
# 18 listed in the paper's code.
WATER = [
    720575940612950568, 720575940631898285, 720575940606002609,
    720575940612579053, 720575940622902535, 720575940616177458,
    720575940660292225, 720575940622486922, 720575940613786774,
]


class FlyBrain:
    def __init__(self, input_ids=WATER, n_parallel=2, device=None):
        """Load the connectome and build the model.

        input_ids:  FlyWire IDs of the neurons we stimulate.
        n_parallel: how many independent copies of the brain run side by
                    side (one per ball, so the fly looks at both at once).
        device:     "cuda" (NVIDIA GPU) or "cpu". Picks the GPU if PyTorch
                    can see one.
        """
        # Use the GPU when PyTorch can see one; otherwise the (much slower) CPU.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Brain device: {self.device}")

        # FlyWire ID (an 18-digit number) -> row number in every tensor.
        flyid_to_index, _ = get_hash_tables(str(NEURON_FILE))

        # The sparse weight matrix W[post, pre]. The first run builds it and
        # caches weight_coo.pkl / weight_csr.pkl in data/; later runs just
        # load it. .to(device) copies it onto the GPU.
        weights = get_weights(str(CONNECTION_FILE), str(NEURON_FILE), str(DATA),
                              csr=True).to(device=self.device)
        self.size = weights.shape[0]          # number of neurons
        print(f"Loaded the connectome: {self.size:,} neurons")

        # Translate the input neurons' FlyWire IDs into tensor indices. Stop
        # with a clear error if any is missing, rather than silently
        # stimulating nothing.
        missing = [i for i in input_ids if i not in flyid_to_index]
        if missing:
            raise SystemExit(f"These input neurons are not in the connectome: {missing}")
        self.inputs = [flyid_to_index[i] for i in input_ids]
        self.n_parallel = n_parallel

        # The whole-brain model. batch = n_parallel independent copies.
        # exc_indices = the neurons we stimulate (they get no refractory period).
        self.model = TorchModel(
            batch=n_parallel, size=self.size, dt=DT, params=MODEL_PARAMS,
            weights=weights, exc_indices=self.inputs, device=self.device,
        )

    def look(self, input_rates_hz, duration_ms, seed):
        """Stimulate the input neurons and record the whole brain's response.

        input_rates_hz: array of shape (n_parallel, len(inputs)). Row k is
                        what brain copy k is shown, in Hz per input neuron.
        duration_ms:    how long to run (100 ms = 1,000 steps).
        seed:           seeds the Poisson input, so a shot can be replayed.

        Returns an array of shape (n_parallel, size): spikes per neuron.
        Every call starts from a fresh, resting brain, so one look cannot
        leak into the next.
        """
        # Input rate for every neuron in every brain copy: 0 Hz everywhere...
        rates = torch.zeros(self.n_parallel, self.size, device=self.device)
        # ...except the input neurons, which get the rates we were given.
        rates[:, self.inputs] = torch.as_tensor(
            np.asarray(input_rates_hz), dtype=torch.float32, device=self.device)

        # A seeded random number generator for the Poisson input spikes, so
        # the same seed always gives exactly the same brain activity.
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))

        state = self.model.state_init()   # fresh brain: (conductance, delay_buffer, spikes, v, refrac)
        counts = torch.zeros(self.n_parallel, self.size, device=self.device)  # spike tally
        steps = int(round(duration_ms / DT))  # 100 ms / 0.1 ms = 1,000 steps

        with torch.no_grad():             # no gradients needed: we never back-propagate
            for _ in range(steps):
                # One 0.1 ms step of the whole brain; returns the new state.
                state = self.model(rates, *state, generator=generator)
                counts += state[2]        # state[2] = this step's spikes (1.0 = fired)

        return counts.cpu().numpy()       # copy back from the GPU as a NumPy array
