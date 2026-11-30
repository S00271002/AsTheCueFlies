# AsTheCueFlies (simple version)

A simulated fruit-fly brain (the FlyWire connectome, run with the Shiu et al. 2024
neuron model) learns which of two pool balls to go for. pooltool plays the shots.
There's a fast training mode, a 2D top-down watch mode and a 3D watch mode.

## Files

| File | What it does |
|---|---|
| `run.py` | Entry point and the training loop (look → choose → shoot → taste → learn → log) |
| `viewer2d.py` | The 2D top-down shot viewer (matplotlib), used by `--watch` |
| `scenario.py` | Table layout, what the fly is shown, shot planning, pooltool simulation, reward |
| `brain.py` | Loads the connectome once; `look()` runs the brain and returns spike counts |
| `decision.py` | The readout neuron: softmax choice and the reward-driven learning rule |
| `fly_model.py` | The neuron model, copied from the Eon Systems fly-brain repo (GPL v2) |
| `data/` | `2025_Completeness_783.csv` (neurons), `2025_Connectivity_783.parquet` (synapses) |
| `runs/` | Created on the first run (`--out` picks another folder): `fly.npz` (the trained fly), `shots.csv` (one row per shot) |

## Setup (Windows, PowerShell, in this folder)

```powershell
C:\Python313\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# PyTorch with CUDA for an NVIDIA GPU (check pytorch.org for the current command):
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -c "import pooltool, torch; print('ok', torch.cuda.is_available())"
```

The last line should print `ok True`. Calling `.venv\Scripts\python.exe` directly
means you never need to activate the environment. (If you do activate it with
`.venv\Scripts\Activate.ps1`, plain `python` works too.)

Without a CUDA build, PyTorch falls back to the CPU. That works but is much slower.

## Run

```powershell
.venv\Scripts\python.exe run.py                    # fast training until Ctrl+C
.venv\Scripts\python.exe run.py --shots 500        # fast training, 500 shots
.venv\Scripts\python.exe run.py --watch            # watch in 2D (top-down); still learns
.venv\Scripts\python.exe run.py --watch --speed 3  # 2D, three times faster
.venv\Scripts\python.exe run.py --3d               # watch in pooltool's 3D viewer (Esc = next shot)
.venv\Scripts\python.exe run.py --fresh            # start a new fly (the old one is kept as a backup)
```

Closing the 2D window, or pressing Ctrl+C, stops the run and saves the fly.

The first run builds `data/weight_coo.pkl` and `data/weight_csr.pkl`, so it's
slower. If PyTorch is upgraded and loading fails, delete those two files.

## Is it learning?

Watch the `success(last 50)` figure, or plot `success_rate_last_50` from
`runs/shots.csv`. A fly that picks a ball at random still pots some shots,
so compare it with a fly that never learns, on the same layouts:

```powershell
.venv\Scripts\python.exe run.py --shots 1000 --seed 1 --out runs
.venv\Scripts\python.exe run.py --shots 1000 --seed 1 --out runs_control --learning-rate 0
```

## Compare sugar and bitter feedback

```powershell
.venv\Scripts\python.exe compare_feedback.py --out runs_feedback
```

The default experiment trains both methods from fresh weights for 100 shots
with each of five matched seeds. Both methods reward clean pots. Sugar-only
scores every other outcome zero. Sugar plus bitter scores every other
outcome −0.3. Pass `--bitter-rule standard` to reproduce the simulator's
selective penalties, which leave close misses neutral.
The methods share each training layout, neural response, and choice draw.

Every 20 training shots, both policies are evaluated with frozen weights on
the same 100 held-out layouts. The expected clean-pot rate weights the
simulated outcome of each available shot by its selection probability.
The new output directory holds per-shot training and evaluation CSVs,
final readout weights, and the experiment settings.

## Validate learning on controlled layouts

```powershell
.venv\Scripts\python.exe controlled_feedback.py --out runs_controlled
```

The clean-pot drill uses a relative pocket-distance cue and accepts only
layouts where the nearer shot pots and the other misses. The scratch drill
compares an ordinary near miss with deliberately aiming the cue ball at an
unobstructed pocket. Both shots in the scratch drill score zero in the
sugar-only method. With bitter feedback, a scratch scores −0.3 and the safe
miss stays neutral.

The drills are positive controls with explicit geometry cues. Pooltool
verifies both actions on each layout. Every batch counterbalances which
option has the preferred cue. Five choice seeds share the verified layouts
and neural inputs, and frozen checkpoints are scored every ten shots on a
separate layout bank. The CSVs retain the layouts, plans, action outcomes
and policy probabilities. Use `--interval 1` to record frozen evaluation
after every training shot, including the untrained baseline.

## Automated tests

Double-click `run-tests.bat` at the repository root or run
`./run-tests.bat` in PowerShell. It runs both suites. For a different Python
environment, pass its executable path as the first argument.

To run either suite directly, use the project's Python environment and run
one of these commands from the repository root:

```powershell
python -B -m unittest discover -s AsTheCueFliesSimple -v
python -B -m unittest discover -s FlyVsFlyPool -v
```

The training tests check the reward rules, readout updates, checkpoint
loading, frozen evaluation, and a real pooltool pot-and-miss fixture. The
game tests check shot selection, ball-in-hand placement, and seeded breaks.
Both suites run without PyTorch, a GPU, or a viewer window.

## Fly vs fly: a game of 8-ball

The 8-ball demo and setup instructions are in [FlyVsFlyPool](../FlyVsFlyPool/README.md).
