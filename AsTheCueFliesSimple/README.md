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

## Fly vs fly: a game of 8-ball (`match.py`)

Two instances of the FlyWire brain play a normal game of 8-ball against each
other, using pooltool's 8-ball rules (called shots, fouls, ball in hand, the 8
last), shown top-down in matplotlib. **No sugar, no training:** nothing is
rewarded and nothing learns, and `runs/fly.npz` is not used.

```powershell
.venv\Scripts\python.exe match.py                # one game, watched in 2D
.venv\Scripts\python.exe match.py --speed 3      # faster playback
.venv\Scripts\python.exe match.py --games 3      # three games, alternating the break
.venv\Scripts\python.exe match.py --no-watch     # no window, commentary only
.venv\Scripts\python.exe match.py --seed 7       # a different rack and brain noise
```

How a fly decides: every legal shot (one per ball it may hit, with that
ball's best pocket) is described by the same three numbers as in `run.py`
and played into its 18 water-taste neurons as 20–200 Hz. The fly looks at all
of its options at once for 100 ms and takes the one its brain responded to
most: MN9 (the proboscis motor neuron) first, then the total number of spikes
in every neuron downstream of the inputs. The two flies share the connectome
but each has its own neuron states and its own input noise.

The rules, aiming, speed and the break are not the fly's decisions. With
ball in hand, the cue ball is placed behind each ball for a straight pot and
the fly picks among those. `viewer_match.py` draws the table; each game is
logged to `runs/match_<date-time>.csv`. A game that reaches 250 shots
(`--max-shots`) goes to whoever has potted more balls.

| File | What it does |
|---|---|
| `match.py` | The two flies, the shot options, the game loop and the log |
| `viewer_match.py` | The 2D match view: table, scoreboard, the active fly's brain response per option |
