"""match.py - two FlyWire fly brains play each other at 8-ball.

    python match.py                   # one game, watched in 2D (matplotlib)
    python match.py --speed 3         # ...three times faster
    python match.py --games 3         # three games; the break alternates
    python match.py --no-watch        # no window, just the commentary
    python match.py --seed 7          # a different rack and different brain noise

NO SUGAR, NO TRAINING
    Nothing here learns and nothing is rewarded. There is no readout layer
    with weights (decision.py and runs/fly.npz are not used). Each fly is a
    plain copy of the FlyWire connectome running the Shiu et al. (2024)
    neuron model (fly_model.py), and it decides using only how its own
    neurons respond.

TWO INSTANCES
    "Fly A" and "Fly B" are two separate brain instances. They share the
    connectome's weight matrix (it is identical and never changes, and
    loading it once saves ~600 MB of GPU memory), but each has its own
    neuron states and its own random number stream for the Poisson input
    spikes. So the two flies are wired the same, but their brains are noisy
    independently and they can decide differently in the same position.

HOW A FLY CHOOSES A SHOT
    1. Every legal shot is listed (scenario.py does the geometry): one per
       ball the fly may hit, each with its best pocket.
    2. Each shot is described by the same 3 numbers as in run.py
       (near_pocket, straight, near_cue, each 0..1), turned into firing
       rates of 20..200 Hz on the fly's water-taste neurons. All 18
       labellar water GRNs from the Shiu et al. code are used here, 6 per
       number, because 9 barely reach any neuron beyond themselves.
    3. The fly "looks" at all its options at once (one brain copy per
       option, 100 ms each) and the spikes are counted.
    4. It takes the option its brain responded to most:
         a. most spikes in MN9, the proboscis motor neuron (the fly's own
            "I want to drink this" output), then
         b. most spikes in all the other neurons downstream of the inputs.
       Remaining ties are broken at random.
    No weights, no learning. The only thing that changes between the two
    flies is noise.

WHAT THE FLY DOES NOT DECIDE
    The rules are pooltool's 8-ball ruleset (called shots, fouls, ball in
    hand, the 8 last). The aim and speed for a chosen ball come from
    scenario.plan_shot, as in run.py. The break is a fixed hard shot at the
    apex ball. With ball in hand, the cue ball is put down behind each
    ball for a straight pot, and the fly picks which of those it prefers.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import pooltool as pt
from pooltool.ruleset.datatypes import BallInHandOptions
from pooltool.ruleset.eight_ball import BallGroup

import scenario as sc
from brain import FlyBrain, NEURON_FILE
from fly_model import DT, MODEL_PARAMS, TorchModel, get_hash_tables

HERE = Path(__file__).resolve().parent
LOOK_MS = 100.0           # how long a fly looks at its options (ms of brain time)
MAX_SHOTS = 250           # a game that runs this long is settled on balls potted

# All 18 labellar water-sensing GRNs listed for Figure 4a in the Shiu et al.
# code (brain.WATER is the first 9 of these).
WATER_18 = [
    720575940612950568, 720575940631898285, 720575940606002609, 720575940612579053,
    720575940622902535, 720575940616177458, 720575940660292225, 720575940622486922,
    720575940613786774, 720575940629852866, 720575940625861168, 720575940613996959,
    720575940617857694, 720575940644965399, 720575940625203504, 720575940630553415,
    720575940635172191, 720575940634796536,
]
MN9 = 720575940660219265  # proboscis motor neuron (left MN9 in the Shiu et al. code)
FEATURES = ("near_pocket", "straight", "near_cue")

SOLIDS, STRIPES = BallGroup.SOLIDS.balls, BallGroup.STRIPES.balls


# ---------------------------------------------------------------------------
# The two flies
# ---------------------------------------------------------------------------
class Fly(FlyBrain):
    """One fly brain instance. Uses FlyBrain.look() unchanged; only the
    loading is different, so two flies can share one weight matrix."""

    def __init__(self, name, weights, flyid_to_index, device, seed):
        # Deliberately not calling FlyBrain.__init__ (that would load the
        # connectome again). Set the attributes look() needs instead.
        self.name = name
        self.device = device
        self.weights = weights
        self.size = weights.shape[0]
        self.inputs = [flyid_to_index[i] for i in WATER_18]
        self.mn9 = flyid_to_index[MN9]
        self.rng = np.random.default_rng(seed)   # this fly's own noise
        self.n_parallel = 0
        self.model = None

    def look(self, input_rates_hz, duration_ms, seed):
        n = len(input_rates_hz)
        if n != self.n_parallel:
            # One brain copy per option. The model holds no weights of its
            # own, so rebuilding it for a different number of options is cheap.
            self.n_parallel = n
            self.model = TorchModel(batch=n, size=self.size, dt=DT, params=MODEL_PARAMS,
                                    weights=self.weights, exc_indices=self.inputs,
                                    device=self.device)
        return super().look(input_rates_hz, duration_ms, seed)

    def choose(self, options, look_ms):
        """Show the brain every option at once and pick the one it
        responded to most. Returns (index, mn9 spikes, downstream spikes)."""
        rates = np.array([fly_rates(o["features"]) for o in options])
        counts = self.look(rates, look_ms, seed=int(self.rng.integers(2**31)))
        mn9 = counts[:, self.mn9]
        downstream = counts.sum(axis=1) - counts[:, self.inputs].sum(axis=1)
        # Highest MN9 first, then highest downstream count, then random.
        order = np.lexsort((self.rng.random(len(options)), downstream, mn9))
        return int(order[-1]), mn9.astype(int), downstream.astype(int)


def load_flies(seed):
    """Load the connectome once and make two fly instances from it."""
    probe = FlyBrain(input_ids=WATER_18, n_parallel=1)   # loads the weights
    flyid_to_index, _ = get_hash_tables(str(NEURON_FILE))
    if MN9 not in flyid_to_index:
        raise SystemExit("MN9 is not in this connectome version.")
    weights = probe.model.weights
    return [Fly("Fly A", weights, flyid_to_index, probe.device, [seed, 1]),
            Fly("Fly B", weights, flyid_to_index, probe.device, [seed, 2])]


def fly_rates(features):
    """18 firing rates: 6 water GRNs per feature, 20 Hz (bad) to 200 Hz (good)."""
    rates = []
    for name in FEATURES:
        rates += [sc.LOW_HZ + (sc.HIGH_HZ - sc.LOW_HZ) * features[name]] * 6
    return rates


# ---------------------------------------------------------------------------
# Table geometry (built on scenario.py)
# ---------------------------------------------------------------------------
def on_table(system):
    """{ball id: xy} for every ball still on the table."""
    return {bid: np.array(b.state.rvw[0][:2], dtype=float)
            for bid, b in system.balls.items() if b.state.s != pt.constants.pocketed}


def features_for(positions, ball, pocket):
    """The same three 0..1 numbers as scenario.ball_features, for any pocket."""
    cue, xy, pxy = positions[sc.CUE], positions[ball], sc.POCKETS[pocket]
    return {
        "near_pocket": float(np.clip(1 - np.linalg.norm(pxy - xy) / 1.0, 0, 1)),
        "straight": max(0.0, math.cos(math.radians(sc.cut_angle(cue, xy, pxy)))),
        "near_cue": float(np.clip(1 - np.linalg.norm(xy - cue) / 2.0, 0, 1)),
    }


def nearest_pocket(xy):
    return min(sc.POCKETS, key=lambda p: np.linalg.norm(sc.POCKETS[p] - xy))


def free_spot(positions, xy):
    """True if a cue ball at xy is on the cloth and touches no other ball."""
    m = sc.R + 0.01
    if not (m < xy[0] < sc.WIDTH - m and m < xy[1] < sc.LENGTH - m):
        return False
    return all(np.linalg.norm(xy - p) > 2.2 * sc.R
               for k, p in positions.items() if k != sc.CUE)


def ball_in_hand_spot(positions, ball):
    """Put the cue ball behind `ball` for a straight pot, or None."""
    for pocket in sorted(sc.POCKETS, key=lambda p: np.linalg.norm(sc.POCKETS[p] - positions[ball])):
        direction = sc.unit(sc.POCKETS[pocket] - positions[ball])
        ghost = sc.ghost_ball(positions[ball], sc.POCKETS[pocket])
        for back in (0.25, 0.4, 0.15):
            xy = ghost - back * direction
            if not free_spot(positions, xy):
                continue
            trial = dict(positions, **{sc.CUE: xy})
            if sc.best_pocket(trial, ball) is not None:
                return xy
    return None


def any_free_spot(positions, rng):
    """Somewhere free for the cue ball (last resort)."""
    for _ in range(500):
        xy = np.array([rng.uniform(0.1, sc.WIDTH - 0.1), rng.uniform(0.1, sc.LENGTH - 0.1)])
        if free_spot(positions, xy):
            return xy
    return np.array([sc.WIDTH / 2, sc.LENGTH / 4])


def list_options(positions, hittable, ball_in_hand, rng):
    """Every shot the fly may choose from.

    Each option: ball, pocket, the cue-ball spot (moved only with ball in
    hand), the plan (aim and speed) and the 3 features the fly is shown.
    If no ball has a clear pot, every legal ball is offered as a "safety":
    hit it full in the face and hope.
    """
    legal = [b for b in hittable if b in positions]
    options = []
    for ball in legal:
        pos = positions
        if ball_in_hand:
            spot = ball_in_hand_spot(positions, ball)
            if spot is None:
                continue
            pos = dict(positions, **{sc.CUE: spot})
        pocket = sc.best_pocket(pos, ball)
        if pocket is None:
            continue
        options.append({"ball": ball, "pocket": pocket, "cue_xy": pos[sc.CUE],
                        "plan": sc.plan_shot(pos, ball), "safety": False,
                        "features": features_for(pos, ball, pocket)})
    if options:
        return options

    # Nothing pottable: safeties (with ball in hand, from a free spot).
    if ball_in_hand:
        positions = dict(positions, **{sc.CUE: any_free_spot(positions, rng)})
    cue = positions[sc.CUE]
    for ball in legal:
        xy, pocket = positions[ball], nearest_pocket(positions[ball])
        phi = math.degrees(math.atan2(xy[1] - cue[1], xy[0] - cue[0])) % 360
        options.append({"ball": ball, "pocket": pocket, "cue_xy": cue,
                        "plan": {"target": ball, "pocket": pocket, "phi": phi, "V0": 2.0},
                        "safety": True, "features": features_for(positions, ball, pocket)})
    return options


def break_plan(positions, rng):
    """A fixed hard break at the apex (front) ball, with a hair of jitter."""
    cue = positions[sc.CUE]
    apex = min((k for k in positions if k != sc.CUE), key=lambda k: positions[k][1])
    xy = positions[apex]
    phi = math.degrees(math.atan2(xy[1] - cue[1], xy[0] - cue[0])) + rng.uniform(-0.4, 0.4)
    return {"target": apex, "pocket": None, "phi": phi % 360, "V0": 7.0}


def group_name(hittable):
    try:
        return {BallGroup.SOLIDS: "solids", BallGroup.STRIPES: "stripes",
                BallGroup.EIGHT: "the 8", BallGroup.UNDECIDED: "open table"}[BallGroup.get(tuple(hittable))]
    except KeyError:
        return "?"


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------
LOG_COLUMNS = ["game", "shot", "fly", "target_group", "ball_in_hand", "options", "chosen_ball",
               "pocket", "safety", "mn9_spikes", "downstream_spikes", "speed_mps",
               "potted", "legal", "reason", "turn_over", "brain_seconds"]


def play_game(game_no, flies, breaker, args, view, log):
    """Play one game. Returns the winning fly's name, or None for a draw."""
    rng = np.random.default_rng([args.seed, game_no])
    np.random.seed((args.seed * 1000 + game_no) % 2**32)   # pooltool's rack jitter uses np.random
    table = pt.Table.default()
    balls = pt.get_rack(pt.GameType.EIGHTBALL, table)
    system = pt.System(table=table, balls=balls, cue=pt.Cue(cue_ball_id=sc.CUE))
    pt.ruleset.respot(system, sc.CUE, sc.WIDTH / 2, sc.LENGTH / 4)   # head string

    order = [flies[breaker], flies[1 - breaker]]
    by_name = {f.name: f for f in order}
    game = pt.get_ruleset(pt.GameType.EIGHTBALL)(players=[pt.Player(f.name) for f in order])
    groups = {f.name: "open table" for f in order}   # for the scoreboard

    print(f"\n=== Game {game_no}: {order[0].name} breaks ===")
    shot_no = 0
    while True:
        shot_no += 1
        fly = by_name[game.active_player.name]
        rules = game.shot_constraints
        positions = on_table(system)
        in_hand = rules.ball_in_hand != BallInHandOptions.NONE
        started = time.perf_counter()

        if game.shot_number == 0:
            plan = break_plan(positions, rng)
            chosen, options, mn9, down = None, [], [], []
            label = "break"
        else:
            options = list_options(positions, rules.hittable, in_hand, rng)
            if not options:   # nothing at all to aim at (should not happen)
                options = list_options(positions, rules.hittable, True, rng)
            chosen, mn9, down = fly.choose(options, args.look_ms)
            opt = options[chosen]
            plan = opt["plan"]
            if in_hand:
                pt.ruleset.respot(system, sc.CUE, *opt["cue_xy"])
            rules.ball_call, rules.pocket_call = opt["ball"], opt["pocket"]
            label = ("safety on " if opt["safety"] else "") + f"ball {opt['ball']} -> {opt['pocket']}"
        brain_s = time.perf_counter() - started

        start_positions = on_table(system)
        system.strike(V0=plan["V0"], phi=plan["phi"], theta=0.0, a=0.0, b=0.0)
        pt.simulate(system, inplace=True)
        potted = [f"{e.ids[0]}@{e.ids[1]}" for e in system.events
                  if e.event_type == pt.EventType.BALL_POCKET]
        game.process_and_advance(system)
        info = game.shot_info

        # Scoreboard groups: once the table is decided, the next shooter's
        # group is known, and the other fly has the other one.
        nxt = game.shot_constraints.hittable
        if not info.game_over:
            g = group_name(nxt)
            if g in ("solids", "stripes"):
                other = "stripes" if g == "solids" else "solids"
                groups[game.active_player.name] = g
                groups[next(n for n in groups if n != game.active_player.name)] = other

        result = ("legal" if info.legal else f"FOUL: {info.reason}")
        print(f"[{shot_no:>3}] {fly.name}: {label:<24} "
              f"potted {','.join(potted) or '-':<14} {result}"
              + ("" if chosen is None else f"   (MN9 {mn9[chosen]}, downstream {down[chosen]}, "
                                           f"{len(options)} options)"))
        log.writerow({"game": game_no, "shot": shot_no, "fly": fly.name,
                      "target_group": group_name(rules.hittable), "ball_in_hand": in_hand,
                      "options": len(options), "chosen_ball": plan["target"],
                      "pocket": plan["pocket"], "safety": bool(chosen is not None and options[chosen]["safety"]),
                      "mn9_spikes": "" if chosen is None else int(mn9[chosen]),
                      "downstream_spikes": "" if chosen is None else int(down[chosen]),
                      "speed_mps": round(plan["V0"], 2), "potted": " ".join(potted),
                      "legal": info.legal, "reason": info.reason, "turn_over": info.turn_over,
                      "brain_seconds": round(brain_s, 2)})

        if view is not None:
            if not view.is_open():
                return "stopped"
            view.show_shot(system, {
                "game": game_no, "shot": shot_no, "fly": fly.name, "label": label,
                "plan": plan, "start_positions": start_positions, "options": options,
                "chosen": chosen, "mn9": mn9, "downstream": down, "result": result,
                "potted": potted, "groups": groups, "score": dict(info.score),
                "names": [f.name for f in order],
                "game_over": info.game_over,
                "winner": info.winner.name if info.winner else None})

        if info.game_over:
            print(f"*** {info.winner.name if info.winner else 'Nobody'} wins game {game_no} ***")
            return info.winner.name if info.winner else None
        if shot_no >= args.max_shots:
            score = dict(info.score)
            a, b = (score.get(f.name, 0) for f in order)
            winner = None if a == b else (order[0].name if a > b else order[1].name)
            print(f"*** {args.max_shots} shots played: {winner or 'draw'} on balls potted ***")
            return winner


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=1, help="games to play (the break alternates)")
    ap.add_argument("--no-watch", action="store_true", help="no window, just the commentary")
    ap.add_argument("--speed", type=float, default=1.5, help="2D playback speed (1 = real time)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the racks and the brains' noise")
    ap.add_argument("--look-ms", type=float, default=LOOK_MS, help="brain time per decision (ms)")
    ap.add_argument("--max-shots", type=int, default=MAX_SHOTS,
                    help="settle a game on balls potted after this many shots")
    ap.add_argument("--out", default="runs", help="folder for the match log CSV")
    return ap.parse_args()


def main():
    args = parse_args()
    print("Loading the connectome once for both flies...")
    flies = load_flies(args.seed)

    out = HERE / args.out
    out.mkdir(exist_ok=True)
    log_path = out / f"match_{time.strftime('%Y%m%d-%H%M%S')}.csv"

    view = None
    if not args.no_watch:
        from viewer_match import MatchView2D
        view = MatchView2D(speed=args.speed)

    wins = {f.name: 0 for f in flies}
    with open(log_path, "w", newline="") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        log.writeheader()
        try:
            for g in range(1, args.games + 1):
                winner = play_game(g, flies, (g - 1) % 2, args, view, log)
                fh.flush()
                if winner == "stopped":
                    break
                if winner:
                    wins[winner] += 1
                print("Match: " + "  ".join(f"{k} {v}" for k, v in wins.items()))
        except KeyboardInterrupt:
            print("\nStopped.")
    print(f"Log: {log_path}")
    if view is not None:
        view.hold()


if __name__ == "__main__":
    main()
