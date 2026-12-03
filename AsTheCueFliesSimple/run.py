"""run.py - train the fly, or watch it play.

    python run.py                  # fast training, no graphics, until Ctrl+C
    python run.py --shots 500      # fast training, stop after 500 shots
    python run.py --watch          # watch each shot in a 2D top-down view
    python run.py --watch --speed 3   # ...three times faster
    python run.py --3d             # watch each shot in pooltool's 3D viewer
    python run.py --fresh          # start a new, untrained fly

All modes run exactly the same loop and share one saved fly (runs/fly.npz
by default), so you can train fast for a while and then watch what the
trained fly does. Watching keeps training too.

ONE SHOT
    1. Layout: place the balls at random (scenario.random_layout).
    2. Look:   show the brain each ball. Both balls are shown at the same
               time, to two independent copies of the brain (batch = 2), for
               100 ms each. Result: a spike count per neuron, per ball.
    3. Choose: the readout turns the two responses into probabilities and
               picks a ball (decision.py).
    4. Shoot:  pooltool plays the shot at that ball (scenario.py).
    5. Taste:  the outcome becomes a reward: sugar +1, nothing 0, bitter -0.3.
    6. Learn:  the readout's weights are updated from the reward.
    7. Log:    one line is added to runs/shots.csv.
    8. Show (only when watching): 2D by default (viewer2d.py), or pooltool's
               3D viewer with --3d (press Esc to go on to the next shot).

WHY THE FAST MODE IS FAST
    Almost all the time goes on the brain: 1,000 steps of ~139,000 neurons
    per shot. Fast mode does not open a window, does not call
    pt.continuize() (only needed for smooth replays), does not record
    individual spike times, and saves the fly every 25 shots instead of every
    shot. Showing both balls in one batch halves the brain time compared
    with looking at them one after the other.
"""

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np

import scenario as sc
from decision import BallValueReadout, normalise

HERE = Path(__file__).resolve().parent     # the folder this file is in
LOOK_MS = 100.0                            # how long the fly looks at the balls (ms of brain time)

# The columns written to shots.csv, in order.
BASE_COLUMNS = [
    "shot", "mode", "chosen_ball", "p_ball_1", "p_ball_2", "pocket",
    "speed_mps", "reward", "reason", "success_rate_last_50", "seconds",
]
LOG_COLUMNS = BASE_COLUMNS + ["reward_ball_1", "reward_ball_2"]

def parse_args():
    """Read the command-line options (python run.py --help lists them)."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true",
                    help="show every shot in a 2D top-down view (the default viewer)")
    ap.add_argument("--3d", dest="three_d", action="store_true",
                    help="show every shot in pooltool's 3D viewer instead (implies --watch)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="2D playback speed: 1 = real time, 2 = twice as fast")
    ap.add_argument("--shots", type=int, default=0,
                    help="stop after this many shots (0 = run until Ctrl+C)")
    ap.add_argument("--fresh", action="store_true",
                    help="start a new fly (the old one is kept as a backup)")
    ap.add_argument("--seed", type=int, default=0, help="base random seed")
    ap.add_argument("--learning-rate", type=float, default=3.0,
                    help="0 gives a fly that never learns (a fair comparison)")
    ap.add_argument("--out", default="runs",
                    help="folder for fly.npz and shots.csv (use another for a comparison run)")
    args = ap.parse_args()
    if args.three_d:
        args.watch = True          # --3d on its own also means "watch"
    return args


def prepare_trial(shot_number, brain, base_seed):
    """Generate the layout and neural inputs from the same reproducible seed."""
    # Every shot gets its own random generator, built from the base seed and
    # the shot number. So shot N always has the same layout for a given
    # seed, whatever the fly chose on earlier shots.
    rng = np.random.default_rng([base_seed, shot_number])

    # 1. Layout: a dict like {"cue": array([x, y]), "1": ..., "2": ...}.
    positions = sc.random_layout(rng)

    # 2. Look.
    # Row k of `rates` is the 9 firing rates (Hz) describing ball k.
    rates = np.array([sc.look_rates(sc.ball_features(positions, b)) for b in sc.BALLS])
    # Run the brain once, with both balls side by side (shape (2, neurons)).
    # The seed for the brain's random input spikes comes from this shot's rng.
    counts = brain.look(rates, LOOK_MS, seed=int(rng.integers(2**31)))
    # Scale each ball's response to length 1 (see decision.normalise).
    x_hats = [normalise(c) for c in counts]
    return positions, x_hats, rng


def play_one(shot_number, brain, readout, base_seed, mode, log_both_choices=False):
    """Play, judge and learn from one shot, returning the log and replay data."""
    started = time.perf_counter()
    positions, x_hats, rng = prepare_trial(shot_number, brain, base_seed)

    # 3. Choose: probabilities for [ball 1, ball 2], then a random draw.
    p = readout.probabilities(x_hats)
    choice = readout.choose(p, rng)          # 0 = ball 1, 1 = ball 2

    # 4. Shoot: plan the pocket, aim and speed, then let pooltool play it.
    plan = sc.plan_shot(positions, sc.BALLS[choice])
    system = sc.simulate(positions, plan)

    # 5. Taste: what happened, and what reward it earns.
    outcome = sc.score_shot(system, plan)
    reward, reason = sc.reward_for(outcome, plan)

    choice_rewards = {}
    if log_both_choices:
        other_ball = sc.BALLS[1 - choice]
        other_plan = sc.plan_shot(positions, other_ball)
        other_system = sc.simulate(positions, other_plan)
        other_outcome = sc.score_shot(other_system, other_plan)
        other_reward, _ = sc.reward_for(other_outcome, other_plan)

        choice_rewards[f"reward_ball_{plan['target']}"] = reward
        choice_rewards[f"reward_ball_{other_ball}"] = other_reward

    # Only the reward from the chosen shot goes into the learning update.
    readout.learn(x_hats, p, choice, reward)

    row = {
        "shot": shot_number,
        "mode": mode,
        "chosen_ball": plan["target"],
        "p_ball_1": round(float(p[0]), 4),
        "p_ball_2": round(float(p[1]), 4),
        "pocket": plan["pocket"],
        "speed_mps": round(plan["V0"], 3),
        "reward": reward,
        "reason": reason,
        "seconds": round(time.perf_counter() - started, 2),
    }
    row.update(choice_rewards)
    return {"row": row, "system": system, "plan": plan, "positions": positions}

def main():
    from brain import FlyBrain

    args = parse_args()
    mode = "3d" if args.three_d else "2d" if args.watch else "train"

    # Where this run's files go (runs/ unless --out says otherwise).
    runs = HERE / args.out
    runs.mkdir(exist_ok=True)
    fly_file, log_file_path = runs / "fly.npz", runs / "shots.csv"

    # --fresh: move the old fly aside (never delete it) so a new one starts.
    if args.fresh and fly_file.exists():
        backup = fly_file.with_name(f"fly_backup_{time.strftime('%Y%m%d-%H%M%S')}.npz")
        fly_file.replace(backup)
        print(f"Old fly kept as {backup.name}")

    # Load the brain once; it is reused for every shot.
    print("Loading the fly brain (the first run builds a cache and is slower)...")
    brain = FlyBrain(n_parallel=len(sc.BALLS))
    # Carry on from the saved fly if there is one, else start untrained.
    readout = BallValueReadout.load_or_new(fly_file, brain.size,
                                           learning_rate=args.learning_rate)
    print(f"Fly has learned from {readout.shots_learned} shots so far.")

    # Match the header when resuming an existing run.
    columns = LOG_COLUMNS
    new_log = not log_file_path.exists() or log_file_path.stat().st_size == 0

    if not new_log:
        with log_file_path.open(newline="", encoding="utf-8-sig") as file:
            columns = next(csv.reader(file), [])
        if columns not in (BASE_COLUMNS, LOG_COLUMNS):
            raise SystemExit("Unrecognised shots.csv header. Use --out with a new folder.")

    log_both_choices = columns == LOG_COLUMNS
    log_file = log_file_path.open("a", newline="", encoding="utf-8")
    log = csv.DictWriter(log_file, fieldnames=columns)
    if new_log:
        log.writeheader()

    # Viewers are only imported when needed, so fast training doesn't load them.
    view2d = None
    if mode == "2d":
        from viewer2d import TableView2D
        view2d = TableView2D(speed=args.speed)
    elif mode == "3d":
        import pooltool as pt

    save_every = 1 if args.watch else 25    # watching is slow anyway, so save every shot
    recent = deque(maxlen=50)               # True/False for each of the last 50 shots: was it a pot?
    done = 0                                # shots played in this run
    try:
        while not args.shots or done < args.shots:
            # Closing the 2D window stops the run (the fly is still saved below).
            if view2d is not None and not view2d.is_open():
                break

            shot_number = readout.shots_learned + 1   # carries on from earlier runs
            shot = play_one(shot_number, brain, readout, args.seed, mode, log_both_choices)
            row = shot["row"]

            # Rolling success rate over the last 50 shots.
            recent.append(row["reward"] == sc.SUGAR)
            row["success_rate_last_50"] = round(sum(recent) / len(recent), 3)

            # Write the row and flush, so a crash never loses a finished shot.
            log.writerow(row)
            log_file.flush()
            done += 1

            # One line per shot in the terminal.
            print(f"#{row['shot']:<6} ball {row['chosen_ball']} "
                  f"(p={max(row['p_ball_1'], row['p_ball_2']):.2f})  "
                  f"reward {row['reward']:+.1f}  {row['reason']:<30} "
                  f"success(last 50) {row['success_rate_last_50']:.0%}  "
                  f"{row['seconds']:.1f}s")

            if readout.shots_learned % save_every == 0:
                readout.save(fly_file)

            # Show the shot.
            if mode == "2d":
                view2d.show_shot(shot["system"], shot["plan"], shot["positions"], row)
            elif mode == "3d":
                # Blocks until you press Esc or close the 3D window.
                pt.show(shot["system"], title=f"Shot {row['shot']}: {row['reason']} "
                                              f"- press Esc for the next shot")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        # Always runs, even after Ctrl+C or an error: save the fly and close up.
        readout.save(fly_file)
        log_file.close()
        if view2d is not None:
            view2d.close()
        print(f"Saved the fly ({readout.shots_learned} shots learned).")


if __name__ == "__main__":
    main()
