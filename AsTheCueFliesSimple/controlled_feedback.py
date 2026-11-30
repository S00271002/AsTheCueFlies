"""Check pot learning and scratch avoidance on distinct, verified pool drills."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import scenario as sc
from compare_feedback import METHODS, feedback_reward
from decision import BallValueReadout, normalise
from run import LOOK_MS


DRILLS = ("clean_pot", "scratch_avoidance")
CHOICE_SEEDS = (101, 202, 303, 404, 505)
TRAIN_LAYOUT_SEED = 4931
TEST_LAYOUT_SEED = 6833


def shot_result(positions, plan):
    system = sc.simulate(positions, plan)
    return sc.reward_for(sc.score_shot(system, plan), plan)


def direct_scratch_plan(positions, target):
    cue = positions[sc.CUE]
    for pocket_id, pocket in sorted(sc.POCKETS.items(), key=lambda item: np.linalg.norm(item[1] - cue)):
        if any(sc.distance_to_segment(positions[ball], cue, pocket) < 2 * sc.R
               for ball in sc.BALLS):
            continue
        delta = pocket - cue
        return {"target": target, "pocket": pocket_id,
                "phi": math.degrees(math.atan2(delta[1], delta[0])) % 360, "V0": 2.2}
    return None


def candidate(drill, positions, preferred_index):
    """Build candidate plans and a relative cue using geometry before simulation."""
    if drill == "clean_pot":
        plans = [sc.plan_shot(positions, ball) for ball in sc.BALLS]
        distances = [np.linalg.norm(positions[plan["target"]] - sc.POCKETS[plan["pocket"]])
                     for plan in plans]
        if abs(distances[0] - distances[1]) < 0.25 or np.argmin(distances) != preferred_index:
            return None
        return plans

    # A diagnostic aiming task. Both actions call the same object ball. One
    # aims at it, the other aims the cue ball straight at an unobstructed pocket.
    target = sc.BALLS[preferred_index]
    plans = [None, None]
    plans[preferred_index] = sc.plan_shot(positions, target)
    plans[1 - preferred_index] = direct_scratch_plan(positions, target)
    return plans if plans[1 - preferred_index] is not None else None


def build_bank(brain, drill, layout_seed, size, log, excluded):
    rng = np.random.default_rng(layout_seed)
    bank = []
    # Counterbalance the cue in every batch, including the test bank.
    preferred_indices = np.concatenate([rng.permutation(np.repeat([0, 1], 5))
                                        for _ in range(size // 10)])
    for index, preferred in enumerate(preferred_indices, start=1):
        for _ in range(1000):
            positions = sc.random_layout(rng)
            key = tuple(sorted(tuple(xy) for xy in (positions["1"], positions["2"])))
            if key in excluded:
                continue
            plans = candidate(drill, positions, preferred)
            if plans is None:
                continue
            results = [shot_result(positions, plan) for plan in plans]
            if drill == "clean_pot":
                valid = results[preferred][0] == sc.SUGAR and results[1 - preferred][0] != sc.SUGAR
            else:
                valid = results[preferred][1] == "close, but not potted" and results[1 - preferred][1] == "scratch"
            if valid:
                excluded.add(key)
                break
        else:
            raise RuntimeError(f"Could not verify {drill} layout {index}")

        # This is a positive-control curriculum. Encode the relative geometry
        # cue over 3 water inputs and hold the other inputs constant.
        rates = np.array([[sc.HIGH_HZ if option == preferred else sc.LOW_HZ] * 3
                          + [110.0] * 6 for option in range(2)])
        brain_seed = int(rng.integers(2**31))
        inputs = [normalise(counts) for counts in brain.look(rates, LOOK_MS, seed=brain_seed)]
        bank.append((inputs, preferred, results))
        for option, ((native, reason), plan) in enumerate(zip(results, plans)):
            log.writerow((drill, layout_seed, index, brain_seed, option + 1, int(option == preferred),
                          native, reason, json.dumps(plan),
                          json.dumps({ball: xy.tolist() for ball, xy in positions.items()})))
        if index % 10 == 0:
            print(f"{drill}: verified and simulated {index}/{size} layouts (seed {layout_seed})", flush=True)
    return bank


def run_drill(brain, drill, train, test, log, checkpoints, interval):
    for seed in CHOICE_SEEDS:
        rng = np.random.default_rng(seed)
        models = {method: BallValueReadout(brain.size) for method in METHODS}
        for shot in range(len(train) + 1):
            if shot:
                inputs, _, results = train[shot - 1]
                draw = rng.random()
                for method, model in models.items():
                    p = model.probabilities(inputs)
                    index = int(draw >= p[0])
                    native, reason = results[index]
                    rule = "all-misses" if drill == "clean_pot" else "standard"
                    reward = feedback_reward(method, native, rule)
                    model.learn(inputs, p, index, reward)
                    log.writerow((drill, seed, method, shot, index + 1, *p, draw, reward, reason))
            if shot % interval == 0 or shot == len(train):
                for method, model in models.items():
                    for layout, (inputs, preferred, results) in enumerate(test, start=1):
                        p = model.probabilities(inputs)
                        pots = [int(native == sc.SUGAR) for native, _ in results]
                        scratches = [int(reason == "scratch") for _, reason in results]
                        checkpoints.writerow((drill, seed, method, shot, layout, *p,
                                              p[preferred], p @ pots, p @ scratches))


def main():
    from brain import FlyBrain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=30)
    parser.add_argument("--test-layouts", type=int, default=20)
    parser.add_argument("--interval", type=int, default=10, help="frozen evaluation interval")
    args = parser.parse_args()
    if any(n < 10 or n % 10 for n in (args.shots, args.test_layouts)):
        parser.error("shot and test counts must be positive multiples of ten")
    if args.interval < 1:
        parser.error("evaluation interval must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    brain = FlyBrain()
    (args.out / "settings.json").write_text(json.dumps({
        "choice_seeds": CHOICE_SEEDS, "train_layout_seed": TRAIN_LAYOUT_SEED,
        "test_layout_seed": TEST_LAYOUT_SEED, "training_shots": args.shots,
        "test_layouts": args.test_layouts, "checkpoint_interval": args.interval,
    }, indent=2), encoding="utf-8")
    with (
        (args.out / "layouts.csv").open("w", newline="", encoding="utf-8") as layout_file,
        (args.out / "training.csv").open("w", newline="", encoding="utf-8") as training_file,
        (args.out / "evaluation.csv").open("w", newline="", encoding="utf-8") as eval_file,
    ):
        layouts, training, evaluation = (csv.writer(f) for f in (layout_file, training_file, eval_file))
        layouts.writerow(("drill", "layout_seed", "layout", "brain_seed", "option",
                          "geometry_cue", "native_reward", "reason", "plan", "positions"))
        training.writerow(("drill", "choice_seed", "method", "shot", "chosen_option",
                           "p_first", "p_second", "draw", "reward", "reason"))
        evaluation.writerow(("drill", "choice_seed", "method", "training_shots", "layout",
                             "p_first", "p_second", "p_preferred", "expected_pot", "expected_scratch"))
        for drill in DRILLS:
            seen = set()
            train = build_bank(brain, drill, TRAIN_LAYOUT_SEED, args.shots, layouts, seen)
            test = build_bank(brain, drill, TEST_LAYOUT_SEED, args.test_layouts, layouts, seen)
            run_drill(brain, drill, train, test, training, evaluation, args.interval)
            for file in (layout_file, training_file, eval_file):
                file.flush()
            print(f"{drill}: finished all evaluation checkpoints", flush=True)


if __name__ == "__main__":
    main()
