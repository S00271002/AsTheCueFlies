"""Train matched sugar-only and sugar-plus-bitter policies and evaluate them frozen."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import scenario as sc
from decision import BallValueReadout
from run import prepare_trial


METHODS = ("sugar_only", "sugar_bitter")
TRAIN_SEEDS = (101, 202, 303, 404, 505)
EVAL_SEED = 9071


def score_target(positions, target):
    plan = sc.plan_shot(positions, target)
    system = sc.simulate(positions, plan)
    return sc.reward_for(sc.score_shot(system, plan), plan)


def feedback_reward(method, native_reward, bitter_rule):
    """Change only the feedback, leaving the simulated outcome untouched."""
    if native_reward == sc.SUGAR:
        return sc.SUGAR
    if method == "sugar_only":
        return sc.NOTHING
    if bitter_rule == "all-misses":
        return sc.BITTER
    return native_reward


def train_pair(brain, seed, shots, interval, out, log, bitter_rule):
    policies = {method: BallValueReadout(brain.size) for method in METHODS}
    checkpoints = {0: {method: policy.w.copy() for method, policy in policies.items()}}

    for shot in range(1, shots + 1):
        positions, inputs, rng = prepare_trial(shot, brain, seed)
        draw = rng.random()
        outcomes = {}
        for method, policy in policies.items():
            p = policy.probabilities(inputs)
            choice = int(draw >= p[0])
            if choice not in outcomes:
                outcomes[choice] = score_target(positions, sc.BALLS[choice])
            native_reward, reason = outcomes[choice]
            reward = feedback_reward(method, native_reward, bitter_rule)
            policy.learn(inputs, p, choice, reward)
            log.writerow((seed, method, shot, sc.BALLS[choice], *p, draw,
                          native_reward, reward, int(native_reward == sc.SUGAR), reason))

        if shot % interval == 0 or shot == shots:
            checkpoints[shot] = {method: policy.w.copy() for method, policy in policies.items()}
            print(f"Seed {seed}: trained {shot}/{shots} matched shots", flush=True)

    for method, policy in policies.items():
        policy.save(out / f"{method}_{seed}.npz")
    return checkpoints


def evaluate(brain, eval_shots, checkpoints, log):
    # A layout has two deterministic pool outcomes. Integrate over the policy's
    # two choices to measure expected clean-pot rate without sample-draw noise.
    readout = BallValueReadout(brain.size)
    for shot in range(1, eval_shots + 1):
        positions, inputs, _ = prepare_trial(shot, brain, EVAL_SEED)
        pots = [int(score_target(positions, ball)[0] == sc.SUGAR) for ball in sc.BALLS]
        for seed, steps in checkpoints.items():
            for trained_shots, policies in steps.items():
                for method, weights in policies.items():
                    readout.w = weights
                    p = readout.probabilities(inputs)
                    log.writerow((seed, method, trained_shots, EVAL_SEED, shot,
                                  *pots, *p, float(p @ pots)))
        if shot % 25 == 0 or shot == eval_shots:
            print(f"Evaluated {shot}/{eval_shots} held-out layouts", flush=True)


def main():
    from brain import FlyBrain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--shots", type=int, default=100, help="training shots per seed and method")
    parser.add_argument("--eval-shots", type=int, default=100, help="shared unseen evaluation layouts")
    parser.add_argument("--interval", type=int, default=20, help="checkpoint interval")
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    parser.add_argument("--bitter-rule", choices=("all-misses", "standard"), default="all-misses",
                        help="penalize every non-pot, or keep the scenario's selective penalties")
    args = parser.parse_args()
    if min(args.shots, args.eval_shots, args.interval) < 1:
        parser.error("shot counts and interval must be positive")
    if len(set(args.seeds)) != len(args.seeds) or EVAL_SEED in args.seeds or min(args.seeds) < 0:
        parser.error("use unique nonnegative training seeds distinct from the evaluation seed")

    args.out.mkdir(parents=True, exist_ok=False)
    brain = FlyBrain(n_parallel=len(sc.BALLS))
    (args.out / "settings.json").write_text(json.dumps({
        "train_seeds": list(args.seeds), "training_shots_per_method_per_seed": args.shots,
        "evaluation_seed": EVAL_SEED, "evaluation_layouts": args.eval_shots,
        "checkpoint_interval": args.interval, "methods": METHODS, "device": brain.device,
        "bitter_rule": args.bitter_rule,
        "clean_pot": "called ball in called pocket without a scratch",
    }, indent=2), encoding="utf-8")

    with (args.out / "training.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(("train_seed", "method", "shot", "chosen_ball", "p_ball_1", "p_ball_2",
                      "choice_draw", "native_reward", "training_reward", "clean_pot", "reason"))
        checkpoints = {}
        for seed in args.seeds:
            checkpoints[seed] = train_pair(
                brain, seed, args.shots, args.interval, args.out, log, args.bitter_rule
            )
            file.flush()

    with (args.out / "evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(("train_seed", "method", "trained_shots", "eval_seed", "layout",
                      "ball_1_clean_pot", "ball_2_clean_pot", "p_ball_1", "p_ball_2",
                      "expected_clean_pot"))
        evaluate(brain, args.eval_shots, checkpoints, log)


if __name__ == "__main__":
    main()
