import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
WINDOW = 5
BLOCK_SIZE = 10


def load_shots(folder):
    path = HERE / folder / "shots.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def rolling_average(values):
    averages = []
    for end in range(1, len(values) + 1):
        recent = values[max(0, end - WINDOW):end]
        averages.append(sum(recent) / len(recent))
    return averages


learning = load_shots("runs_learning")
control = load_shots("runs_control")
training = learning or load_shots("runs")

if not training:
    raise SystemExit("No shots found in runs_learning or runs.")

label = "Learning on" if learning else "Bundled run"
series = [(training, label, "#2563eb")]
if learning and control:
    series.append((control, "Learning off", "#64748b"))

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
fig.suptitle("Fly decision readout learning", fontsize=17, fontweight="bold")
pot_ax, reward_ax, feedback_ax, choice_ax = axes.flat

# Top row: compare clean pots and reward over the same rolling window.
for rows, label, color in series:
    numbers = [int(row["shot"]) for row in rows]
    rewards = [float(row["reward"]) for row in rows]
    pots = [reward == 1.0 for reward in rewards]

    pot_ax.plot(numbers, rolling_average(pots), label=label, color=color)
    reward_ax.plot(numbers, rolling_average(rewards), label=label, color=color)

pot_ax.set(title=f"Clean pot rate · last {WINDOW} shots",
           xlabel="Shot number", ylim=(0, 1))
pot_ax.yaxis.set_major_formatter(PercentFormatter(1))
pot_ax.legend(frameon=False)

reward_ax.set(title=f"Mean reward · last {WINDOW} shots", xlabel="Shot number")
reward_ax.axhline(0, color="gray", linestyle="--", linewidth=1)
reward_ax.legend(frameon=False)

# Bottom left: feedback proportions in consecutive blocks.
blocks = [
    training[start:start + BLOCK_SIZE]
    for start in range(0, len(training), BLOCK_SIZE)
]
block_ends = [int(block[-1]["shot"]) for block in blocks]
bottom = [0.0] * len(blocks)

for reward, label, color in [
    (1.0, "Sugar", "#16a34a"),
    (0.0, "None", "#94a3b8"),
    (-0.3, "Bitter", "#dc2626"),
]:
    shares = [
        sum(float(row["reward"]) == reward for row in block) / len(block)
        for block in blocks
    ]
    feedback_ax.bar(block_ends, shares, bottom=bottom,
                    width=BLOCK_SIZE * 0.8, label=label, color=color)
    bottom = [base + share for base, share in zip(bottom, shares)]

feedback_ax.set(title=f"Feedback · blocks of {BLOCK_SIZE} shots",
                xlabel="Shot number at end of block", ylim=(0, 1))
feedback_ax.yaxis.set_major_formatter(PercentFormatter(1))
feedback_ax.legend(frameon=False)

# Bottom right: probability assigned to the higher-reward ball.
shot_numbers = []
better_probabilities = []

for row in training:
    reward_1 = row.get("reward_ball_1")
    reward_2 = row.get("reward_ball_2")
    if not reward_1 or not reward_2:
        continue

    reward_1, reward_2 = float(reward_1), float(reward_2)
    if reward_1 == reward_2:
        continue

    best_ball = "1" if reward_1 > reward_2 else "2"
    shot_numbers.append(int(row["shot"]))
    better_probabilities.append(float(row[f"p_ball_{best_ball}"]))

choice_ax.set(title="Probability assigned to the better ball",
              xlabel="Shot number", ylabel="Choice probability")
choice_ax.yaxis.set_major_formatter(PercentFormatter(1))
choice_ax.axhline(0.5, color="gray", linestyle="--", label="Random choice")

if better_probabilities:
    mean = sum(better_probabilities) / len(better_probabilities)
    choice_ax.scatter(shot_numbers, better_probabilities, color="#2563eb",
                      label=f"Learning on · mean {mean:.1%}")
    if len(shot_numbers) <= 10:
        choice_ax.set_xticks(shot_numbers)

choice_ax.legend(frameon=False)

output = HERE / "training_dashboard.png"
fig.savefig(output, dpi=170)
print(f"Saved {output}")
plt.show()