import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Rebuild Exercise 2 reports from saved results.")
parser.add_argument("output_dir", type=Path, help="New folder for the table and plot")
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
metrics = root / "results/metrics/exercise2_comparison_metrics.json"
histories = root / "results/histories/exercise2"
scores = json.loads(metrics.read_text(encoding="utf-8"))["scores"]
pairs = {(row["model"], row["seed"]): row for row in scores}
expected = [(model, seed) for model in ("MLP", "CNN") for seed in (42, 43, 44)]
if len(scores) != 6 or set(pairs) != set(expected):
    raise ValueError("Expected one record for each of the six model-seed pairs.")

fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True,
                         layout="constrained")
for ax, (model, seed) in zip(axes.flat, expected, strict=True):
    score = pairs[model, seed]
    run = json.loads((histories / f"{score['run_id']}.json").read_text(encoding="utf-8"))
    rows = run["history"]
    epochs = [row["epoch"] for row in rows]
    best = min(rows, key=lambda row: (row["val_loss"], row["epoch"]))
    if (run["model"], run["seed"], best["epoch"]) != (model, seed, score["selected_epoch"]):
        raise ValueError(f"History does not match the score for {model}, seed {seed}.")
    ax.plot(epochs, [row["train_loss"] for row in rows], label="Training")
    ax.plot(epochs, [row["val_loss"] for row in rows], label="Validation")
    ax.scatter(best["epoch"], best["val_loss"], color="black", zorder=3,
               label="Selected checkpoint")
    ax.set_title(f"{model} | Seed {seed}")
    ax.grid(alpha=0.2)

axes[0, 0].legend()
fig.supxlabel("Epoch")
fig.supylabel("Cross-entropy loss")
fig.suptitle("Exercise 2: MLP and CNN training and validation loss")

args.output_dir.mkdir(parents=True, exist_ok=False)
fig.savefig(args.output_dir / "exercise2_comparison_loss_curves.png", dpi=200)
plt.close(fig)

with (args.output_dir / "exercise2_comparison_summary.csv").open(
    "x", encoding="utf-8", newline=""
) as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Parameters", "Clean train mean (%)", "Clean train SD (pp)",
                     "Test mean (%)", "Test SD (pp)"])
    for model in ("MLP", "CNN"):
        runs = [pairs[model, seed] for seed in (42, 43, 44)]
        train = [100 * row["clean_train_accuracy"] for row in runs]
        test = [100 * row["test_accuracy"] for row in runs]
        writer.writerow([model, runs[0]["parameters"], f"{mean(train):.2f}",
                         f"{stdev(train):.2f}", f"{mean(test):.2f}", f"{stdev(test):.2f}"])

print(f"Reports written to: {args.output_dir.resolve()}")