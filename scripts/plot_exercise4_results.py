import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXPECTED = {
    "W1": {"family": "width", "channels": "16-32", "depth": 2, "parameters": 10218},
    "W2": {"family": "width", "channels": "32-64", "depth": 2, "parameters": 29642},
    "W3": {"family": "width", "channels": "64-128", "depth": 2, "parameters": 96138},
    "D1": {"family": "depth", "channels": "64", "depth": 1, "parameters": 12042},
    "D2": {"family": "depth", "channels": "64-64-64", "depth": 3, "parameters": 85898},
    "D3": {"family": "depth", "channels": "64-64-64-64", "depth": 4, "parameters": 122826},
}

COLUMNS = [
    "model", "family", "channels", "conv_depth", "parameters",
    "clean_train_loss_mean", "clean_train_loss_sd",
    "val_accuracy_pct_mean", "val_accuracy_pct_sd", "n_seeds",
]


def read_and_validate(csv_path):
    """Read the summary CSV and validate every model and metric."""

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames != COLUMNS:
                raise ValueError(
                    "CSV headers do not match the required Exercise 4 columns."
                )

            rows = list(reader)

    except OSError as exc:
        raise ValueError(f"Cannot read input CSV: {exc}") from exc

    models = [row["model"] for row in rows]

    for model in EXPECTED:
        count = models.count(model)
        if count == 0:
            raise ValueError(f"Missing required model: {model}.")
        if count > 1:
            raise ValueError(f"Duplicate model: {model}.")

    unknown = set(models) - set(EXPECTED)
    if unknown:
        raise ValueError(f"Unexpected model names: {sorted(unknown)}.")

    if len(rows) != len(EXPECTED):
        raise ValueError("Expected exactly six model rows.")

    validated = {}

    for row in rows:
        model = row["model"]
        spec = EXPECTED[model]

        if row["family"] != spec["family"]:
            raise ValueError(f"{model}: incorrect family.")

        if row["channels"] != spec["channels"]:
            raise ValueError(f"{model}: incorrect channel configuration.")

        try:
            depth = int(row["conv_depth"])
            parameters = int(row["parameters"])
            n_seeds = int(row["n_seeds"])
            loss = float(row["clean_train_loss_mean"])
            accuracy = float(row["val_accuracy_pct_mean"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{model}: invalid numeric value.") from exc

        if depth != spec["depth"]:
            raise ValueError(f"{model}: incorrect convolution depth.")

        if parameters != spec["parameters"]:
            raise ValueError(f"{model}: incorrect parameter count.")

        if n_seeds not in (1, 3):
            raise ValueError(f"{model}: n_seeds must be 1 or 3.")

        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{model}: loss must be finite and nonnegative.")

        if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f"{model}: accuracy must be between 0 and 100.")

        def parse_sd(field):
            value = row[field].strip()

            if value == "":
                return None

            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(f"{model}: invalid {field}.") from exc

            if not math.isfinite(number) or number < 0:
                raise ValueError(
                    f"{model}: {field} must be finite and nonnegative."
                )

            return number

        loss_sd = parse_sd("clean_train_loss_sd")
        accuracy_sd = parse_sd("val_accuracy_pct_sd")

        if n_seeds == 3 and (loss_sd is None or accuracy_sd is None):
            raise ValueError(f"{model}: three seeds require both SD values.")

        if n_seeds == 1 and (loss_sd is not None or accuracy_sd is not None):
            raise ValueError(f"{model}: single seed requires both SD fields blank.")

        validated[model] = {
            "loss": loss,
            "loss_sd": loss_sd,
            "accuracy": accuracy,
            "accuracy_sd": accuracy_sd,
            "parameters": parameters,
            "depth": depth,
            "n_seeds": n_seeds,
        }

    seed_counts = {row["n_seeds"] for row in validated.values()}

    if len(seed_counts) != 1:
        raise ValueError("All six models must have the same n_seeds value.")

    return validated, seed_counts.pop()


def create_figure(models, data, family, output_path, demo, n_seeds):
    """Create a three-panel comparison figure."""

    labels = [EXPECTED[m]["channels"].replace("-", "–") for m in models]

    accuracy = [data[m]["accuracy"] for m in models]
    loss = [data[m]["loss"] for m in models]
    parameters = [data[m]["parameters"] for m in models]

    accuracy_sd = [data[m]["accuracy_sd"] for m in models]
    loss_sd = [data[m]["loss_sd"] for m in models]

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5), layout="constrained"
    )

    if family == "width":
        positions = list(range(len(models)))
        tick_labels = [
            f"{m}\n{label}" for m, label in zip(models, labels)
        ]
        x_label = "Model (channel configuration)"
        figure_title = "Exercise 4: Width Comparison"

    else:
        positions = [EXPECTED[m]["depth"] for m in models]
        tick_labels = [f"{depth} ({model})"
                       for depth, model in zip(positions, models)]
        x_label = "Number of convolutional layers"
        figure_title = "Exercise 4: Depth Comparison"

    if demo:
        figure_title += " — Dummy data"

    if n_seeds == 1:
        figure_title += " — Single seed"

    error_accuracy = accuracy_sd if n_seeds == 3 else None
    error_loss = loss_sd if n_seeds == 3 else None

    axes[0].bar(
        positions, accuracy, yerr=error_accuracy,
        capsize=5 if n_seeds == 3 else 0
    )
    axes[0].set_title("Validation Accuracy")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_xticks(positions, tick_labels)
    axes[0].set_xlabel(x_label)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        positions, loss, yerr=error_loss,
        capsize=5 if n_seeds == 3 else 0
    )
    axes[1].set_title("Clean-Training Loss")
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].set_xticks(positions, tick_labels)
    axes[1].set_xlabel(x_label)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(positions, parameters)
    axes[2].set_title("Trainable Parameters")
    axes[2].set_ylabel("Parameter count")
    axes[2].set_xticks(positions, tick_labels)
    axes[2].set_xlabel(x_label)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(figure_title, fontsize=15)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Create Exercise 4 width and depth comparison figures."
    )
    parser.add_argument("csv_path", type=Path, help="Input summary CSV")
    parser.add_argument("output_dir", type=Path, help="New output folder")
    parser.add_argument(
        "--demo", action="store_true",
        help="Label figures as dummy data."
    )

    args = parser.parse_args()

    # Validate the complete input before creating any output folder.
    if args.output_dir.exists():
        parser.error(f"Output folder already exists: {args.output_dir}")

    try:
        data, n_seeds = read_and_validate(args.csv_path)

    except ValueError as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=False)

    create_figure(
        ["W1", "W2", "W3"], data, "width",
        args.output_dir / "exercise4_width_comparison.png",
        args.demo, n_seeds
    )

    create_figure(
        ["D1", "D2", "D3"], data, "depth",
        args.output_dir / "exercise4_depth_comparison.png",
        args.demo, n_seeds
    )

    print("Exercise 4 figures created successfully.")
    print(f"Seed count: {n_seeds}")
    print(f"Output folder: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
