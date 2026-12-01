import argparse
import json
import statistics
from collections import defaultdict


CONFIGURATIONS = ("baseline", "dropout", "augmentation")

def load_scores(path):
    """Load and validate the saved Exercise 3 scores."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("scores"), list):
        raise ValueError("Input must contain a 'scores' list.")

    scores = data["scores"]

    if len(scores) != 9:
        raise ValueError("Expected exactly 9 score records.")

    required_fields = {
        "configuration",
        "seed",
        "clean_train_accuracy",
        "test_accuracy",
    }

    records = {}

    for row in scores:
        if not isinstance(row, dict) or not required_fields.issubset(row):
            raise ValueError("Each score record must contain all required fields.")

        configuration = row["configuration"]
        seed = row["seed"]

        if not isinstance(configuration, str):
            raise ValueError("Configuration must be a string.")

        if configuration not in CONFIGURATIONS:
            raise ValueError(f"Unknown configuration: {configuration}")

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Each seed must be an integer.")

        pair = (configuration, seed)

        if pair in records:
            raise ValueError(f"Duplicate configuration and seed: {pair}")

        for field in ("clean_train_accuracy", "test_accuracy"):
            value = row[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"{field} must be a number between 0 and 1."
                )

        records[pair] = row

    seeds = {seed for _, seed in records}

    if len(seeds) != 3:
        raise ValueError("Expected exactly 3 distinct seeds.")

    expected_pairs = {
        (configuration, seed)
        for configuration in CONFIGURATIONS
        for seed in seeds
    }

    if set(records) != expected_pairs:
        raise ValueError("Missing configuration and seed combinations.")

    return records

def calculate_results(records):
    """Calculate per-seed metrics and summary statistics."""
    seeds = sorted({seed for _, seed in records})

    per_seed = defaultdict(list)

    for seed in seeds:
        baseline = records[("baseline", seed)]

        baseline_test = baseline["test_accuracy"]

        for configuration in CONFIGURATIONS:
            row = records[(configuration, seed)]

            clean_train = row["clean_train_accuracy"]
            test = row["test_accuracy"]

            gap = 100 * (clean_train - test)

            if configuration == "baseline":
                test_change = 0.0
            else:
                test_change = 100 * (test - baseline_test)

            per_seed[configuration].append({
                "clean_train_accuracy": clean_train * 100,
                "test_accuracy": test * 100,
                "gap": gap,
                "test_change": test_change,
            })

    summaries = {}

    for configuration in CONFIGURATIONS:
        summaries[configuration] = {}

        metrics = (
            "clean_train_accuracy",
            "test_accuracy",
            "gap",
            "test_change",
        )

        for metric in metrics:
            values = [
                row[metric]
                for row in per_seed[configuration]
            ]

            summaries[configuration][metric] = {
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values),
            }

    return summaries


def print_summary(summaries):
    """Print mean and sample SD for each configuration."""

    print("\nExercise 3 Accuracy Summary")
    print("=" * 100)

    print(
        f"{'Configuration':<16}"
        f"{'Train Accuracy':>20}"
        f"{'Test Accuracy':>20}"
        f"{'Train-Test Gap':>20}"
        f"{'Test Change':>20}"
    )

    print("-" * 100)

    for configuration in CONFIGURATIONS:
        result = summaries[configuration]

        train = result["clean_train_accuracy"]
        test = result["test_accuracy"]
        gap = result["gap"]
        change = result["test_change"]

        print(
            f"{configuration:<16}"
            f"{train['mean']:>8.2f} ± {train['sd']:.2f}%"
            f"{test['mean']:>8.2f} ± {test['sd']:.2f}%"
            f"{gap['mean']:>8.2f} ± {gap['sd']:.2f} pp"
            f"{change['mean']:>+8.2f} ± {change['sd']:.2f} pp"
        )

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Summarise Exercise 3 accuracy results."
    )

    parser.add_argument(
        "input",
        help="Path to the JSON file containing saved scores."
    )

    args = parser.parse_args()

    try:
        records = load_scores(args.input)
        summaries = calculate_results(records)
        print_summary(summaries)

    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
