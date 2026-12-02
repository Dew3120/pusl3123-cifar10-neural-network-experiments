import sys

WIDTH_MODELS = {
    "W1": (16, 32),
    "W2": (32, 64),
    "W3": (64, 128),
}

DEPTH_MODELS = {
    "D1": (64,),
    "D2": (64, 64, 64),
    "D3": (64, 64, 64, 64),
}

EXPECTED_TOTALS = {
    "W1": 10218,
    "W2": 29642,
    "W3": 96138,
    "D1": 12042,
    "D2": 85898,
    "D3": 122826,
}

EXPECTED_DEPTHS = {
    "D1": 1,
    "D2": 3,
    "D3": 4,
}

INPUT_CHANNELS = 3
INPUT_SIZE = 32
KERNEL_SIZE = 3
STRIDE = 1
PADDING = 1
POOL_SIZE = 2
ADAPTIVE_SIZE = 4
NUM_CLASSES = 10


def output_size(size, kernel, stride, padding=0):
    return (size + 2 * padding - kernel) // stride + 1


def conv_parameters(in_channels, out_channels):
    return out_channels * (
        KERNEL_SIZE ** 2 * in_channels + 1
    )


def linear_parameters(in_features, out_features):
    return out_features * (in_features + 1)


def print_layer(name, shape, parameters=0):
    print(f"{name:<24} {shape:<24} {parameters:>10,}")


def check_architecture(name, channels):
    in_channels = INPUT_CHANNELS
    height = width = INPUT_SIZE
    total = 0

    print(f"\n{'=' * 64}")
    print(f"Model: {name}")
    print(f"Convolution channels: {channels}")
    print(f"{'=' * 64}")
    print(f"{'Layer':<24} {'Output shape':<24} {'Parameters':>10}")
    print("-" * 64)

    print_layer(
        "Input",
        f"(N, {in_channels}, {height}, {width})",
    )

    for index, out_channels in enumerate(channels, start=1):
        height = output_size(
            height, KERNEL_SIZE, STRIDE, PADDING
        )
        width = output_size(
            width, KERNEL_SIZE, STRIDE, PADDING
        )

        parameters = conv_parameters(
            in_channels, out_channels
        )
        total += parameters

        shape = f"(N, {out_channels}, {height}, {width})"

        print_layer(f"Conv{index}", shape, parameters)
        print_layer(f"ReLU{index}", shape)

        if index == 1:
            height = output_size(
                height, POOL_SIZE, POOL_SIZE
            )
            width = output_size(
                width, POOL_SIZE, POOL_SIZE
            )

            print_layer(
                "MaxPool2d",
                f"(N, {out_channels}, {height}, {width})",
            )

        in_channels = out_channels

    height = width = ADAPTIVE_SIZE

    print_layer(
        "AdaptiveAvgPool2d",
        f"(N, {in_channels}, {height}, {width})",
    )

    flattened_features = in_channels * height * width

    print_layer(
        "Flatten",
        f"(N, {flattened_features})",
    )

    classifier_parameters = linear_parameters(
        flattened_features, NUM_CLASSES
    )
    total += classifier_parameters

    print_layer(
        "Linear",
        f"(N, {NUM_CLASSES})",
        classifier_parameters,
    )

    expected = EXPECTED_TOTALS[name]

    print("-" * 64)
    print(f"Calculated total: {total:,}")
    print(f"Expected total:   {expected:,}")

    if total != expected:
        raise ValueError(
            f"{name}: expected {expected:,} parameters, "
            f"but calculated {total:,}."
        )

    print("Status: PASS")

    return total, classifier_parameters


def verify_groups():
    if set(WIDTH_MODELS) != {"W1", "W2", "W3"}:
        raise ValueError("Incorrect width group membership.")

    if set(DEPTH_MODELS) != {"D1", "D2", "D3"}:
        raise ValueError("Incorrect depth group membership.")

    if set(WIDTH_MODELS) & set(DEPTH_MODELS):
        raise ValueError("Width and depth groups must be separate.")

    for name, channels in WIDTH_MODELS.items():
        if len(channels) != 2:
            raise ValueError(
                f"{name} must have exactly two convolutions."
            )

    for name, expected_depth in EXPECTED_DEPTHS.items():
        actual_depth = len(DEPTH_MODELS[name])

        if actual_depth != expected_depth:
            raise ValueError(
                f"{name} must have {expected_depth} convolutions."
            )

    if "W2" not in WIDTH_MODELS or "W2" in DEPTH_MODELS:
        raise ValueError("W2 must belong only to the width group.")

    print("Width and depth group verification: PASS")


def main():
    print("Exercise 4: Independent CNN Architecture Checker")

    verify_groups()

    models = {**WIDTH_MODELS, **DEPTH_MODELS}
    totals = {}

    for name, channels in models.items():
        total, classifier = check_architecture(name, channels)
        totals[name] = total

        if name in DEPTH_MODELS and classifier != 10250:
            raise ValueError(
                f"{name}: expected a 10,250-parameter classifier, "
                f"but calculated {classifier:,}."
            )

    print(f"\n{'=' * 64}")
    print("FINAL SUMMARY")
    print(f"{'=' * 64}")

    for name, total in totals.items():
        print(f"{name}: {total:>7,} parameters - PASS")

    print("\nDepth classifier verification: PASS")
    print("W2 width-only membership: PASS")
    print("All six architecture checks passed successfully.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)