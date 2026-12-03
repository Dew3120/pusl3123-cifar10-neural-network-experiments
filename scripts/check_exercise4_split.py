from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

EXPECTED_TRAIN_COUNT = 45_000
EXPECTED_VAL_COUNT = 5_000
EXPECTED_TOTAL_COUNT = EXPECTED_TRAIN_COUNT + EXPECTED_VAL_COUNT
EXPECTED_CHANNEL_ORDER = ["R", "G", "B"]
EXPECTED_HASH_FILES = ["train_indices.npy", "validation_indices.npy"]
EXPECTED_FINGERPRINT = "042473da3d90966439bab8b15c112085018c8399184aa3f452450c29e47ff0f9"


class ValidationError(Exception):
    def __init__(self, check_name: str, message: str) -> None:
        super().__init__(message)
        self.check_name = check_name
        self.message = message


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compute_split_fingerprint(split_dir: Path, files_in_hash_order: object) -> str:
    if files_in_hash_order != EXPECTED_HASH_FILES:
        raise ValidationError(
            "files_in_hash_order",
            f"split_metadata.json 'files_in_hash_order' must be {EXPECTED_HASH_FILES}, got {files_in_hash_order!r}.",
        )

    concatenated_digests = bytearray()
    for filename in EXPECTED_HASH_FILES:
        file_path = split_dir / filename
        if not file_path.is_file():
            raise ValidationError(
                "split_files_exist",
                f"File listed in 'files_in_hash_order' not found: {file_path}",
            )
        concatenated_digests.extend(hashlib.sha256(file_path.read_bytes()).digest())

    return hashlib.sha256(bytes(concatenated_digests)).hexdigest()


def verify_split_and_normalisation(split_dir: Path, norm_path: Path) -> dict[str, object]:
    meta_path = split_dir / "split_metadata.json"
    train_path = split_dir / EXPECTED_HASH_FILES[0]
    val_path = split_dir / EXPECTED_HASH_FILES[1]

    for required_path in (meta_path, train_path, val_path, norm_path):
        if not required_path.is_file():
            raise ValidationError("files_exist", f"Required file not found: {required_path}")

    split_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    norm_meta = json.loads(norm_path.read_text(encoding="utf-8"))

    train_idx = np.load(train_path, allow_pickle=False)
    val_idx = np.load(val_path, allow_pickle=False)

    if train_idx.ndim != 1 or not np.issubdtype(train_idx.dtype, np.integer):
        raise ValidationError(
            "array_format",
            f"train_indices.npy must be a 1D integer array, got shape={train_idx.shape}, dtype={train_idx.dtype}.",
        )
    if val_idx.ndim != 1 or not np.issubdtype(val_idx.dtype, np.integer):
        raise ValidationError(
            "array_format",
            f"validation_indices.npy must be a 1D integer array, got shape={val_idx.shape}, dtype={val_idx.dtype}.",
        )

    if len(train_idx) != EXPECTED_TRAIN_COUNT:
        raise ValidationError(
            "split_counts",
            f"Expected {EXPECTED_TRAIN_COUNT} training indices, got {len(train_idx)}.",
        )
    if len(val_idx) != EXPECTED_VAL_COUNT:
        raise ValidationError(
            "split_counts",
            f"Expected {EXPECTED_VAL_COUNT} validation indices, got {len(val_idx)}.",
        )

    if not _is_exact_int(split_meta.get("training_count")) or split_meta["training_count"] != EXPECTED_TRAIN_COUNT:
        raise ValidationError(
            "split_metadata_counts",
            f"split_metadata.json training_count must be {EXPECTED_TRAIN_COUNT}, got {split_meta.get('training_count')!r}.",
        )
    if not _is_exact_int(split_meta.get("validation_count")) or split_meta["validation_count"] != EXPECTED_VAL_COUNT:
        raise ValidationError(
            "split_metadata_counts",
            f"split_metadata.json validation_count must be {EXPECTED_VAL_COUNT}, got {split_meta.get('validation_count')!r}.",
        )

    if np.unique(train_idx).size != train_idx.size:
        raise ValidationError("duplicate_indices", "Duplicate indices found within train_indices.npy.")
    if np.unique(val_idx).size != val_idx.size:
        raise ValidationError("duplicate_indices", "Duplicate indices found within validation_indices.npy.")

    overlap = np.intersect1d(train_idx, val_idx)
    if overlap.size > 0:
        raise ValidationError(
            "overlapping_indices",
            f"Found {overlap.size} overlapping index(es) between training and validation splits (e.g. {int(overlap[0])}).",
        )

    combined_sorted = np.sort(np.concatenate([train_idx, val_idx]))
    expected_indices = np.arange(EXPECTED_TOTAL_COUNT, dtype=combined_sorted.dtype)
    if not np.array_equal(combined_sorted, expected_indices):
        raise ValidationError(
            "index_coverage",
            f"Combined sorted indices must equal 0..{EXPECTED_TOTAL_COUNT - 1} with each index appearing once.",
        )

    recomputed_fp = compute_split_fingerprint(split_dir, split_meta.get("files_in_hash_order"))
    split_meta_fp = split_meta.get("split_sha256")
    norm_meta_fp = norm_meta.get("split_sha256")

    if split_meta_fp != recomputed_fp:
        raise ValidationError(
            "fingerprint_match",
            f"split_metadata.json split_sha256 ({split_meta_fp}) does not match recomputed fingerprint ({recomputed_fp}).",
        )
    if norm_meta_fp != recomputed_fp:
        raise ValidationError(
            "fingerprint_match",
            f"normalisation_stats.json split_sha256 ({norm_meta_fp}) does not match recomputed fingerprint ({recomputed_fp}).",
        )
    if recomputed_fp != EXPECTED_FINGERPRINT:
        raise ValidationError(
            "fingerprint_expected",
            f"Recomputed fingerprint ({recomputed_fp}) does not match expected fingerprint ({EXPECTED_FINGERPRINT}).",
        )

    norm_train_count = norm_meta.get("training_count")
    if not _is_exact_int(norm_train_count) or norm_train_count != EXPECTED_TRAIN_COUNT:
        raise ValidationError(
            "normalisation_training_count",
            f"normalisation_stats.json training_count must be {EXPECTED_TRAIN_COUNT}, got {norm_train_count!r}.",
        )

    channel_order = norm_meta.get("channel_order")
    if channel_order != EXPECTED_CHANNEL_ORDER:
        raise ValidationError(
            "normalisation_channel_order",
            f"normalisation_stats.json channel_order must be {EXPECTED_CHANNEL_ORDER}, got {channel_order!r}.",
        )

    means = norm_meta.get("mean")
    if not (isinstance(means, list) and len(means) == 3 and all(_is_real_number(v) and math.isfinite(v) for v in means)):
        raise ValidationError(
            "normalisation_mean",
            f"normalisation_stats.json mean must contain three finite numbers, got {means!r}.",
        )

    stds = norm_meta.get("std")
    if not (isinstance(stds, list) and len(stds) == 3 and all(_is_real_number(v) and math.isfinite(v) and v > 0 for v in stds)):
        raise ValidationError(
            "normalisation_std",
            f"normalisation_stats.json std must contain three finite, positive numbers, got {stds!r}.",
        )

    return {
        "training_count": int(len(train_idx)),
        "validation_count": int(len(val_idx)),
        "split_sha256": recomputed_fp,
    }


def run_self_test(split_dir: Path, norm_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        # Case 1: Wrong fingerprint in temporary copy
        bad_fp_split = tmp_root / "bad_fingerprint" / "split_indices"
        shutil.copytree(split_dir, bad_fp_split)
        bad_fp_norm = tmp_root / "bad_fingerprint" / "normalisation_stats.json"
        shutil.copy2(norm_path, bad_fp_norm)

        meta_path = bad_fp_split / "split_metadata.json"
        bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bad_meta["split_sha256"] = "0" * 64
        meta_path.write_text(json.dumps(bad_meta, indent=2), encoding="utf-8")

        try:
            verify_split_and_normalisation(bad_fp_split, bad_fp_norm)
        except ValidationError as exc:
            if exc.check_name != "fingerprint_match":
                raise RuntimeError(
                    f"Self-test failed: wrong fingerprint rejected by unexpected check '{exc.check_name}': {exc.message}"
                ) from exc
            print(f"Self-test [wrong fingerprint]: REJECTED by check '{exc.check_name}' - {exc.message}")
        else:
            raise RuntimeError("Self-test failed: deliberately wrong fingerprint was accepted.")

        # Case 2: Overlapping indices in temporary copy
        overlap_split = tmp_root / "overlapping_indices" / "split_indices"
        shutil.copytree(split_dir, overlap_split)
        overlap_norm = tmp_root / "overlapping_indices" / "normalisation_stats.json"
        shutil.copy2(norm_path, overlap_norm)

        train_arr = np.load(overlap_split / "train_indices.npy", allow_pickle=False).copy()
        val_arr = np.load(overlap_split / "validation_indices.npy", allow_pickle=False)
        train_arr[0] = val_arr[0]
        np.save(overlap_split / "train_indices.npy", train_arr, allow_pickle=False)

        try:
            verify_split_and_normalisation(overlap_split, overlap_norm)
        except ValidationError as exc:
            if exc.check_name != "overlapping_indices":
                raise RuntimeError(
                    f"Self-test failed: overlapping indices rejected by unexpected check '{exc.check_name}': {exc.message}"
                ) from exc
            print(f"Self-test [overlapping indices]: REJECTED by check '{exc.check_name}' - {exc.message}")
        else:
            raise RuntimeError("Self-test failed: deliberately overlapping indices were accepted.")

        # Case 3: Incorrect filenames in files_in_hash_order
        bad_names_split = tmp_root / "bad_hash_filenames" / "split_indices"
        shutil.copytree(split_dir, bad_names_split)
        bad_names_norm = tmp_root / "bad_hash_filenames" / "normalisation_stats.json"
        shutil.copy2(norm_path, bad_names_norm)

        bad_names_meta_path = bad_names_split / "split_metadata.json"
        bad_names_meta = json.loads(bad_names_meta_path.read_text(encoding="utf-8"))
        bad_names_meta["files_in_hash_order"] = ["train_indices.npy", "split_metadata.json"]
        bad_names_meta_path.write_text(json.dumps(bad_names_meta, indent=2), encoding="utf-8")

        try:
            verify_split_and_normalisation(bad_names_split, bad_names_norm)
        except ValidationError as exc:
            if exc.check_name != "files_in_hash_order":
                raise RuntimeError(
                    f"Self-test failed: incorrect filenames rejected by unexpected check '{exc.check_name}': {exc.message}"
                ) from exc
            print(f"Self-test [incorrect filenames]: REJECTED by check '{exc.check_name}' - {exc.message}")
        else:
            raise RuntimeError("Self-test failed: deliberately incorrect filenames were accepted.")

        # Case 4: Reversed filename order in files_in_hash_order
        bad_order_split = tmp_root / "bad_hash_order" / "split_indices"
        shutil.copytree(split_dir, bad_order_split)
        bad_order_norm = tmp_root / "bad_hash_order" / "normalisation_stats.json"
        shutil.copy2(norm_path, bad_order_norm)

        bad_order_meta_path = bad_order_split / "split_metadata.json"
        bad_order_meta = json.loads(bad_order_meta_path.read_text(encoding="utf-8"))
        bad_order_meta["files_in_hash_order"] = ["validation_indices.npy", "train_indices.npy"]
        bad_order_meta_path.write_text(json.dumps(bad_order_meta, indent=2), encoding="utf-8")

        try:
            verify_split_and_normalisation(bad_order_split, bad_order_norm)
        except ValidationError as exc:
            if exc.check_name != "files_in_hash_order":
                raise RuntimeError(
                    f"Self-test failed: wrong filename order rejected by unexpected check '{exc.check_name}': {exc.message}"
                ) from exc
            print(f"Self-test [wrong filename order]: REJECTED by check '{exc.check_name}' - {exc.message}")
        else:
            raise RuntimeError("Self-test failed: deliberately reversed filename order was accepted.")

    print("Self-test passed: all invalid inputs were rejected by the expected checks.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Exercise 4 saved CIFAR-10 split indices and normalisation metadata."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-tests on temporary copies to confirm invalid inputs are rejected.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    split_dir = repo_root / "results" / "split_indices"
    norm_path = repo_root / "results" / "normalisation" / "normalisation_stats.json"

    try:
        if args.self_test:
            run_self_test(split_dir, norm_path)
            return 0

        result = verify_split_and_normalisation(split_dir, norm_path)
        print(f"Training indices: {result['training_count']}")
        print(f"Validation indices: {result['validation_count']}")
        print(f"Split fingerprint (SHA-256): {result['split_sha256']}")
        print("All split and normalisation metadata checks passed.")
        return 0
    except (ValidationError, RuntimeError, OSError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            print(f"ERROR [{exc.check_name}]: {exc.message}", file=sys.stderr)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
