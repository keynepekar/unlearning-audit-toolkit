"""Check raw image content across audit cohorts before exporting per-example losses."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

COHORTS = ("train", "calibration", "holdout")


def _index(images, labels, name, shape):
    """Group observations by exact logical pixel bytes, ignoring array strides."""
    if images.dtype != np.uint8 or images.ndim not in (3, 4) or not images.size:
        raise ValueError(f"{name} images must be nonempty uint8 arrays of rank 3 or 4")
    if images.shape[1:] != shape:
        raise ValueError(f"{name} image shape must match training")
    if labels.shape != (len(images),) or labels.dtype.kind not in "iu":
        raise ValueError(f"{name} requires one integer label per image")
    by_image = defaultdict(list)
    for i, (image, label) in enumerate(zip(images, labels, strict=True)):
        by_image[image.tobytes()].append((i, int(label)))
    return by_image


def _internal(index):
    repeated = [rows for rows in index.values() if len(rows) > 1]
    return {
        "rows": sum(map(len, index.values())),
        "distinct_images": len(index),
        "duplicated_images": len(repeated),
        "rows_in_duplicates": sum(map(len, repeated)),
        "conflicting_images": sum(len({label for _, label in rows}) > 1 for rows in repeated),
    }


def _cross(left, right, forget):
    shared = left.keys() & right.keys()
    counts = {
        "shared_images": len(shared),
        "left_rows": sum(len(left[key]) for key in shared),
        "right_rows": sum(len(right[key]) for key in shared),
        "conflicting_images": sum(
            len({label for _, label in left[key] + right[key]}) > 1 for key in shared
        ),
    }
    if forget is not None:
        for role, in_forget in (("forget", True), ("retain", False)):
            counts[f"right_rows_matching_{role}"] = sum(
                len(right[key]) for key in shared
                if any((i in forget) == in_forget for i, _ in left[key])
            )
    return counts


def inspect_images(*, train, calibration, holdout, forget_index=None):
    """Return aggregate overlap counts for three (images, labels) pairs."""
    cohorts = dict(train=train, calibration=calibration, holdout=holdout)
    shape = train[0].shape[1:]
    indices = {name: _index(images, labels, name, shape)
               for name, (images, labels) in cohorts.items()}
    forget = None
    if forget_index is not None:
        ids = np.asarray(forget_index)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < len(train[0])
                or np.any(ids < 0) or np.any(ids >= len(train[0])) or len(np.unique(ids)) != len(ids)):
            raise ValueError("forget_index must be a nonempty proper subset of distinct training indices")
        forget = set(map(int, ids))
    internal = {name: _internal(index) for name, index in indices.items()}
    pairs = {
        f"{left}_vs_{right}": _cross(indices[left], indices[right], forget if left == "train" else None)
        for left, right in combinations(COHORTS, 2)
    }
    review = any(c["duplicated_images"] for c in internal.values()) or any(
        p["shared_images"] for p in pairs.values()
    )
    return {"schema_version": 1, "review_required": review, "cohorts": internal, "pairs": pairs}


def load_audit(path):
    with np.load(path, allow_pickle=False) as data:
        cohorts = {name: (data[f"{name}_images"], data[f"{name}_labels"]) for name in COHORTS}
        forget = data["forget_index"] if "forget_index" in data else None
    return inspect_images(**cohorts, forget_index=forget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local NPZ containing raw arrays for all three cohorts")
    parser.add_argument("--fail-on-overlap", action="store_true", help="Exit 2 if duplicates need review")
    args = parser.parse_args()
    try:
        result = load_audit(args.archive)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        parser.exit(1, f"Image check failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 2 if args.fail_on_overlap and result["review_required"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
