"""Train and audit a small NumPy classifier using a local CIFAR-10 binary archive."""

import argparse
import csv
import hashlib
import json
import platform
import tarfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from unlearning_audit.calibration import select_cutoffs
from unlearning_audit.manifest import load_manifest
from unlearning_audit.metrics import compare_losses
from unlearning_audit.validation import load_losses

ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
CANDIDATES = ("ascent-retain", "retain-only", "ascent-only", "unchanged")


MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
EPOCHS = 45
BATCH = 128
ASCENT_STEPS = 8
RECOVERY_STEPS = 80
LEARNING_RATE = 0.0015
ASCENT_RATE = 0.0003
SPLIT_SEED = 10425


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_batch(archive, name):
    member = archive.getmember(f"cifar-10-batches-bin/{name}.bin")
    if not member.isfile() or member.size != 10000 * 3073:
        raise ValueError(f"Invalid CIFAR-10 batch: {name}")
    with archive.extractfile(member) as stream:
        rows = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10000, 3073)
    return rows[:, 1:].reshape(-1, 3, 32, 32), rows[:, 0].astype(np.int64)


def validate_pool(images, labels, forget):
    if images.shape != (10000, 3, 32, 32) or images.dtype != np.uint8:
        raise ValueError("Expected 10,000 uint8 images in channel-first order")
    if (labels.shape != (10000,) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels > 9)):
        raise ValueError("Expected one class from 0 to 9 per training image")
    if (forget.shape != (500,) or forget.dtype.kind not in "iu" or len(np.unique(forget)) != 500
            or np.any(forget < 0) or np.any(forget >= len(images))):
        raise ValueError("Expected 500 distinct in-range integer forget indices")


def load_inputs(archive_path, d25):
    if digest(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Expected the official CIFAR-10 binary archive (SHA-256 mismatch)")
    with tarfile.open(archive_path, mode="r:gz") as archive:
        test, test_labels = read_batch(archive, "test_batch")
        if d25 is None:
            images, labels = read_batch(archive, "data_batch_1")
            forget = np.random.default_rng(SPLIT_SEED).choice(len(images), size=500, replace=False)
            pool = "CIFAR-10 data_batch_1 with 500 random forget indices"
        else:
            with np.load(d25, allow_pickle=False) as data:
                images, labels, forget = (data[k] for k in ("x_train", "y_train", "forget_index"))
            pool = f"D25 local training pool and supplied forget indices, NPZ SHA-256 {digest(d25)}"
    validate_pool(images, labels, forget)
    return images, labels.astype(np.int64), forget.astype(np.int64), test, test_labels, pool


def check_disjoint(images, outside):
    seen = {image.tobytes() for image in images}
    if len(seen) != len(images):
        raise ValueError("Duplicate training images")
    for image in outside:
        key = image.tobytes()
        if key in seen:
            raise ValueError("Test image repeats training or test content")
        seen.add(key)


def choose_audit_panels(labels, candidates, forget_labels):
    # Match each panel's class proportions exactly to the forget set.
    rng = np.random.default_rng(SPLIT_SEED)
    calibration, evaluation = [], []
    for class_id, forget_count in enumerate(np.bincount(forget_labels, minlength=10)):
        size = int(2 * forget_count)
        eligible = candidates[labels[candidates] == class_id]
        if len(eligible) < 2 * size:
            raise ValueError(f"Insufficient held-out records for class {class_id}")
        chosen = rng.choice(eligible, size=2 * size, replace=False)
        calibration.extend(chosen[:size])
        evaluation.extend(chosen[size:])
    return np.asarray(calibration, dtype=int), np.asarray(evaluation, dtype=int)


def prepare_features(images):
    pooled = images.reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5), dtype=np.float32) / 255
    return ((pooled - MEAN[None, :, None, None]) / STD[None, :, None, None]).reshape(-1, 192)


class Classifier:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.parameters = [
            (rng.standard_normal((192, 256), dtype=np.float32) * np.sqrt(2 / 192)).astype(np.float32),
            np.zeros(256, dtype=np.float32),
            (rng.standard_normal((256, 10), dtype=np.float32) * np.sqrt(2 / 256)).astype(np.float32),
            np.zeros(10, dtype=np.float32),
        ]

    def copy(self):
        model = Classifier(0)
        model.parameters = [parameter.copy() for parameter in self.parameters]
        return model

    def predict(self, features):
        w1, b1, w2, b2 = self.parameters
        hidden = np.maximum(features @ w1 + b1, 0)
        return hidden @ w2 + b2, hidden

    def losses(self, features, labels):
        logits, _ = self.predict(features)
        logits -= logits.max(axis=1, keepdims=True)
        loss = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(labels)), labels]
        if not np.isfinite(loss).all():
            raise FloatingPointError("The run produced nonfinite cross-entropy")
        return loss, logits.argmax(axis=1) == labels


def minibatches(indices, rng):
    while True:
        order = rng.permutation(indices)
        for start in range(0, len(order), BATCH):
            yield order[start:start + BATCH]


def optimize(model, features, labels, batches, steps, rate, direction=1):
    """Run Adam with fresh moments for one training or update phase."""
    parameters = model.parameters
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    for step in range(1, steps + 1):
        ids = next(batches)
        x = features[ids]
        logits, hidden = model.predict(x)
        logits -= logits.max(axis=1, keepdims=True)
        residual = np.exp(logits)
        residual /= residual.sum(axis=1, keepdims=True)
        residual[np.arange(len(ids)), labels[ids]] -= 1
        residual *= np.float32(direction / len(ids))
        hidden_grad = (residual @ parameters[2].T) * (hidden > 0)
        gradients = [x.T @ hidden_grad, hidden_grad.sum(axis=0), hidden.T @ residual, residual.sum(axis=0)]
        for parameter, m, v, gradient in zip(parameters, first, second, gradients):
            m *= 0.9
            m += 0.1 * gradient
            v *= 0.999
            v += 0.001 * gradient**2
            parameter -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)


def fit(model, features, labels, indices, seed, steps, rate, direction=1):
    optimize(model, features, labels, minibatches(indices, np.random.default_rng(seed)), steps, rate, direction)


def train_models(features, labels, forget, seed, candidate):
    if candidate not in CANDIDATES:
        raise ValueError("Unknown update method")
    train = np.arange(len(features))
    retain = np.setdiff1d(train, forget)
    original, retrained = Classifier(seed), Classifier(seed)
    for model, rows in ((original, train), (retrained, retain)):
        steps = EPOCHS * ((len(rows) + BATCH - 1) // BATCH)
        fit(model, features, labels, rows, seed + 10, steps, LEARNING_RATE)
    updated = original.copy()
    if candidate in ("ascent-retain", "ascent-only"):
        fit(updated, features, labels, forget, seed + 30, ASCENT_STEPS, ASCENT_RATE, direction=-1)
    if candidate in ("ascent-retain", "retain-only"):
        fit(updated, features, labels, retain, seed + 20, RECOVERY_STEPS, LEARNING_RATE)
    return {"original": original, candidate: updated, "retrained": retrained}


def export_losses(path, models, panels):
    accuracies = {}
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sample_id", "cohort", "model", "loss"))
        for name, model in models.items():
            accuracies[name] = {}
            for cohort, (indices, features, labels) in panels.items():
                losses, correct = model.losses(features[indices], labels[indices])
                accuracies[name][cohort] = float(correct.mean())
                if cohort == "retain":
                    continue
                source = "train" if cohort == "forget" else "test"
                for idx, loss in zip(indices, losses, strict=True):
                    writer.writerow((f"{source}-{idx:05d}", cohort, name, float(loss)))
    return accuracies


def compare_cutoffs(values):
    """Contrast the course and toolkit conventions at a 1% calibration budget."""
    calibration = sorted(values["calibration"])
    strict = calibration[len(calibration) // 100]
    _, inclusive = select_cutoffs(tuple(calibration), (0.01,))[0]
    result = {"strict_upper": strict, "inclusive_upper": inclusive}
    for cohort in ("calibration", "forget", "holdout"):
        losses = values[cohort]
        result[cohort] = {
            "course_flags": sum(loss < strict for loss in losses),
            "toolkit_flags": sum(loss <= inclusive for loss in losses) if inclusive is not None else 0,
        }
    return result


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def run(output, inputs, seed, candidate):
    images, labels, forget, test, test_labels, pool = inputs
    check_disjoint(images, test)
    calibration, holdout = choose_audit_panels(test_labels, np.arange(len(test)), labels[forget])
    features = prepare_features(images)
    outside = prepare_features(test)
    panels = {
        "forget": (forget, features, labels),
        "retain": (np.setdiff1d(np.arange(len(images)), forget), features, labels),
        "calibration": (calibration, outside, test_labels),
        "holdout": (holdout, outside, test_labels),
    }
    output.mkdir()
    models = train_models(features, labels, forget, seed, candidate)
    accuracy = export_losses(output / "losses.csv", models, panels)
    write_json(output / "accuracy.json", accuracy)
    manifest = {
        "schema_version": 1,
        "title": f"CIFAR-10 unlearning audit ({candidate})",
        "loss_definition": "Float32 cross-entropy on the true class using maximum-shifted logits.",
        "models": {"before": "original", "candidate": candidate, "reference": "retrained"},
        "cohorts": {
            "forget": "Training examples selected for removal.",
            "calibration": "Class-matched official test rows used to select loss cutoffs.",
            "holdout": "Separate class-matched official test rows for evaluation.",
        },
        "provenance": {
            "Training seed": str(seed),
            "Protocol": f"cifar10-mlp-{candidate}-v1",
            "Pool": pool,
            "Dataset": f"CIFAR-10 binary, University of Toronto, SHA-256 {ARCHIVE_SHA256}",
            "Split": f"Seed {SPLIT_SEED}. Two test rows per forget example per panel within each class.",
            "Training": f"192-256-10 ReLU, Adam, {EPOCHS} epochs, batch {BATCH}, rate {LEARNING_RATE}.",
            "Update": (f"{candidate}. Ascent when enabled: {ASCENT_STEPS} steps at {ASCENT_RATE}. "
                       f"Retain tuning when enabled: {RECOVERY_STEPS} steps at {LEARNING_RATE}."),
            "Reference": "Same initialization and training procedure on retained examples alone.",
            "Environment": f"Python {platform.python_version()}, NumPy {np.__version__}",
        },
    }
    write_json(output / "manifest.json", manifest)
    export = load_losses(output / "losses.csv")
    cutoffs = {model: compare_cutoffs(values) for model, values in export.losses.items()}
    write_json(output / "cutoffs.json", cutoffs)
    metrics = compare_losses(
        export, load_manifest(output / "manifest.json"),
        targets=(0.01,), repeats=400, seed=SPLIT_SEED, include_fingerprints=True, include_loss_gaps=True,
    )
    write_json(output / "metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official cifar-10-binary.tar.gz")
    parser.add_argument("output", type=Path, help="New directory for this run")
    parser.add_argument("--d25", type=Path, help="Optional local D25 NPZ training pool and forget indices")
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--candidate", choices=CANDIDATES, default="ascent-retain")
    args = parser.parse_args()
    if not 0 <= args.training_seed < 2**32:
        parser.error("--training-seed must be a uint32")
    try:
        run(args.output, load_inputs(args.archive, args.d25), args.training_seed, args.candidate)
    except (OSError, ValueError, KeyError, EOFError, TypeError, tarfile.TarError, BadZipFile, FloatingPointError) as exc:
        parser.exit(1, f"CIFAR-10 demo failed: {exc}\n")
    print(f"Wrote CIFAR-10 audit to {args.output}")


if __name__ == "__main__":
    main()
