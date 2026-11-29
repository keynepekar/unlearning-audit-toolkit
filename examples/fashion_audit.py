"""Audit a retain-only CNN update with a measurable Fashion-MNIST positive control."""

import argparse
import csv
import gzip
import json
import os
from copy import deepcopy
from hashlib import md5
from pathlib import Path
from struct import unpack_from
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from unlearning_audit.manifest import Manifest
from unlearning_audit.metrics import compare_losses
from unlearning_audit.validation import load_losses

BATCH = 256
DEFAULT_SPLIT_SEED = 20261125
FILES = {
    "train-images-idx3-ubyte.gz": ("8d4fb7e6c68d591d4c3dfef9ec88bf0d", (60000, 28, 28), 2051),
    "train-labels-idx1-ubyte.gz": ("25c81989df183df01b3e8a0aad5dffbe", (60000,), 2049),
    "t10k-images-idx3-ubyte.gz": ("bef4ecab320f06d8554ea6380940ec79", (10000, 28, 28), 2051),
    "t10k-labels-idx1-ubyte.gz": ("bb300cfdad3c16e7a12a480ee83cd310", (10000,), 2049),
}


def read_fashion(directory):
    arrays = []
    for name, (digest, shape, magic) in FILES.items():
        compressed = (directory / name).read_bytes()
        if md5(compressed, usedforsecurity=False).hexdigest() != digest:
            raise ValueError(f"Fashion-MNIST checksum mismatch: {name}")
        raw = gzip.decompress(compressed)
        header = (magic, *shape)
        if unpack_from(">" + "I" * len(header), raw) != header:
            raise ValueError(f"Invalid Fashion-MNIST header: {name}")
        arrays.append(np.frombuffer(raw, dtype=np.uint8, offset=4 * len(header)).reshape(shape))
    train_images, train_labels, test_images, test_labels = arrays
    return np.concatenate((train_images, test_images)), np.concatenate((train_labels, test_labels))


def split_rows(labels, seed=DEFAULT_SPLIT_SEED):
    rng = np.random.default_rng(seed)
    by_class = [rng.choice(np.flatnonzero(labels[:60000] == label), 500, replace=False) for label in range(10)]
    forget = np.sort(np.concatenate([rows[:100] for rows in by_class]))
    retain = np.sort(np.concatenate([rows[100:] for rows in by_class]))
    return retain, forget, np.arange(60000, 70000)


def partition_test(labels, test_rows, seed):
    rng = np.random.default_rng(seed)
    classes = [rng.permutation(test_rows[labels[test_rows] == label]) for label in range(10)]
    return {
        "holdout": np.sort(np.concatenate([rows[:500] for rows in classes])),
        "calibration": np.sort(np.concatenate([rows[500:800] for rows in classes])),
        "utility": np.sort(np.concatenate([rows[800:] for rows in classes])),
    }


def train(images, labels, rows, seed, epochs, model=None):
    torch.manual_seed(seed)
    if model is None:
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        ).to(images.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = torch.as_tensor(rng.permutation(rows), device=images.device)
        for batch in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(images[batch]), labels[batch]).backward()
            optimizer.step()
    return model


def stable_cross_entropy(logits, expected):
    """Preserve small losses by adding the true-class contribution in log space."""
    scores = logits.to(dtype=torch.float64)
    targets = expected[:, None]
    margins = scores - scores.gather(1, targets)
    margins.scatter_(1, targets, -torch.inf)
    other = torch.logsumexp(margins, dim=1)
    return torch.logaddexp(torch.zeros_like(other), other)


@torch.inference_mode()
def score(model, images, labels, rows, *, stable):
    model.eval()
    losses, correct = [], []
    for batch in torch.as_tensor(rows, device=images.device).split(BATCH):
        logits = model(images[batch])
        expected = labels[batch]
        loss = stable_cross_entropy(logits, expected) if stable else F.cross_entropy(logits, expected, reduction="none")
        losses.append(loss)
        correct.append(logits.argmax(1) == expected)
    return torch.cat(losses).cpu().numpy(), torch.cat(correct).cpu().numpy()


def write_run(folder, models, images, labels, class_labels, cohorts, seed, split_seed):
    folder.mkdir()
    partitioned = "calibration" in cohorts
    loss_definition = "Float32 categorical cross-entropy from logits"
    descriptions = {"forget": "1,000 stratified official training rows",
                    "holdout": f"{len(cohorts['holdout']):,} official test rows"}
    provenance = {"Dataset": "Zalando Research Fashion-MNIST", "Protocol": "fashion-cnn-control-v1",
                  "Training seed": str(seed)}
    if partitioned:
        descriptions.update(calibration="3,000 separate official test rows",
                            utility="2,000 separate official test rows")
        provenance["Protocol"] = "fashion-cnn-partitioned-v2"
        loss_definition = "Float64 categorical cross-entropy from float32 logits, evaluated with logaddexp"
    if partitioned or split_seed != DEFAULT_SPLIT_SEED:
        provenance["Split seed"] = str(split_seed)
    manifest = Manifest.from_dict({
        "schema_version": 1, "title": "Fashion-MNIST retain-only audit",
        "loss_definition": loss_definition,
        "models": {role: role for role in models},
        "cohorts": descriptions,
        "provenance": provenance,
    })
    accuracy = {}
    utility_by_class = {}
    losses_path = folder / "losses.csv"
    with losses_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sample_id", "cohort", "model", "loss"))
        for role, model in models.items():
            for cohort, rows in cohorts.items():
                losses, correct = score(model, images, labels, rows, stable=partitioned)
                accuracy[f"{role}_{cohort}"] = float(correct.mean())
                if cohort == "utility":
                    utility_by_class[role] = {}
                    for label in range(10):
                        mask = class_labels[rows] == label
                        utility_by_class[role][str(label)] = {
                            "count": int(mask.sum()), "accuracy": float(correct[mask].mean()),
                            "mean_loss": float(losses[mask].mean(dtype=np.float64)),
                        }
                writer.writerows((f"fashion-{row:05d}", cohort, role, loss)
                                 for row, loss in zip(rows, losses.tolist(), strict=True))
    (folder / "manifest.json").write_text(json.dumps(manifest.as_dict(), indent=2) + "\n", encoding="utf-8")
    targets = (0.001, 0.01, 0.10) if partitioned else (0.01, 0.10)
    metrics = compare_losses(load_losses(losses_path), manifest, include_fingerprints=True,
                             include_loss_gaps=partitioned, targets=targets)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    auc = {role: model["auc"] for role, model in metrics["models"].items()}
    result = {"seed": seed, "auc": auc, "deltas": metrics["auc_deltas"], "accuracy": accuracy}
    if partitioned:
        result["utility_by_class"] = utility_by_class
        result["calibrated_points"] = {role: metrics["models"][role]["calibrated_points"] for role in models}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--partition-test", action="store_true",
                        help="use separate calibration, holdout and utility test rows")
    if (args := parser.parse_args()).seeds < 1:
        parser.error("--seeds must be positive")
    if args.split_seed < 0:
        parser.error("--split-seed must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    pixels, class_labels = read_fashion(args.dataset)
    retain, forget, holdout = split_rows(class_labels, args.split_seed)
    cohorts = {"forget": forget, "holdout": holdout}
    if args.partition_test:
        cohorts.update(partition_test(class_labels, holdout, args.split_seed))
    training = np.sort(np.concatenate((retain, forget)))
    images = torch.as_tensor(pixels[:, None]).to(device=args.device, dtype=torch.float32).div_(255)
    labels = torch.as_tensor(class_labels).to(device=args.device, dtype=torch.long)
    args.output.mkdir()
    runs = []
    started = perf_counter()
    for seed in range(42, 42 + args.seeds):
        before = train(images, labels, training, seed, 30)
        reference = train(images, labels, retain, seed, 30)
        candidate = train(images, labels, retain, seed + 20000, 10, deepcopy(before))
        run = write_run(args.output / f"seed-{seed}", {"before": before, "candidate": candidate,
                        "reference": reference}, images, labels, class_labels, cohorts, seed, args.split_seed)
        runs.append(run)
        print(f"Seed {seed}: {run['auc']}", flush=True)
    summary = {"device": args.device, "torch": torch.__version__, "numpy": np.__version__,
               "seconds": perf_counter() - started, "split_seed": args.split_seed,
               "cohort_sizes": {cohort: len(rows) for cohort, rows in cohorts.items()}, "runs": runs}
    if args.device == "cuda":
        summary.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
