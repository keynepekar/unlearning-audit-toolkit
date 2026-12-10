"""Measure false positives in named holdout lots at frozen loss cutoffs."""

import csv
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import TextIO

from .calibration import select_cutoffs, validate_targets
from .manifest import ROLES, Manifest
from .validation import LossExport


def load_lots(path: Path) -> dict[str, set[str]]:
    """Read named sets of holdout sample IDs."""
    lots: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["sample_id", "lot"]:
            raise ValueError("expected lots header: sample_id,lot")
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"lots line {reader.line_num}: expected two fields")
            sample, lot = (field.strip() for field in row)
            if not sample or not lot or sample in lots[lot]:
                raise ValueError(f"lots line {reader.line_num}: blank ID or duplicate sample/lot pair")
            lots[lot].add(sample)
    return dict(lots)


def compare_lots(
    export: LossExport, manifest: Manifest, lots: dict[str, set[str]], *,
    reference_lot: str, targets: tuple[float, ...],
) -> dict:
    """Calibrate once per model and cap, then apply the cutoff to every lot."""
    manifest.check_alignment(set(export.losses), set(export.sample_ids))
    validate_targets(targets)
    if "calibration" not in export.sample_ids:
        raise ValueError("transfer requires a separate calibration cohort")
    if len(lots) < 2 or any(not members for members in lots.values()):
        raise ValueError("transfer requires at least two non-empty lots")
    if reference_lot not in lots:
        raise ValueError("reference lot must be named in the lot assignments")

    holdout_indices = {sample: index for index, sample in enumerate(export.sample_ids["holdout"])}
    assigned = set().union(*lots.values())
    unknown = len(assigned - holdout_indices.keys())
    missing = len(holdout_indices.keys() - assigned)
    if unknown or missing:
        raise ValueError(
            f"lots must cover the holdout exactly ({missing} unassigned, {unknown} non-holdout or unknown IDs)"
        )
    lot_indices = {
        name: [holdout_indices[sample] for sample in lots[name]] for name in sorted(lots)
    }
    lot_sizes = {name: len(indices) for name, indices in lot_indices.items()}
    overlap = {name: len(lots[reference_lot] & lots[name]) for name in lot_indices}
    targets = tuple(sorted(targets))
    counts = export.counts
    models = {}
    for role in ROLES:
        model = manifest.models[role]
        values = export.losses[model]
        forget = sorted(values["forget"])
        holdout = {
            name: sorted(values["holdout"][index] for index in indices)
            for name, indices in lot_indices.items()
        }
        points = []
        for cap, (calibration_fp, threshold) in zip(targets, select_cutoffs(values["calibration"], targets)):
            forget_tp = 0 if threshold is None else bisect_right(forget, threshold)
            false_positives = {
                name: 0 if threshold is None else bisect_right(losses, threshold)
                for name, losses in holdout.items()
            }
            reference_fpr = false_positives[reference_lot] / lot_sizes[reference_lot]
            points.append({
                "target_fpr": cap,
                "rule": "all-negative" if threshold is None else "loss-lte",
                "threshold": threshold,
                "calibration_false_positives": calibration_fp,
                "calibration_n": counts["calibration"],
                "calibration_fpr": calibration_fp / counts["calibration"],
                "forget_true_positives": forget_tp,
                "forget_n": counts["forget"],
                "forget_tpr": forget_tp / counts["forget"],
                "lots": {
                    name: {
                        "false_positives": count,
                        "n": lot_sizes[name],
                        "fpr": count / lot_sizes[name],
                        "fpr_delta": count / lot_sizes[name] - reference_fpr,
                    }
                    for name, count in false_positives.items()
                },
            })
        models[role] = {"model": model, "points": points}
    return {
        "schema_version": 1,
        "manifest": manifest.as_dict(),
        "reference_lot": reference_lot,
        "reference_overlap": overlap,
        "models": models,
    }


def write_transfer_csv(document: dict, stream: TextIO) -> None:
    """Flatten the transfer result to one row per model, cap and lot."""
    fields = (
        "target_fpr", "rule", "threshold", "calibration_false_positives", "calibration_n",
        "calibration_fpr", "forget_true_positives", "forget_n", "forget_tpr",
    )
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow((
        "role", "model", *fields, "lot", "reference_lot", "reference_overlap",
        "false_positives", "n", "fpr", "fpr_delta",
    ))
    for role, model in document["models"].items():
        for point in model["points"]:
            for name, lot in point["lots"].items():
                writer.writerow((
                    role, model["model"], *(point[key] for key in fields), name,
                    document["reference_lot"], document["reference_overlap"][name],
                    lot["false_positives"], lot["n"], lot["fpr"], lot["fpr_delta"],
                ))
