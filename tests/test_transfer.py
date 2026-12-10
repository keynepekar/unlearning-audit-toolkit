import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unlearning_audit.calibration import select_cutoffs
from unlearning_audit.manifest import ROLES, Manifest
from unlearning_audit.metrics import compare_losses
from unlearning_audit.transfer import compare_lots, load_lots, write_transfer_csv
from unlearning_audit.validation import load_losses


class TransferTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.csv_file = self.root / "losses.csv"
        self.lot_file = self.root / "lots.csv"
        self.manifest_file = self.root / "manifest.json"
        self.output = self.root / "transfer.json"
        self.scores = {
            "forget": {"f1": 0.1, "f2": 0.2},
            "calibration": {"c1": 0.1, "c2": 0.2, "c3": 0.2, "c4": 0.3},
            "holdout": {"a1": 0, "a2": 0.1, "a3": 0.3, "a4": 0.4,
                        "b1": 0.1, "b2": 0.2, "b3": 0.21},
        }
        self.lots = {"A": {"a1", "a2", "a3", "a4"}, "B": {"b1", "b2", "b3"}}
        self.targets = (0.1, 0.25, 0.5, 0.75)
        self.manifest = Manifest("Scores", "Hand-written losses", dict(zip(ROLES, ("m0", "m1", "m2"))),
                                 {cohort: cohort for cohort in self.scores}, {"Data": "Synthetic"})
        self.manifest_file.write_text(json.dumps(self.manifest.as_dict()), encoding="utf-8")
        self.lot_file.write_text("sample_id,lot\n" + "".join(
            f"{sample},{name}\n" for name, ids in self.lots.items() for sample in sorted(ids)
        ), encoding="utf-8")
        self.write_losses()

    def write_losses(self, selected=None):
        with self.csv_file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "cohort", "model", "loss"))
            for cohort, values in self.scores.items():
                for sample, score in values.items():
                    if cohort == "holdout" and selected is not None and sample not in selected:
                        continue
                    for offset in range(3):
                        writer.writerow((sample, cohort, f"m{offset}", score + offset))

    def transfer(self):
        return compare_lots(load_losses(self.csv_file), self.manifest, self.lots,
                            reference_lot="A", targets=self.targets)

    def test_inclusive_cutoffs_ties_all_negative_and_denominators(self):
        with patch("unlearning_audit.transfer.select_cutoffs", wraps=select_cutoffs) as select:
            document = self.transfer()
        self.assertEqual(select.call_count, 3)
        for offset, model in enumerate(document["models"].values()):
            self.assertEqual([p["threshold"] for p in model["points"]],
                             [None, 0.1 + offset, 0.1 + offset, 0.2 + offset])
            for index, (point, calibration, forget, a, b) in enumerate(
                zip(model["points"], (0, 1, 1, 3), (0, 1, 1, 2), (0, 2, 2, 2), (0, 1, 1, 2))
            ):
                self.assertEqual(point["rule"], "all-negative" if index == 0 else "loss-lte")
                self.assertEqual((point["calibration_false_positives"], point["calibration_n"],
                                  point["calibration_fpr"]), (calibration, 4, calibration / 4))
                self.assertEqual((point["forget_true_positives"], point["forget_n"],
                                  point["forget_tpr"]), (forget, 2, forget / 2))
                self.assertEqual(point["lots"]["A"],
                                 dict(false_positives=a, n=4, fpr=a/4, fpr_delta=0))
                self.assertEqual(point["lots"]["B"],
                                 dict(false_positives=b, n=3, fpr=b/3, fpr_delta=b/3-a/4))

    def test_matches_separate_comparisons(self):
        document = self.transfer()
        for name, ids in self.lots.items():
            self.write_losses(selected=ids)
            comparison = compare_losses(load_losses(self.csv_file), self.manifest,
                                        targets=self.targets, repeats=0)
            for role, model in document["models"].items():
                for point, separate in zip(model["points"], comparison["models"][role]["calibrated_points"]):
                    self.assertEqual(separate, {
                        "target_fpr": point["target_fpr"],
                        "calibration_false_positives": point["calibration_false_positives"],
                        "false_positives": point["lots"][name]["false_positives"],
                        "true_positives": point["forget_true_positives"],
                        "fpr": point["lots"][name]["fpr"],
                        "tpr": point["forget_tpr"],
                    })

    def test_evaluation_changes_without_changing_the_cutoff(self):
        baseline = self.transfer()["models"]["before"]["points"]
        self.scores["holdout"]["b1"] = 5
        self.write_losses()
        changed = self.transfer()["models"]["before"]["points"]
        for previous, next_point in zip(baseline, changed):
            self.assertEqual({key: val for key, val in previous.items() if key != "lots"},
                             {key: val for key, val in next_point.items() if key != "lots"})
            self.assertEqual(previous["lots"]["A"], next_point["lots"]["A"])
        self.assertEqual(changed[1]["lots"]["B"]["false_positives"], 0)
        self.assertEqual(baseline[1]["lots"]["B"]["false_positives"], 1)

    def test_missing_lot_assignments_and_non_holdout_ids_are_rejected(self):
        self.lots["B"].remove("b1")
        self.lots["B"].add("c1")
        with self.assertRaisesRegex(ValueError, "1 unassigned, 1 non-holdout or unknown"):
            self.transfer()
        self.lots["B"].clear()
        with self.assertRaisesRegex(ValueError, "at least two non-empty lots"):
            self.transfer()

    def test_overlap_is_explicit_and_ids_are_unique_within_each_lot(self):
        self.lots["B"].add("a1")
        self.assertEqual(self.transfer()["reference_overlap"], {"A": 4, "B": 1})
        with self.lot_file.open("a", encoding="utf-8") as stream:
            stream.write("a1,B\n")
        self.assertEqual(load_lots(self.lot_file)["B"], self.lots["B"])
        with self.lot_file.open("a", encoding="utf-8") as stream:
            stream.write("a1,B\n")
        with self.assertRaisesRegex(ValueError, "duplicate sample/lot pair"):
            load_lots(self.lot_file)

    def test_cli_json_csv_and_input_protection(self):
        args = [sys.executable, "-m", "unlearning_audit", "transfer", self.csv_file,
                "--manifest", self.manifest_file, "--lots", self.lot_file, "--reference-lot", "A"]
        for cap in self.targets:
            args.extend(("--fpr", str(cap)))
        subprocess.run([*args, "--output", self.output], check=True, capture_output=True)
        expected = self.transfer()
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), expected)
        output = self.root / "transfer.csv"
        subprocess.run([*args, "--format", "csv", "--output", output], check=True, capture_output=True)
        stream = io.StringIO()
        write_transfer_csv(expected, stream)
        self.assertEqual(output.read_text(encoding="utf-8"), stream.getvalue())
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 24)
        self.assertEqual((rows[0]["rule"], rows[0]["threshold"]), ("all-negative", ""))
        self.assertEqual((rows[3]["lot"], rows[3]["false_positives"], rows[3]["n"]), ("B", "1", "3"))
        result = subprocess.run([*args, "--output", self.lot_file], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("output path must differ from every input", result.stderr)
        self.assertEqual(load_lots(self.lot_file), self.lots)
