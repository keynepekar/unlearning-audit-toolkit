import csv
import unittest
from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from unlearning_audit.manifest import load_manifest
from unlearning_audit.metrics import compare_losses
from unlearning_audit.output import write_artifact
from unlearning_audit.report import _display_roc, render_report, render_roc_csv, render_summary_csv, write_roc_csv
from unlearning_audit.validation import load_losses

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.metrics = compare_losses(
            load_losses(EXAMPLES / "comparison.csv"),
            load_manifest(EXAMPLES / "manifest.json"),
            repeats=0,
        )

    def test_escapes_title_and_provenance(self):
        self.metrics["manifest"]["title"] = '<script>alert("title")</script>'
        self.metrics["manifest"]["provenance"] = {"<b>data</b>": "<img src=x>"}
        html = render_report(self.metrics)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img src=x>", html)
        self.assertIn("&lt;b&gt;data&lt;/b&gt;", html)
        self.assertIn("ROC curves for the three models", html)
        self.assertIn("1.000", html)

    def test_rare_rates_keep_their_meaning_in_html(self):
        from unlearning_audit.report import _rate

        for rate, expected in (
            (0, "0.00%"), (1 / 25000, "0.004%"), (0.01, "1.00%"),
            (24999 / 25000, "99.996%"), (1 - 1e-12, "&gt;99.99%"), (1, "100.00%"),
        ):
            with self.subTest(rate=rate):
                self.assertEqual(_rate(rate), expected)

    def test_small_nonzero_fpr_in_both_tables(self):
        data = load_losses(EXAMPLES / "comparison.csv")
        spec = load_manifest(EXAMPLES / "manifest.json")
        ids = dict(data.sample_ids, holdout=tuple(map(str, range(25000))), calibration=("c1", "c2"))
        losses = {
            name: dict(rows, forget=(0.1, 0.15), holdout=(0.05,) + (0.9,) * 24999,
                       calibration=(0.2, 0.4))
            for name, rows in data.losses.items()
        }
        metrics = compare_losses(
            replace(data, sample_ids=ids, losses=losses),
            replace(spec, cohorts=dict(spec.cohorts, calibration="Independent examples")),
            targets=(0.5,), repeats=0,
        )
        self.assertEqual(render_report(metrics).count("0.004% <small>(1/25000)"), 6)
        rows = list(csv.DictReader(StringIO(render_summary_csv(metrics))))
        self.assertTrue(all(float(row["fpr"]) == 1 / 25000 for row in rows))

    def test_tied_calibration_fallback_with_and_without_bounds(self):
        data = load_losses(EXAMPLES / "comparison.csv")
        spec = load_manifest(EXAMPLES / "manifest.json")
        data = replace(
            data, sample_ids=dict(data.sample_ids, calibration=("a", "b", "c", "d")),
            losses={name: dict(rows, calibration=(0.05, 0.05, 0.2, 0.4))
                    for name, rows in data.losses.items()},
        )
        spec = replace(spec, cohorts=dict(spec.cohorts, calibration="Independent examples"))
        for iid in (False, True):
            with self.subTest(iid=iid):
                metrics = compare_losses(data, spec, targets=(0.25, 0.5), repeats=0, iid_holdout=iid)
                html = render_report(metrics)
                # Only the first cap falls back. Both caps have zero holdout events.
                self.assertEqual(html.count("All-negative rule"), 3)
                self.assertIn("no numerical threshold", html)
                self.assertEqual("95% upper FPR bound" in html, iid)

    def test_rejects_inconsistent_result(self):
        self.metrics["models"]["before"]["operating_points"][0]["fpr"] = 0.01
        with self.assertRaisesRegex(ValueError, "rates do not match counts"):
            render_report(self.metrics)

    def test_rejects_invalid_curve(self):
        self.metrics["models"]["before"]["roc"][-1] = [2, 3]
        with self.assertRaisesRegex(ValueError, "curve endpoints"):
            render_report(self.metrics)

    def test_rejects_intervals_without_bootstrap(self):
        self.metrics["auc_deltas"]["candidate_minus_before"]["interval"] = [-1, 0]
        with self.assertRaisesRegex(ValueError, "AUC intervals do not match"):
            render_report(self.metrics)

    def test_reports_require_the_same_bootstrap_settings_as_compare(self):
        for repeats, message in ((10, "bootstrap repeats"), (200, "AUC intervals do not match")):
            with self.subTest(repeats=repeats):
                self.metrics["bootstrap"]["repeats"] = repeats
                with self.assertRaisesRegex(ValueError, message):
                    render_report(self.metrics)

    def test_tiny_cohorts_can_skip_intervals_with_bootstrap_enabled(self):
        export = load_losses(EXAMPLES / "comparison.csv")
        singleton = replace(
            export,
            sample_ids={cohort: ids[:1] for cohort, ids in export.sample_ids.items()},
            losses={model: {cohort: losses[:1] for cohort, losses in values.items()}
                    for model, values in export.losses.items()},
        )
        metrics = compare_losses(singleton, load_manifest(EXAMPLES / "manifest.json"), repeats=200)
        self.assertTrue(render_report(metrics))

    def test_calibrated_points_follow_the_saved_roc_curve(self):
        export = load_losses(EXAMPLES / "comparison.csv")
        manifest = load_manifest(EXAMPLES / "manifest.json")
        metrics = compare_losses(
            replace(
                export, sample_ids={**export.sample_ids, "calibration": ("c1", "c2", "c3", "c4")},
                losses={
                    model: {**values, "calibration": (0.15, 0.25, 1.0, 2.0)}
                    for model, values in export.losses.items()
                },
            ),
            replace(manifest, cohorts={**manifest.cohorts, "calibration": "Independent non-members"}),
            targets=(0.1, 0.25, 0.4, 0.5), repeats=0,
        )
        for index, changes, message in (
            (0, {"true_positives": 1, "tpr": 0.5}, "equal calibration counts"),
            (1, {"false_positives": 1, "fpr": 0.5}, "does not lie on the ROC"),
            (2, {"true_positives": 2, "tpr": 1.0}, "equal calibration counts"),
            (3, {"true_positives": 0, "tpr": 0.0}, "nondecreasing"),
        ):
            with self.subTest(index=index):
                altered = deepcopy(metrics)
                altered["models"]["before"]["calibrated_points"][index].update(changes)
                with self.assertRaisesRegex(ValueError, message):
                    render_report(altered)
        self.assertTrue(render_report(metrics))

    def test_summary_csv_has_fixed_roles_and_numeric_values(self):
        self.metrics["manifest"]["title"] = "=1+2"
        rows = list(csv.DictReader(StringIO(render_summary_csv(self.metrics))))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["role"], "before")
        self.assertEqual(rows[0]["auc"], "1.0")
        self.assertEqual(rows[0]["calibration_count"], "")

    def test_roc_csv_contains_all_curve_points(self):
        stream = StringIO(newline="")
        write_roc_csv(self.metrics, stream)
        self.assertEqual(stream.getvalue(), render_roc_csv(self.metrics))
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), sum(len(model["roc"]) for model in self.metrics["models"].values()))
        self.assertEqual((rows[0]["fpr"], rows[0]["tpr"]), ("0.0", "0.0"))
        self.assertEqual((rows[-1]["fpr"], rows[-1]["tpr"]), ("1.0", "1.0"))

    def test_failed_stream_keeps_the_previous_export(self):
        def interrupt(stream):
            stream.write("partial row\n")
            raise OSError("write interrupted")

        with TemporaryDirectory() as directory:
            output = Path(directory) / "roc.csv"
            output.write_bytes(b"previous export\n")
            with self.assertRaisesRegex(OSError, "write interrupted"):
                write_artifact(output, interrupt)
            self.assertEqual(output.read_bytes(), b"previous export\n")
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_dense_display_preserves_anchors_and_cell_boundaries(self):
        points = [[i, i] for i in range(1001)]
        model = {
            "roc": points,
            "operating_points": [{"false_positives": 3, "true_positives": 3}],
            "calibrated_points": [{"false_positives": 63, "true_positives": 63}],
        }
        selected = list(_display_roc(model, 1000, 1000, 20, 20))
        self.assertEqual(selected[:4], [[0, 0], [3, 3], [49, 49], [50, 50]])
        self.assertIn([63, 63], selected)
        self.assertEqual(selected[-1], [1000, 1000])
        self.assertEqual(selected, sorted(selected))
        self.assertLess(len(selected), 50)
