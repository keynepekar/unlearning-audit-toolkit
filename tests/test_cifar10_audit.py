import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unlearning_audit.manifest import load_manifest
from unlearning_audit.report import load_metrics, render_report
from unlearning_audit.study import summarize_study
from unlearning_audit.validation import load_losses
from unlearning_audit.verification import verify_comparison

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples import cifar10_audit as demo


@unittest.skipIf(np is None, "NumPy is required for the CIFAR-10 example")
class CifarAuditTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_rejects_unrecognized_archive_before_reading_batches(self):
        archive = self.root / "invalid.tar.gz"
        archive.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            demo.load_inputs(archive, None)

    def test_d25_pool_checks(self):
        x = np.broadcast_to(np.uint8(0), (10000, 3, 32, 32))
        y = np.arange(10000) % 10
        ids = np.arange(500)
        demo.validate_pool(x, y, ids)
        for invalid in (ids.astype(float), ids[:-1], ids + 9600, ids - 1, ids * 0):
            with self.assertRaisesRegex(ValueError, "forget indices"):
                demo.validate_pool(x, y, invalid)
        with self.assertRaisesRegex(ValueError, "class"):
            demo.validate_pool(x, y + 1, ids)
        with self.assertRaisesRegex(ValueError, "channel-first"):
            demo.validate_pool(x.transpose(0, 2, 3, 1), y, ids)

    def test_duplicate_images(self):
        x = np.arange(24, dtype=np.uint8).reshape(6, 2, 2)
        demo.check_disjoint(x[:3], x[3:])
        for train, outside in ((x[:3], x[2:]), (x[[0, 0]], x[2:]), (x[:2], x[[4, 4]])):
            with self.assertRaises(ValueError):
                demo.check_disjoint(train, outside)

    def test_fixed_disjoint_class_matched_panels(self):
        labels = np.repeat(np.arange(10), 12)
        forget = np.array([0, 0, 3, 8, 9])
        rows = np.arange(len(labels))
        cal, holdout = demo.choose_audit_panels(labels, rows, forget)
        self.assertEqual(len(np.unique(np.r_[cal, holdout])), 4 * len(forget))
        for panel in (cal, holdout):
            np.testing.assert_array_equal(np.bincount(labels[panel]), 2 * np.bincount(forget))
        np.testing.assert_array_equal(cal, demo.choose_audit_panels(labels, rows, forget)[0])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            demo.choose_audit_panels(labels, rows[:4], forget)

    def test_ascent_sign_and_copy_independence(self):
        x = np.ones((4, 192), dtype=np.float32)
        y = np.array([1, 1, 1, 1])
        original = demo.Classifier(7)
        before = original.losses(x, y)[0]
        for sign in (-1, 1):
            model = original.copy()
            demo.fit(model, x, y, np.arange(4), 12, 1, 0.0003, direction=sign)
            self.assertTrue(np.all(sign * (model.losses(x, y)[0] - before) < 0))
            np.testing.assert_array_equal(original.losses(x, y)[0], before)

    def test_update_phase_selection_and_reference_excludes_forget(self):
        for method, phases in (("unchanged", []), ("ascent-only", [-1]),
                               ("retain-only", [1]), ("ascent-retain", [-1, 1])):
            with self.subTest(method=method), patch.object(demo, "fit") as fit:
                demo.train_models(np.zeros((8, 192)), np.zeros(8), np.array([1, 3]), 7, method)
                calls = fit.call_args_list
                self.assertEqual([c.kwargs.get("direction", 1) for c in calls[2:]], phases)
                self.assertEqual(list(calls[0].args[3]), list(range(8)))
                self.assertEqual(list(calls[1].args[3]), [0, 2, 4, 5, 6, 7])
                for call, sign in zip(calls[2:], phases, strict=True):
                    expected = [1, 3] if sign == -1 else [0, 2, 4, 5, 6, 7]
                    self.assertEqual(list(call.args[3]), expected)

    def test_cutoff_gap_and_tied_calibration(self):
        values = {"calibration": tuple(i / 100 for i in range(1, 101)),
                  "holdout": (0.01, 0.015, 0.02), "forget": (0.03,)}
        result = demo.compare_cutoffs(values)
        self.assertEqual(result["holdout"], {"course_flags": 2, "toolkit_flags": 1})
        self.assertEqual(result["calibration"], {"course_flags": 1, "toolkit_flags": 1})
        result = demo.compare_cutoffs(dict(values, calibration=(0.1,) * 100))
        self.assertIsNone(result["inclusive_upper"])
        self.assertEqual(result["holdout"], {"course_flags": 3, "toolkit_flags": 0})

    def test_offline_export_verify_report_and_study(self):
        rng = np.random.default_rng(7)
        x = rng.integers(256, size=(60, 3, 32, 32), dtype=np.uint8)
        inputs = (x[:20], np.arange(20) % 10, np.array([0, 4, 8]), x[20:],
                  np.arange(40) % 10, "Synthetic fixture")
        documents = []
        with patch.multiple(demo, EPOCHS=1, ASCENT_STEPS=1, RECOVERY_STEPS=2):
            for seed in (42, 43):
                folder = self.root / str(seed)
                demo.run(folder, inputs, seed, "ascent-retain")
                metrics = load_metrics(folder / "metrics.json")
                manifest = load_manifest(folder / "manifest.json")
                losses = load_losses(folder / "losses.csv")
                self.assertEqual(losses.counts, {"forget": 3, "calibration": 6, "holdout": 6})
                self.assertEqual(losses.sample_ids["forget"], ("train-00000", "train-00004", "train-00008"))
                verify_comparison(metrics, losses, manifest)
                self.assertIn("CIFAR-10", render_report(metrics))
                accuracy = json.loads((folder / "accuracy.json").read_text(encoding="utf-8"))
                self.assertIn("retain", accuracy["retrained"])
                cutoffs = json.loads((folder / "cutoffs.json").read_text(encoding="utf-8"))
                for role, name in manifest.models.items():
                    point = metrics["models"][role]["calibrated_points"][0]
                    self.assertEqual(cutoffs[name]["holdout"]["toolkit_flags"], point["false_positives"])
                    self.assertEqual(cutoffs[name]["forget"]["toolkit_flags"], point["true_positives"])
                documents.append(metrics)
                with self.assertRaises(FileExistsError):
                    demo.run(folder, inputs, seed, "unchanged")
        self.assertEqual(len(summarize_study(documents)["runs"]), 2)
