import sys
import tempfile
import unittest
from math import log
from pathlib import Path

try:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
if np is not None:
    from sklearn_export import export_losses

from unlearning_audit.validation import load_losses


@unittest.skipIf(np is None, "demo dependencies are not installed")
class SklearnExportTests(unittest.TestCase):
    def test_export_and_duplicate_rejection(self):
        x = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        classifier = LogisticRegression().fit(x, y)
        models = {"first": classifier, "second": classifier}
        cohorts = {"forget": (["a", "b"], x[:2], y[:2]), "holdout": (["c", "d"], x[2:], y[2:])}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "losses.csv"
            export_losses(path, models, cohorts)
            self.assertEqual(load_losses(path).counts, {"forget": 2, "holdout": 2})
            cohorts["holdout"] = (["a", "d"], x[2:], y[2:])
            with self.assertRaisesRegex(ValueError, "unique"):
                export_losses(Path(directory) / "invalid.csv", models, cohorts)

    def test_metadata_validation_precedes_prediction_and_writing(self):
        models = {"first": None, "second": None}
        cohorts = {"forget": None, "holdout": None}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            with self.assertRaisesRegex(ValueError, "unknown cohort"):
                export_losses(path, models, cohorts | {"test": None})
            with self.assertRaisesRegex(ValueError, "unique after trimming"):
                export_losses(path, {"first": None, " first ": None}, cohorts)
            self.assertFalse(path.exists())

    def test_float16_zero_probability_exports_a_finite_loss(self):
        class HalfPrecisionClassifier:
            classes_ = (0, 1)

            def __init__(self, dtype):
                self.dtype = dtype

            def predict_proba(self, features):
                return np.broadcast_to(np.array([1, 0], dtype=self.dtype), (len(features), 2))

        cohorts = {"forget": (["a"], [[1]], [1]), "holdout": (["b"], [[2]], [0])}
        for dtype in (np.dtype("<f2"), np.dtype(">f2")):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                classifier = HalfPrecisionClassifier(dtype)
                path = Path(directory) / "losses.csv"
                export_losses(path, {"first": classifier, "second": classifier}, cohorts)
                for losses in load_losses(path).losses.values():
                    self.assertAlmostEqual(losses["forget"][0], -log(1e-15))
                    self.assertEqual(losses["holdout"], (0.0,))
