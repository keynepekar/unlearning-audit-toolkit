import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.image_overlap import inspect_images, load_audit


def pair(values, labels):
    images = np.zeros((len(values), 2, 2), dtype=np.uint8)
    images[:, 0, 0] = values
    return images, np.array(labels)


@unittest.skipIf(np is None, "NumPy is required for image checks")
class ImageOverlapTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(train=pair([1, 2, 3], [1, 2, 3]), calibration=pair([4], [4]),
                         holdout=pair([5], [5]), forget_index=[0])

    def test_one_pixel_difference_and_no_overlap(self):
        report = inspect_images(**self.data)
        self.assertFalse(report["review_required"])
        self.assertEqual(len(report["pairs"]), 3)
        self.assertTrue(all(p["shared_images"] == 0 for p in report["pairs"].values()))

    def test_multiple_matches_and_conflicts(self):
        self.data.update(train=pair([1, 1, 2], [1, 2, 2]), holdout=pair([1, 1, 2], [1, 1, 2]))
        report = inspect_images(**self.data)
        self.assertTrue(report["review_required"])
        self.assertEqual(report["cohorts"]["train"]["conflicting_images"], 1)
        self.assertEqual(report["cohorts"]["holdout"]["rows_in_duplicates"], 2)
        self.assertEqual(report["pairs"]["train_vs_holdout"], {
            "shared_images": 2, "left_rows": 3, "right_rows": 3, "conflicting_images": 1,
            "right_rows_matching_forget": 2, "right_rows_matching_retain": 3,
        })

    def test_shared_panels_noncontiguous_images(self):
        images = self.data["calibration"][0]
        self.data["holdout"] = (np.asfortranarray(images), np.array([0]))
        del self.data["forget_index"]
        pairs = inspect_images(**self.data)["pairs"]
        self.assertEqual(pairs["calibration_vs_holdout"]["conflicting_images"], 1)
        self.assertNotIn("right_rows_matching_forget", pairs["train_vs_calibration"])

    def test_within_cohort_only(self):
        self.data["calibration"] = pair([4, 4], [4, 4])
        report = inspect_images(**self.data)
        self.assertTrue(report["review_required"])
        self.assertEqual(report["cohorts"]["calibration"]["duplicated_images"], 1)

    def test_invalid_arrays_and_indices(self):
        x, y = self.data["holdout"]
        for changes in (
            {"holdout": (x.astype(float), y)}, {"holdout": (x[:, :1], y)},
            {"holdout": (x, y[:0])}, {"holdout": (x, y.astype(float))},
            {"forget_index": [1, 1]}, {"forget_index": [-1]}, {"forget_index": [3]},
            {"forget_index": [0, 1, 2]}, {"forget_index": [0.]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                inspect_images(**(self.data | changes))

    def test_cli_json_and_review_status(self):
        self.data["holdout"] = self.data["calibration"]
        arrays = {f"{name}_{part}": value for name in ("train", "calibration", "holdout")
                  for part, value in zip(("images", "labels"), self.data[name])}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "panels.npz"
            np.savez(path, **arrays, forget_index=[0])
            command = [sys.executable, "-m", "examples.image_overlap", str(path)]
            for flags, code in (([], 0), (["--fail-on-overlap"], 2)):
                run = subprocess.run(command + flags, capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stderr)
                self.assertEqual(json.loads(run.stdout), load_audit(path))
            np.savez(path, train_images=arrays["train_images"])
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("Image check failed", run.stderr)
