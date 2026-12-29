# Check image overlap before scoring

Use this optional NumPy example on raw pixels, before resizing, augmentation or normalization. Different IDs can refer to identical images. Even a matching label does not make an image independent of training.

From the repository root, prepare a local NPZ archive with the following keys.

| Array keys | Contract |
| --- | --- |
| `train_images`, `calibration_images`, `holdout_images` | Nonempty uint8 arrays of shape (N,H,W), (N,H,W,C) or (N,C,H,W). Use the same layout and image dimensions for all three. |
| `train_labels`, `calibration_labels`, `holdout_labels` | One integer class per image, shape (N,). Use a common class encoding. |
| `forget_index` (optional) | Distinct zero-based indices into train, selecting at least one but fewer than all rows. |

The training array includes the forget records. To make a fixture and run the check, use Python 3.12+ with NumPy installed.

```python
import numpy as np

images = np.arange(16, dtype=np.uint8).reshape(4, 2, 2)
np.savez("panels.npz", train_images=images[:2], train_labels=[0, 1],
         calibration_images=images[2:3], calibration_labels=[2],
         holdout_images=images[[0, 3]], holdout_labels=[1, 3], forget_index=[0])
```

```sh
python -m examples.image_overlap panels.npz
python -m examples.image_overlap panels.npz --fail-on-overlap
```

The first command prints aggregate JSON and exits 0. This fixture has one holdout row matching a forget image with a conflicting label. The second command still prints the report and exits 2 for any internal duplicate or cross-cohort match. A malformed archive returns 1. No rows are removed. Keep the archive local.

## Interpreting counts

- Each cohort reports distinct images, the number of repeated image groups, and every row belonging to those groups.
- Each pair counts shared images once and matching rows on each side separately. Two copies on each side mean two left and two right rows, never four matches per side.
- A conflicting image has more than one label across its occurrences. An image present in both the forget and retain subsets contributes to both breakdowns, so those counters may overlap.
- For Python callers, `inspect_images(train=(x, y), calibration=(cx, cy), holdout=(hx, hy), forget_index=ids)` returns the same dictionary.

This exact comparison stores the distinct pixel bytes in memory. It misses near-duplicates, transformed images and shared sources such as multiple images of the same person. Review the membership records and split design before deciding whether to exclude any images.
