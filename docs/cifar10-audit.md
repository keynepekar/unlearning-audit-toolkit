# CIFAR-10 unlearning on CPU

Does a short update bring the candidate's loss ranking close to retraining? The example adapts a D25 coursework classifier to the toolkit's aligned per-example loss format. It uses NumPy and the toolkit. The public protocol runs without course files, network access during training or a GPU.

## Reproduce the public experiment

Use Python 3.12 or later. From the repository root, install the package and NumPy. Download the **CIFAR-10 binary version** from the [University of Toronto dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) and keep it outside the repository. The commands below assume the archive is in the parent directory. The loader verifies the archive SHA-256 and reads only the required binary members in memory.

```sh
python -m pip install . numpy
python -m examples.cifar10_audit ../cifar-10-binary.tar.gz ../run42 --training-seed 42
python -m unlearning_audit verify ../run42/metrics.json ../run42/losses.csv --manifest ../run42/manifest.json
python -m unlearning_audit report ../run42/metrics.json --output ../run42/report.html
python -m examples.cifar10_audit ../cifar-10-binary.tar.gz ../run43 --training-seed 43
python -m examples.cifar10_audit ../cifar-10-binary.tar.gz ../run44 --training-seed 44
python -m unlearning_audit study ../run42/metrics.json ../run43/metrics.json ../run44/metrics.json --format html --output ../study.html
```

Each run requires a new output directory. Set `OPENBLAS_NUM_THREADS=2` before starting Python if your OpenBLAS configuration uses too many threads for small matrices.

## Design

1. The first training batch supplies 10,000 images. Seed 10425 selects 500 forget indices without replacement. The remaining 9,500 images form the retain set. The loader rejects exact pixel duplicates within or between the loaded training and test batches. Near-duplicates may remain.
2. A fresh generator seeded with 10425 draws two disjoint panels of 1,000 official test images. Each panel contains twice the number of forget images in each class. Neither panel participates in training.
3. Average pooling over 4 × 4 blocks produces 192 normalized features. A 256-unit ReLU hidden layer feeds ten logits. Original and reference fits start with the same random weights and train independently for 45 epochs with Adam, batch size 128 and learning rate 0.0015. The reference fit excludes the forget rows.
4. The default candidate copies the original weights, ascends the forget loss for eight steps at 0.0003 and tunes on retain for 80 steps at 0.0015. Each phase resets the Adam moments. Use `--candidate unchanged`, `--candidate ascent-only` or `--candidate retain-only` to isolate the effects. Run separate studies for different candidates.
5. The toolkit computes paired AUC differences with 400 bootstrap draws, mean absolute loss gaps to the reference and operating points at a 1% FPR cap. The panels have fixed class counts. No IID assumption is requested.

## Example measurements

Public split, Python 3.12.14, NumPy 2.5.5, Windows CPU. Values can vary across numerical libraries.

| Training seed | Original AUC | Updated AUC | Retrained AUC | Updated minus retrained |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.724768 | 0.707486 | 0.502458 | +0.205028 |
| 43 | 0.724608 | 0.698108 | 0.505962 | +0.192146 |
| 44 | 0.713420 | 0.692884 | 0.501988 | +0.190896 |

Mean holdout accuracy was 47.77% for the original, 47.80% after updating and 46.97% after retraining. The mean AUC gap between updating and retraining was +0.1960. Similar classification accuracy can coexist with substantial separation in loss ranks. These three fits share one split. This diagnostic cannot certify removal.

## Outputs and calibration

- `losses.csv` contains 7,500 data rows across three models, using source-prefixed row IDs. Keep per-example files local. `manifest.json` records provenance. `verify` checks the fingerprinted `metrics.json` against these two inputs.
- `accuracy.json` records fractions correct per model and cohort, including the retain set. Retain examples never serve as non-members.
- `cutoffs.json` compares two rules at the same calibration budget. The course rule flags losses strictly below the 11th smallest calibration loss. The toolkit uses the largest observed inclusive cutoff that fits ten flags, or an all-negative rule if none fits. The rules can disagree for scores between adjacent calibration values. At seed 42 the updated model flagged 9 versus 8 holdout examples, respectively, with 10 calibration flags under each rule. Only the toolkit rule feeds `metrics.json`. The two supplementary JSON files are outside the scope of `verify`.

## Optional D25 input

Pass `--d25 path/to/cifar10_subset.npz` alongside the official archive to replace the public training pool and forget selection. Provide `x_train` as uint8 with shape (10000, 3, 32, 32), `y_train` as 10,000 integer labels in 0–9 and `forget_index` as 500 distinct zero-based integer indices. Only these three arrays are read. The official test batch still supplies both panels. Keep course files private. The public results above use the public split exclusively.

## Offline tests

```sh
python -m unittest discover -s tests -p test_cifar10_audit.py -v
```

These tests use synthetic images and require no dataset download. Data credit goes to Alex Krizhevsky, Vinod Nair and Geoffrey Hinton for CIFAR-10. See the [dataset description and technical report](https://www.cs.toronto.edu/~kriz/cifar.html).
