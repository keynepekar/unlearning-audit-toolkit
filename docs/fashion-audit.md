# Fashion-MNIST membership control

The experiment tests whether a retain-only CNN fine-tune approaches retraining when the original model already gives lower losses to the forget cohort than to the official test cohort. The initial 60,000-image pilot had loss-based AUC near 0.50. This follow-up uses a smaller, stratified training set and longer training to make the initial membership comparison more informative. [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist) · [Loss-based membership evaluation](https://arxiv.org/abs/2112.03570)

## Protocol

Draw 500 images per class from the official training data with a fixed split seed. Place 100 per class in the forget cohort and the other 400 in the retain cohort. Use all 10,000 official test images as holdout. For each training seed, fit the original on all 5,000 selected training images for 30 epochs. Fit the reference from the same initialization seed on the 4,000 retained images for 30 epochs. Continue training a copy of the original on the retained images for 10 epochs with a fresh AdamW optimizer. Score every model on the same forget and holdout rows using categorical cross-entropy. The paired bootstrap uses 400 draws within the two audit cohorts for each fixed model triplet.

## Observed results

| Model | Loss AUC across six seeds |
| --- | ---: |
| Original | 0.5273–0.5369 |
| Retain-only fine-tune | 0.5241–0.5334 |
| Retrained | 0.5047–0.5109 |

The candidate AUC fell relative to the original in five of six seeds. The paired interval for this difference excluded zero in one seed. The candidate AUC exceeded the retrained AUC in all six seeds, with each paired interval above zero. The comparison describes one fixed split and one loss score. Training repeats share the same data, and their spread describes variation across the fitted models. A low AUC alone gives no guarantee of erasure.

The six runs took 129 seconds, including scoring and audit calculation, on an NVIDIA RTX 3050 Laptop GPU with PyTorch 2.15.0 and CUDA 13.2. PyTorch tracked a peak allocation of 285.5 MiB. All six saved audits replayed with the NumPy backend.

## Reproduce

Download the four `*.gz` files from the dataset publisher into `fashion-data/`. The example checks each file against the publisher's checksum and validates its IDX dimensions. Install the toolkit with the optional `fast` extra and install PyTorch for your platform. [Data downloads](https://github.com/zalandoresearch/fashion-mnist#get-the-data) · [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
python -m pip install '.[fast]'
python examples/fashion_audit.py fashion-data fashion-run --device cuda --seeds 6
unlearning-audit verify fashion-run/seed-42/metrics.json fashion-run/seed-42/losses.csv --manifest fashion-run/seed-42/manifest.json --bootstrap-backend numpy
unlearning-audit study fashion-run/seed-*/metrics.json --format html --output fashion-study.html
```

In PowerShell, pass the six paths from `Get-ChildItem` because native programs receive the wildcard literally.

```powershell
$metricsPaths = @(Get-ChildItem -Path 'fashion-run/seed-*/metrics.json' | Select-Object -ExpandProperty FullName)
unlearning-audit study @metricsPaths --format html --output fashion-study.html
```

For a CPU smoke run, pass `--device cpu --seeds 1`. Numeric results can vary across hardware and software stacks. The [v0.8.0 archive](https://github.com/keynepekar/unlearning-audit-toolkit/releases/tag/v0.8.0) contains the aggregate results of the original fixed-split protocol. [Reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Separate calibration and utility partitions

Use `--partition-test --split-seed 20261126` to select another training subset and split the official test set by class into 5,000 audit holdout rows, 3,000 calibration rows and 2,000 utility rows. The summary includes class-level accuracy and mean loss on the utility partition, and calibrated operating points at target FPRs of 0.1%, 1% and 10%. The audit exports the paired loss gaps as well. The split specifies disjoint row IDs. Related images and repeats across splits can still be dependent. The example reports observed counts at each target.

The partitioned protocol computes cross-entropy from the float32 logits in float64. It subtracts the true-class logit and computes the log-sum-exp of the other classes. It adds the true-class contribution with `logaddexp`, retaining small losses when the true class dominates. The fixed-split protocol above keeps its original float32 scorer. [PyTorch logsumexp](https://docs.pytorch.org/docs/2.15/generated/torch.logsumexp.html) · [PyTorch logaddexp](https://docs.pytorch.org/docs/2.15/generated/torch.logaddexp.html)

The follow-up used split seeds 20261126 and 20261127 and training seeds 42–44 per split. Candidate calibration losses had 149–330 exact zeros per run under the previous float32 scorer and zero under the revised scorer. All six runs could fit a numerical threshold at both low calibration caps. For the candidate, the 0.1% nominal cap gave 1–9 false positives out of 5,000 holdout rows (0.02%–0.18%) and 0–2 true positives out of 1,000 forget rows. The 1% cap gave 33–63 false positives and 5–12 true positives. These rates are descriptive. The calibration budget and the false-positive rate measured on the holdout are different quantities.

Fine-tune minus retrain AUC ranged from +0.0182 to +0.0254, with all six paired intervals above zero. Fine-tune utility accuracy ranged from 85.95% to 87.80%, and retraining ranged from 86.30% to 87.05%. The largest observed class-level deficit was 19 percentage points on class 4 in one run, with 200 utility examples in that class. The two splits shared 444 training images and 2,508 holdout images. The estimates describe the fitted models and the designated cohorts.

```sh
python examples/fashion_audit.py fashion-data fashion-20261126 --device cuda --seeds 3 --split-seed 20261126 --partition-test
python examples/fashion_audit.py fashion-data fashion-20261127 --device cuda --seeds 3 --split-seed 20261127 --partition-test
```
