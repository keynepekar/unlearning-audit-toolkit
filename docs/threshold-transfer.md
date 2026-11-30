# Check threshold transfer across holdouts

An empirical false-positive rate (FPR) cap sets a threshold on calibration losses. If the non-member population changes, the same cutoff can flag a different proportion. Evaluate the cutoff on each held-out cohort to measure that change.

## Protocol

1. Define the evaluation cohorts before scoring them. Keep calibration rows separate from all evaluation rows and check sample IDs and exact duplicates. For image subgroups, a reproducible rule is to rank images within class by the population standard deviation of raw luminance, break ties by sample ID, and select the lowest and highest quarter from each class.
2. For each fitted model and nominal cap, use the largest observed loss whose inclusive threshold fits the calibration budget. Include all tied losses at the cutoff. When no loss fits the budget, record the all-negative rule.
3. Apply the same model-specific threshold to every holdout and subgroup. Record false positives and the denominator for each estimate, plus the count and denominator for flagged forget examples. Report a subgroup gap as high-group FPR minus low-group FPR in percentage points.
4. Keep the per-fit results alongside the summary across training seeds. Shared evaluation rows and repeated evaluations of the same models make those measurements dependent. At low caps, one false positive changes a group rate by `1 / group_size`.

The toolkit's `compare` command accepts one holdout per comparison. To evaluate disjoint holdouts separately, reuse the same model scores, forget scores, calibration scores and cap in each comparison. The calibration rule selects the same threshold each time. See the [input contract](methodology.md#loss-export) for each comparison's CSV and manifest.

### Separately collected holdouts

Choose the external collection and the original-data comparator before examining their scores. Pin the external release, verify its files and check for duplicate content against the original train and evaluation data. Record any exclusions, and note whether the two collections share a source. For example, CIFAR-10.1 v6 is a separately selected, class-balanced test set drawn from the same Tiny Images source collection as CIFAR-10. [CIFAR-10.1 dataset and collection protocol](https://github.com/modestyachts/CIFAR-10.1)

Score both collections with the same checkpoint, preprocessing and loss function. If a checkpoint must be recreated, check the archived losses on the original cohorts before using the frozen cutoff. For each fit, report false positives and denominators for both collections and the external-minus-original FPR in percentage points. This measures transfer to the chosen collection. Reusing that collection across fits gives a descriptive range over fits.

### Replicate with a second architecture

To check whether the pattern recurs across architectures, reuse the data partitions, seed list, retain-only update and evaluation protocol. A small plain CNN and the CIFAR ResNet-20 topology give two distinct model families at the same image resolution. Fit and calibrate each model separately, then freeze its own cutoff for all evaluations. Compare the signed subgroup and external-transfer gaps by matched partition, seed and model role. Report classification accuracy on the same cohorts, and state which training settings were shared. The results describe the architectures under that training schedule. [CIFAR ResNet design, section 4.2](https://arxiv.org/abs/1512.03385)

## Reproducible synthetic example

This example uses generated scores and Python's standard library. It evaluates two cohorts of 1,000 non-members with the same calibration losses. Holdout B has lower losses to illustrate a transfer failure at a fixed cutoff. Run from a toolkit checkout or an environment with the toolkit installed.

```python
from unlearning_audit.calibration import calibrated_points

forget = (0.0002, 0.005, 0.02)
calibration = tuple(i / 1000 for i in range(1, 1001))
holdout_a = tuple((i + 0.5) / 1000 for i in range(1000))
holdout_b = tuple(loss / 2 for loss in holdout_a)

for name, scores in (("A", holdout_a), ("B", holdout_b)):
    for point in calibrated_points(forget, scores, calibration, (0.001, 0.01)):
        print(
            f"{name} at {point['target_fpr']:.1%}: "
            f"calibration {point['calibration_false_positives']}/{len(calibration)}, "
            f"holdout {point['false_positives']}/{len(scores)}, "
            f"forget {point['true_positives']}/{len(forget)}"
        )
```

| Nominal cap | Calibration flags | Holdout A false positives | Holdout B false positives | Forget flags |
| --- | ---: | ---: | ---: | ---: |
| 0.1% | 1/1,000 | 1/1,000 | 2/1,000 | 1/3 |
| 1.0% | 10/1,000 | 10/1,000 | 20/1,000 | 2/3 |

The [upper FPR bound](fpr-bounds.md) estimates uncertainty for one fixed threshold in an independent and identically distributed holdout. It applies to the population represented by that holdout. An order-statistic calibration guarantee quantifies the probability of violating a population cap under a matched sampling design. See the original [Neyman–Pearson calibration procedure](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) for those assumptions.

## Compare with variation across refits

Use at least three training seeds on the same split. For each seed, anchor on its retained-data refit. Compare that anchor with the same-seed candidate and separately with each of the other refits. Compute each distance on the same example IDs. For instance, use the absolute difference in loss ROC AUC for the same forget and holdout pair, or the mean absolute per-example loss difference within each cohort. Keep score units and preprocessing fixed across models.

Per anchor, report the candidate distance alongside the mean and range of the refit distances. Report the two metrics separately because score magnitudes and ranking can tell different stories. The anchors reuse examples and model fits, so the comparison is descriptive. Ribero, Schrab and Gretton give a related formal test for comparing model distributions. The anchored distances here are a simpler diagnostic. [Relative unlearning comparison](https://proceedings.mlr.press/v300/ribero26a.html)
