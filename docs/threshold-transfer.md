# Check threshold transfer across holdouts

An empirical false-positive rate (FPR) cap sets a threshold on calibration losses. If the non-member population changes, the same cutoff can flag a different proportion. Evaluate the cutoff on each held-out cohort to measure that change.

## Protocol

1. Define the evaluation cohorts before scoring them. Keep calibration rows separate from all evaluation rows and check sample IDs and exact duplicates. For image subgroups, a reproducible rule is to rank images within class by the population standard deviation of raw luminance, break ties by sample ID, and select the lowest and highest quarter from each class.
2. For each fitted model and nominal cap, use the largest observed loss whose inclusive threshold fits the calibration budget. Include all tied losses at the cutoff. When no loss fits the budget, record the all-negative rule.
3. Apply the same model-specific threshold to every holdout and subgroup. Record false positives and the denominator for each estimate, plus the count and denominator for flagged forget examples. Report a subgroup gap as high-group FPR minus low-group FPR in percentage points.
4. Keep the per-fit results alongside the summary across training seeds. Shared evaluation rows and repeated evaluations of the same models make those measurements dependent. At low caps, one false positive changes a group rate by `1 / group_size`.

## Run the transfer audit

Use the existing [loss CSV and manifest](methodology.md#loss-export). Put the union of the evaluation lots in the `holdout` cohort and include a separate `calibration` cohort. Supply a second CSV with the header `sample_id,lot` and one row per sample and lot membership. Provide at least two non-empty lots and choose a reference lot with `--reference-lot`. The default cap is 1%. Repeat `--fpr` to evaluate several caps in one run.

Use a single sample ID namespace for all cohorts. Give the same observation the same ID wherever it appears, and namespace truly distinct collections if they reuse local indices. Whitespace at the ends of IDs and lot names is trimmed. Matching is case-sensitive. Within a lot, each sample contributes once. To compare overlapping lots, such as a full holdout and one of its quartiles, assign an ID to both names in the lot file and provide one holdout score per model and ID. The output gives the number of IDs shared by each lot and the reference lot. Overlapping lots share observations, so their FPRs are dependent.

The validator checks that models contain the same IDs and cohorts, that each ID has a single cohort, that calibration rows are present, and that the lot file covers exactly the holdout IDs. It rejects repeated sample/lot pairs. The input can still contain duplicated content under different IDs, mislabeled membership, or losses obtained using different models or preprocessing. Confirm those properties from the data and scoring provenance.

JSON records one cutoff per model and cap and one result per lot. Use `--format csv` for a flat table with one row per model, cap and lot. Predictions use `loss <= threshold`. An all-negative rule gives a JSON `null` or an empty CSV threshold. Rates and `fpr_delta` are fractions. Multiply a delta by 100 to express it in percentage points. The reference delta is zero by construction. The transfer result is descriptive and includes no transfer intervals. Use `compare`, `verify` and `report` for the existing single-holdout audit and its fingerprints and ROC outputs.

### Separately collected holdouts

Choose the external collection and the original-data comparator before examining their scores. Pin the external release, verify its files and check for duplicate content against the original train and evaluation data. Record any exclusions, and note whether the two collections share a source. For example, CIFAR-10.1 v6 is a separately selected, class-balanced test set drawn from the same Tiny Images source collection as CIFAR-10. [CIFAR-10.1 dataset and collection protocol](https://github.com/modestyachts/CIFAR-10.1)

Score both collections with the same checkpoint, preprocessing and loss function. If a checkpoint must be recreated, check the archived losses on the original cohorts before using the frozen cutoff. For each fit, report false positives and denominators for both collections and the external-minus-original FPR in percentage points. This measures transfer to the chosen collection. Reusing that collection across fits gives a descriptive range over fits.

### Replicate with a second architecture

To check whether the pattern recurs across architectures, reuse the data partitions, seed list, retain-only update and evaluation protocol. A small plain CNN and the CIFAR ResNet-20 topology give two distinct model families at the same image resolution. Fit and calibrate each model separately, then freeze its own cutoff for all evaluations. Compare the signed subgroup and external-transfer gaps by matched partition, seed and model role. Report classification accuracy on the same cohorts, and state which training settings were shared. The results describe the architectures under that training schedule. [CIFAR ResNet design, section 4.2](https://arxiv.org/abs/1512.03385)

## Reproducible synthetic example

Run from the checkout with the toolkit installed. The generator creates two disjoint lots with different sizes and score ranges. Each model uses a different loss scale, so it has its own cutoff.

```sh
python examples/threshold_transfer.py transfer-demo
unlearning-audit transfer transfer-demo/losses.csv --manifest transfer-demo/manifest.json --lots transfer-demo/lots.csv --reference-lot matched --fpr 0.001 --fpr 0.01 --output transfer-demo/results.json
unlearning-audit transfer transfer-demo/losses.csv --manifest transfer-demo/manifest.json --lots transfer-demo/lots.csv --reference-lot matched --fpr 0.001 --fpr 0.01 --format csv --output transfer-demo/results.csv
```

| Cap | Calibration flags | Matched lot | Shifted lot | Shifted minus matched | Forget flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 1/1,000 | 1/1,000 | 4/2,000 | +0.1 pp | 1/3 |
| 1.0% | 10/1,000 | 10/1,000 | 40/2,000 | +1.0 pp | 2/3 |

The [upper FPR bound](fpr-bounds.md) estimates uncertainty for one fixed threshold in an independent and identically distributed holdout. It applies to the population represented by that holdout. An order-statistic calibration guarantee quantifies the probability of violating a population cap under a matched sampling design. See the original [Neyman–Pearson calibration procedure](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) for those assumptions.

## Compare with variation across refits

Use at least three training seeds on the same split. For each seed, anchor on its retained-data refit. Compare that anchor with the same-seed candidate and separately with each of the other refits. Compute each distance on the same example IDs. For instance, use the absolute difference in loss ROC AUC for the same forget and holdout pair, or the mean absolute per-example loss difference within each cohort. Keep score units and preprocessing fixed across models.

Per anchor, report the candidate distance alongside the mean and range of the refit distances. Report the two metrics separately because score magnitudes and ranking can tell different stories. The anchors reuse examples and model fits, so the comparison is descriptive. Ribero, Schrab and Gretton give a related formal test for comparing model distributions. The anchored distances here are a simpler diagnostic. [Relative unlearning comparison](https://proceedings.mlr.press/v300/ribero26a.html)
