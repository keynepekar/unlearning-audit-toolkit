# Unlearning Audit Toolkit

[![Tests](https://github.com/keynepekar/unlearning-audit-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/keynepekar/unlearning-audit-toolkit/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Compare per-example losses from a machine unlearning experiment against the original model and a model retrained without the forget set. The toolkit checks that the examples line up, calculates aggregate audit statistics, and writes a standalone HTML report.

![Audit report for three classifiers trained on the UCI handwritten digits dataset](docs/digits-report.png)

## Quick start

Use Python 3.12 or later. From a clone of the repository, install the toolkit and run the small example. The core package has no third-party runtime dependencies.

```sh
python -m pip install .
unlearning-audit validate examples/comparison.csv --manifest examples/manifest.json
unlearning-audit compare examples/comparison.csv --manifest examples/manifest.json --fingerprints --output metrics.json
unlearning-audit report metrics.json --output report.html
unlearning-audit verify metrics.json examples/comparison.csv --manifest examples/manifest.json
```

Open `report.html` in a browser. The example uses hand-written losses and gives AUCs of 1.0 for the original model and 0.5 for both the candidate and retrained models. For downstream analysis, run `unlearning-audit report metrics.json --format csv --output summary.csv`. For details on what replay checks and what fingerprints record, see the [verification guide](docs/methodology.md#verify-a-saved-audit).

| Command | Input | Result |
| --- | --- | --- |
| `validate` | CSV and optional manifest | Cohort counts or a validation error |
| `compare` | CSV, manifest and optional group assignments | JSON with ROC curves, operating points, paired AUC differences and optional utility loss |
| `transfer` | CSV, manifest and named holdout lot assignments | JSON or CSV with frozen cutoffs, FPRs and differences from a reference lot |
| `report` | Saved metrics JSON | Offline HTML, an operating-point summary, or the full ROC data as CSV |
| `verify` | Fingerprinted metrics and the original audit inputs | Check that the inputs and replayed metrics match |
| `study` | Fingerprinted metrics from repeated training runs | Compare AUC differences across seeds on one fixed split |

### Install the release wheel

Download the `.whl` file from the [v1.0.0 release](https://github.com/keynepekar/unlearning-audit-toolkit/releases/tag/v1.0.0). Verify its build provenance with a version of the GitHub CLI that supports `gh attestation verify --source-ref`.

```sh
gh attestation verify unlearning_audit_toolkit-1.0.0-py3-none-any.whl --repo keynepekar/unlearning-audit-toolkit --source-ref refs/tags/v1.0.0
python -m pip install --no-index --no-deps unlearning_audit_toolkit-1.0.0-py3-none-any.whl
```

For the optional NumPy backend, run `python -m pip install 'unlearning_audit_toolkit-1.0.0-py3-none-any.whl[fast]'` from the download directory.

## Reproduce the screenshot

The demo trains three small classifiers on CPU and calls the toolkit's Python API. It uses the UCI Optical Recognition of Handwritten Digits dataset distributed with scikit-learn. Use a new output directory for each run.

```sh
python -m pip install -r examples/requirements-demo.txt
python examples/digits_demo.py audit-demo
unlearning-audit report audit-demo/metrics.json --output audit-demo/report.html
```

In the captured run, the original, candidate and retrained models had AUCs of 0.478, 0.470 and 0.461. Both paired intervals included zero. The original model already showed little separation by this score, which limits what the audit can establish about the candidate. Run the script with a second output directory and `--unchanged` to check the unchanged control.

To repeat training on the same split with a different seed:

```sh
python examples/digits_demo.py audit-demo-43 --training-seed 43
unlearning-audit study audit-demo/metrics.json audit-demo-43/metrics.json --format html --output study.html
```

The [six-run example](docs/digits-study.png) shows the range and mean of each paired AUC difference, with a table of per-seed values.

The [scoring replay](docs/scoring-provenance.md) reproduces the Digits loss CSV from recorded classifier coefficients and the scoring inputs.

## Repeated measurements

Use [grouped AUC intervals](docs/methodology.md#grouped-observations) when several forget or holdout rows come from the same independent sampling unit. A [coverage simulation](docs/cluster-auc.md) compares resampling rows and whole groups.

For independently calibrated thresholds, see [threshold transfer across holdouts](docs/threshold-transfer.md) and [upper FPR bounds](docs/fpr-bounds.md). The [large audit benchmark](docs/large-audits.md) covers a million-row CSV and compact HTML rendering.

For faster resampling, install `.[fast]` from the repository and pass `--bootstrap-backend numpy` to `compare` or `verify`. Both backends use the same draws and preserve the metrics JSON format. [Grouped benchmark and setup](docs/bootstrap-backend.md)

## When ROC AUC misses a change

The [ridge control experiment](docs/ridge-controls.md) compares an exact update with an unchanged model. Both have the same ROC AUC on the synthetic benchmark. The paired loss gaps and the independently retrained model reveal the difference.

The [holdout sensitivity experiment](docs/holdout-sensitivity.md) keeps the models and forget examples fixed. Changing only the holdout shifts the mean retrained-model AUC from 0.170 to 0.808 across the three conditions.

The [ridge benchmark](docs/ridge-benchmark.md) tests when the update agrees with an independent refit, where floating-point cancellation breaks that agreement, and how the runtime changes with deletion size.

The [sequential experiments](docs/sequential-experiment.md) compare repeated updates with an SVD refit after each request. The guide includes the held-out alert evaluation, repeated cost and memory measurements, bootstrap coverage simulation, and the UCI Wine Quality examples.

The [Wine locality experiment](docs/wine-locality.md) measures where prediction discrepancies occur after the same deletion.

The [CNN locality experiment](docs/cnn-locality.md) measures prediction and embedding differences against independently retrained models on UCI Digits.

The [Fashion-MNIST experiment](docs/fashion-audit.md) measures a positive membership control and compares a retain-only fine-tune with retraining across six CUDA runs.

The [CIFAR-10 CPU example](docs/cifar10-audit.md) compares a two-phase update with retraining, exports aligned losses and checks how cutoff conventions affect observed flags.

The reusable [scikit-learn export example](examples/sklearn_export.py) converts fitted probability classifiers and labeled cohorts to the toolkit's CSV format. The digits demo uses it.

See the [input contract and methodology](docs/methodology.md) for cohort definitions, metric interpretation, limitations and data attribution. Report files contain aggregate statistics. Keep per-example inputs in the audit environment.

The [sources and implementation notes](docs/sources.md) link each major method to its reference, source file and local design choices.

## Development

```sh
python -m unittest discover -s tests -v
```

The source code is available under the [MIT License](LICENSE).
