# Changelog

## Unreleased

- The README explains the method with the equations of the paper and opens with an animation
  of one training step, driven by a real run.
- New figures and animations, made by the package `visualizations` from the stored results in
  `docs/data` (`python -m visualizations.generate_all`). The method animation shows one training
  step and all epochs of a recorded run. Static figures are also available as SVG and PDF.
  Tests check the drawn text for clipping and overlaps and the numbers against the stored results.
- `experiments/record_step.py` records the masks of one batch during training, and
  `experiments/collect_seeds.py` collects MNIST runs with different seeds. The results of ten
  seeds for the digits 3 and 8 are in `docs/data`.
- Details moved from the README to `docs/experiments.md`, `docs/choosing_lambda.md` and
  `docs/figures.md`. `docs/visual_upgrade_plan.md` lists corrections of the old texts.
- `experiments/mnist.py --digits` restricts MNIST to some digits. The README shows the
  selection for the digits 3 and 8.
- `experiments/synthetic.py` no longer has the `--settings` option; lambda and delta are set
  with `--factor-loss` and `--threshold`.

## 1.1.0 (2026-12)

The DNFS method is unchanged. This release fixes bugs in the original code, restructures the
repository and adds a parameter study on the synthetic data.

### Selection settings

`experiments/sweep_synthetic.py` trains DNFS for a grid of lambda values and applies the
selection rule to the stored masks for a grid of delta and p, without retraining. The default
settings of `experiments/synthetic.py` come from this search:

| Task | lambda | delta |
|---|---|---|
| Regression, linear and non-linear | 20 | 0.2 |
| Classification, linear | 10 | 0.2 |
| Classification, non-linear | 1 | 0.02 |

On ten seeds that were not used in the search (15 to 24) they give optimal subsets in 100 %,
90 %, 90 % and 90 % of the runs for linear regression, linear classification, non-linear
regression and non-linear classification. The default lambda of the 20 Newsgroups (Basehock)
script is 2. The README lists all results and describes how lambda was chosen.

`experiments/synthetic.py --scale-target` min-max scales the regression target, so that the
sigmoid output of the task network can fit it (validation MAE 0.16 to 0.30 instead of about
1.8). With lambda = 200 and delta = 0.01 the selection is then optimal in 100 % (linear) and
70 % (non-linear) of the runs on seeds 15 to 24.

### Fixes

- New permutation for every batch (`np.random.permutation` inside `tf.function` was fixed at
  trace time).
- The penalization history was always zero; it is now recorded.
- `penalization_fn` and `optimizer` arguments of `compile` are used.
- The selection interval includes the last epoch; `eval` returns an index array.
- Classification, MNIST, Basehock and Ames scripts run again (typo, missing one-hot encoding,
  commented-out training, fixed local path).
- Works with TensorFlow 2.9 to 2.22 (Keras 2 and 3) and pandas 2 and 3.

### Other changes

- Package `dnfs/` with `FeatureSelector`, `select_features`, synthetic data and retraining
  helpers; command-line scripts in `experiments/`.
- `--evaluate` retrains a task network and an SVM/SVR on all and on the selected features;
  `--compare-thresholds` reports several values of delta from one run.
- MNIST is loaded with `keras.datasets.mnist` instead of OpenML.
- Unit tests, GitHub Actions, lean `requirements.txt`, pinned `requirements-paper.txt`,
  `pyproject.toml`, MIT license, `CITATION.cff`.

## 1.0.0 (2025)

Code as published with the paper (tag `v1.0.0`).
