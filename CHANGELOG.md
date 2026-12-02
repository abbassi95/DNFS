# Changelog

## Unreleased

### Documentation

- The README explains the method with the equations of the paper (losses, training loop,
  selection rule, estimate of lambda, synthetic data and Definitions 1 to 3).
- Figures and animations from real runs: the mask during training on the synthetic data and on
  MNIST, the parameter study, the comparison of the old and new settings on held-out seeds,
  the number of selected features per epoch, and the benchmark results.
- `docs/make_figures.py` makes all figures from the stored results in `docs/data`, without
  training.

## 1.1.0 (2026-12)

The DNFS method is unchanged. This release fixes bugs in the original code, restructures the
repository and adds a parameter study on the synthetic data.

### Selection settings for the synthetic data

With the settings of Table E.7 (lambda = 2 or 3, delta = 0.01) the original and the refactored
code reproduce Table 1 only for linear regression. A sweep over lambda (0.5 to 30), delta (0.005
to 0.2) and p (0.5 to 0.9) with `experiments/sweep_synthetic.py` showed that a larger lambda
together with a larger threshold delta separates the redundant features much more reliably.
The new defaults of `experiments/synthetic.py` are

| Task | lambda | delta |
|---|---|---|
| Regression, linear and non-linear | 20 | 0.2 |
| Classification, linear | 10 | 0.2 |
| Classification, non-linear | 1 | 0.02 |

On ten seeds that were not used to choose them (seeds 15 to 24), the share of optimal subsets
rose from 100/60/20/0 % to 100/90/90/90 % for linear regression, linear classification,
non-linear regression and non-linear classification. The settings of version 1.0 remain
available with `--settings paper`.

On the benchmark data the paper settings were kept for MNIST and Ames. For the 20 Newsgroups
(Basehock) script the default lambda is now 2 instead of 0.5: 278 of 20,000 terms and 98.0 %
accuracy of the retrained task network, against 121 terms and 95.5 % (single runs). See the
README for all benchmark runs.

### Choice of lambda

The estimate of Eq. 7 was checked on the synthetic data. It is good for linear regression with a
scaled target but not for the other tasks, and two rules that need no ground truth (smallest
subset within a validation tolerance, largest gap in the mask) did not do better. The README
section "Choosing lambda" describes these tests and the recommended search around the Eq. 7
estimate. `sweep_synthetic.py` gained `--normalize-target` and now stores the full training
history.

The synthetic regression scripts never scaled the target, so the sigmoid output of the task
network could not fit it (validation MAE about 1.8). `experiments/synthetic.py --scale-target`
scales it; with lambda = 200 and delta = 0.01 the task network fits (MAE 0.16 to 0.30) and the
selection is optimal in 100 % (linear) and 70 % (non-linear) of ten held-out runs, against
100 % and 90 % without scaling.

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
- `--evaluate` retrains a task network and an SVM/SVR on all and on the selected features
  (Table 2, Table C.6); `--compare-thresholds` reports several values of delta from one run.
- MNIST is loaded with `keras.datasets.mnist` instead of OpenML.
- Unit tests, GitHub Actions, lean `requirements.txt`, pinned `requirements-paper.txt`,
  `pyproject.toml`, MIT license, `CITATION.cff`.

## 1.0.0 (2025)

Code as published with the paper (tag `v1.0.0`).
