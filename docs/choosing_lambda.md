# Choosing lambda and delta

## Estimate of lambda

Section 6.3 of the paper chooses $\lambda$ so that $\lambda L_T$ and $p(m)$ start in the same
order of magnitude:

$$
\lambda_\text{calc} = \frac{1}{\log |C|} \ \text{(classification, } |C| \text{ classes)},
\qquad
\lambda_\text{calc} = \frac{1}{0.1\, \bar{y}} \ \text{(regression)} \qquad \text{(7)}
$$

where $\bar{y}$ is the mean of the target after min-max scaling to $[0, 1]$. We used this value as
the starting point and trained DNFS for a range of values around it.

## Parameter study on the synthetic data

`experiments/sweep_synthetic.py` trained DNFS for lambda in {0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30} on
seeds 0 to 4, and on seeds 5 to 14 for the most promising values. The selection rule was applied to
the stored masks for delta in {0.005, 0.01, 0.02, 0.05, 0.1, 0.2} and p in {0.5, 0.75, 0.9}, which
needs no retraining. The defaults of the scripts are the best settings of this search. The results
in the README are from seeds 15 to 24, which were not used to choose them.

<p align="center">
  <img src="figures/parameter_study.png" width="100%"
       alt="Four heatmaps, one per synthetic task, with the percentage of runs that give an optimal subset for ten values of lambda and six values of delta. The default settings are outlined and reach 93 to 100 percent.">
</p>

For linear regression many settings work. For the other tasks the good region is narrower, and for
non-linear classification it lies at a smaller lambda. A larger lambda keeps the mask entries of
the needed features high, so a larger delta can then separate them from the redundant ones.

We did not find a rule that picks lambda without such a search. Choosing per run the smallest
subset whose cross-validated SVM score is close to the best, or choosing delta at the largest gap
in the time-averaged mask, did not give better subsets than the fixed settings.

## New data

We suggest training DNFS for values around the estimate of Eq. (7) on a logarithmic scale, and
comparing the subset size and the validation score of a model retrained on the selected features.
`--compare-thresholds` shows the effect of delta from the same run.

<p align="center">
  <img src="figures/tradeoff.png" width="100%"
       alt="Change of the score of the retrained task network against the share of features kept. On MNIST, MNIST 3 vs. 8 and 20 Newsgroups the accuracy is 0.3 to 3.8 points lower than with all features. On Ames the error is higher with 2 and 4 features and lower with 21.">
</p>

On MNIST and 20 Newsgroups delta had almost no effect, because the mask entries end close to 0 or
1. The number of features does not always grow with lambda in single runs: on MNIST, lambda = 3, 10
and 30 kept 94, 67 and 98 pixels. On Ames most selected features have mask values between 0.01 and 0.07, so delta
matters there: 0.01, 0.05 and 0.1 keep 21, 4 and 2 features. With delta = 0.2 the same two features
are kept as with 0.1, but the retrained task network failed to train in that run (MAE 176,862 USD),
so the point is not shown.

## Scaled regression target

In the synthetic regression scripts the target is not scaled by default, while the task network
ends with a sigmoid. The task network then cannot fit the target: its validation MAE is about 1.8,
close to always predicting the mean. The selection still works, but the trained task network is not
usable for prediction. With `--scale-target` the target is min-max scaled and the task network
fits. A sweep over lambda from 10 to 5000 (seeds 0 to 4) gave the best results at lambda = 150 to
300 with delta = 0.01 to 0.02; 800 instead of 400 epochs did not help. On seeds 15 to 24:

| Regression setup | Linear: optimal | Non-linear: optimal | Task network validation MAE (units of y) |
|---|---|---|---|
| Unscaled target, lambda = 20, delta = 0.2 (default) | 100 % | 90 % | 1.8 |
| Scaled target, lambda = 200, delta = 0.01 (`--scale-target`) | 100 % | 70 % | 0.16 (linear), 0.30 (non-linear) |

In the non-linear runs with a scaled target that were not optimal, the subset was still valid and
kept x6 next to x3 (x6 = -0.5 x3^5 / (1 + exp(x0)) is hard to invert).
