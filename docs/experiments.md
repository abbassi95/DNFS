# Experiments and detailed results

All results on this page that are not marked as published were obtained with the code and the
default settings of this repository and a sigmoid output layer for the synthetic tasks. The
TensorFlow versions are given in [data/README.md](data/README.md).

## Published results and results of this repository

The first column of results is from the paper. The second comes from this repository, where the
settings of the synthetic tasks were chosen again and the 20 Newsgroups data are prepared
differently. The two columns are therefore not repetitions of the same runs.

| Task | Paper | This repository |
|---|---|---|
| Regression, linear: optimal subsets | 100 % (Table 1) | 100 % |
| Classification, linear: optimal subsets | 100 % (Table 1) | 90 % |
| Regression, non-linear: optimal subsets | 95 % (Table 1) | 90 % |
| Classification, non-linear: optimal subsets | 93 % (Table 1) | 90 % |
| MNIST: features, accuracy selected / all | 50 ± 2, 95.5 % / 96.9 % (Table 2) | 67, 94.5 % / 95.3 % |
| Ames: features, MAE selected / all | 20 ± 3, 15,000 USD / 17,000 USD (Table 2) | 21, 17,365 USD / 18,068 USD |
| Basehock: features, accuracy selected / all | 53 ± 4 of 7862, 95 % / 96 % (Table 2) | 278 of 20,000, 98.0 % / 99.2 % |
| MNIST, 3 vs. 8: pixels, accuracy selected | 36, 99 % (Fig. G.9) | 18, 97.6 % |

The numbers of this repository are from ten runs for the synthetic tasks and from one run for each
of the other data sets. The published settings are in Tables E.7 and E.8 of the paper and the
settings used here in the README. The scripts take other values of lambda with `--factor-loss`.

## Synthetic data

The datasets of Section 4.1 have ten features. Six are independent standard normal variables,
$x_0, \dots, x_4, x_9 \sim \mathcal{N}(0, 1)$. Four are functions of the first four, either linear
(Eq. 3) or non-linear (Eq. 4):

| | Linear (Eq. 3) | Non-linear (Eq. 4) |
|---|---|---|
| $x_5$ | $6 x_2$ | $x_2^3$ |
| $x_6$ | $-0.5 x_3$ | $-0.5 x_3^5 / (1 + e^{x_0})$ |
| $x_7$ | $5 x_0$ | $5 \arctan x_0$ |
| $x_8$ | $-2 x_1$ | $-2 \exp(x_1^3)$ |

The regression target (Eq. 5) and the classification target (Eq. 6) depend on $x_0$ to $x_3$ only.
The classification labels below are the ones the code uses; Eq. (6) of the paper writes the
complement, which is the same binary task.

$$
y = -2 \sin x_0 + \max(x_1, 0) + x_2 + e^{-x_3} + \varepsilon, \qquad
\varepsilon \sim \mathcal{N}(0, 0.1^2) \qquad \text{(5)}
$$

$$
y = \mathbf{1}\Big[\, 4 < \textstyle\sum_{j=0}^{3} x_j^2 < 16 \,\Big] \qquad \text{(6)}
$$

So $x_4$ and $x_9$ are noise, and the pairs $(x_0, x_7)$, $(x_1, x_8)$, $(x_2, x_5)$, $(x_3, x_6)$
are redundant. A selected subset $S$ is called

- valid (Definition 1) if it contains at least one feature of each pair and neither $x_4$ nor
  $x_9$;
- minimal (Definition 2) if no valid subset is smaller, which here means $|S| = 4$;
- optimal (Definition 3) if it is valid and minimal, that is, exactly one feature of each pair.

There are $2^4 = 16$ optimal subsets. `tests/test_synthetic.py` checks the generated data against
Eqs. (3) to (6) and these definitions.

Ten runs per task (seeds 15 to 24, 400 epochs) gave:

| Task | Valid | Optimal | Subset size |
|---|---|---|---|
| Regression, linear | 100 % | 100 % | 4.0 ± 0.0 |
| Classification, linear | 90 % | 90 % | 3.9 ± 0.3 |
| Regression, non-linear | 100 % | 90 % | 4.1 ± 0.3 |
| Classification, non-linear | 100 % | 90 % | 4.1 ± 0.3 |

<p align="center">
  <img src="figures/convergence.png" width="100%"
       alt="Heatmaps of the number of features above the threshold against the epoch, one per synthetic task. The colour is the number of runs, of ten. After 33 to 144 epochs in the median the runs are in the row of four features.">
</p>

Most runs reach four features and then stay there, linear regression first (from epoch 33 on in
the median) and non-linear classification last (from epoch 144). In single
epochs some runs are above or below four late in training. This is why the selection rule counts over the second half of the
epochs and does not take the last one.

<p align="center">
  <img src="figures/stability.png" width="100%"
       alt="Left: number of runs, of ten, that select each synthetic feature, grouped by redundant pairs. Right: the same number for every MNIST pixel, printed on the pixels, with the outlines of the mean 3 and the mean 8.">
</p>

Another seed mostly gives the same subset. In the linear tasks DNFS always kept the feature of a
pair with the larger standard deviation (x7 = 5 x0, x8 = -2 x1, x5 = 6 x2, and x3 instead of
x6 = -0.5 x3). The inputs are not standardised in these experiments. In the non-linear tasks there
is no such pattern.

## MNIST with ten digits

10,000 images, of which 2,000 are used for validation.

<p align="center">
  <img src="figures/mnist_mask.gif" width="100%"
       alt="Animation of the MNIST mask over 300 epochs: the mask shrinks from 784 to 67 pixels, one test image of every digit is shown after multiplication with the mask, and the validation accuracy stays between 92 and 95 percent.">
</p>

<p align="center">
  <img src="figures/mnist_selected.png" width="100%"
       alt="The 67 selected pixels on the mean MNIST image, the number of pixels per epoch, and one test image of every digit with only the selected pixels visible.">
</p>

The border pixels, which are almost always zero, are gone after a few epochs. The selected pixels
are spread over the whole digit, because almost every region separates some pair of digits. In the
masked images, white pixels are selected but have no ink, and gray pixels are not selected. The
images are the third test image of every digit.

## MNIST, digits 3 and 8

The run shown in the README (lambda = 1.44, seed 0) kept 18 pixels, and the retrained task network
reached 97.6 % with them and 99.3 % with all pixels. With lambda = 5 and 20 DNFS kept 22 and 30
pixels, with 98.3 % accuracy in both cases.

Ten further runs with lambda = 1.44 and seeds 0 to 9 kept 18.1 ± 1.4 pixels (16 to 20). The
retrained task network reached 97.3 ± 0.7 % with the selected pixels and 99.1 ± 0.2 % with all
pixels, the SVM 97.5 ± 0.5 % and 98.8 ± 0.2 %.

The number of pixels and their region are similar in all runs, the single pixels are not. The ten
runs selected 83 different pixels, 42 of them only once, and no pixel was selected in more than
seven runs (panel b of the stability figure above). 86 % of the selections lie on the left side,
where the 8 closes its loops. Neighbouring pixels carry nearly the same information, so which of
them is kept depends on the seed.

<p align="center">
  <img src="figures/training_dynamics.png" width="100%"
       alt="Left: weighted task loss and penalization, the two parts of the selection loss, over 300 epochs on logarithmic axes. The curves cross at epoch 4. Right: the number of pixels above the threshold falls from 784 to 15 to 19. Mean and range of ten runs.">
</p>

The task loss falls within the first epochs, and from epoch 4 on the mean penalization is larger than
the mean weighted task loss. From epoch 20 on, the penalization makes up 88 % of
the selection loss on average, and the number of pixels falls slowly from about 37 to 17.

## Ames housing

2,930 houses with 276 features after one-hot encoding.

<p align="center">
  <img src="figures/ames_features.png" width="100%"
       alt="The 21 selected Ames features ranked by mean mask value on a logarithmic axis. Living area and overall quality are near 0.8, the others between 0.01 and 0.07. On the right the mask values of all 276 features, of which 224 are at 0.000001 or below.">
</p>

Five more features have a mean mask value slightly above delta, but they are above it in less than
75 % of the epochs and are therefore not selected.

Two features dominate the mask, the living area above ground and the overall quality rating. The
other 19 selected features have small but stable values. A large mask value means that the feature
reaches the task network with little damping. The first layer of the task network can compensate a
small mask value, so the values are a ranking within this model and no measure of a causal effect.
The DNFS task network itself reaches a validation MAE of 15,628 USD in the last epoch.

## 20 Newsgroups

`experiments/basehock.py` uses the classes sci.space and rec.autos with TF-IDF (up to 20,000 terms,
1977 documents), like the original script. The Basehock data of the paper (7862 features, 1992
documents) were prepared differently, and that preprocessing is not part of this repository.
With lambda = 0.5, 2 and 5 DNFS kept 121, 278 and 386 terms, and the retrained task network reached
95.5 %, 98.0 % and 96.7 % accuracy.

## Implementation notes

- The task network of the synthetic tasks ends with a sigmoid for regression and classification, as
  in the original scripts. `--task-activation` changes it.
- MNIST: 10,000 samples, pixels scaled to [0, 1], loaded with Keras.
- Models retrained with `--evaluate` are trained for 100 epochs by default.
- One synthetic run takes about one minute on a 16-core CPU, MNIST and Ames about 8 minutes, and
  20 Newsgroups with 20,000 terms 9 to 17 minutes.
- The recorded synthetic run (seed 15) could be repeated exactly. On MNIST the same seed gives other
  pixels with another TensorFlow version, because the networks start from other weights, and with
  another number of CPU threads.

## Changes to the original implementation

Version 1.0 (tag `v1.0.0`) is the code published with the paper. Version 1.1 keeps the method,
restructures the code and sets the defaults listed in the README; see
[CHANGELOG.md](../CHANGELOG.md). The following bugs of the original code are fixed:

- The batch shuffle used `np.random.permutation` inside a `tf.function`, which is evaluated once
  when the graph is traced, so every batch used the same permutation. It is now
  `tf.random.shuffle`, which draws a new permutation for every batch.
- The recorded penalization was always zero because it was never accumulated.
- The `penalization_fn` and `optimizer` arguments of `compile` were ignored.
- `eval` left out the last epoch from the selection interval and returned a tuple, so the printed
  subset size was always 1.
- The classification script failed (typo `threhold`), the MNIST script passed integer labels to a
  categorical loss, the Basehock script crashed (training commented out, 20 outputs for two
  classes), and the Ames script used a fixed local path.
- `requirements.txt` was a full environment export including Windows-only and IDE packages.
