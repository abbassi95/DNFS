# DNFS: embedded feature selection with a dual-network architecture

[![tests](https://github.com/abbassi95/DNFS/actions/workflows/tests.yml/badge.svg)](https://github.com/abbassi95/DNFS/actions/workflows/tests.yml)

Code for the paper

> A. Abbassi, A. Dörpinghaus, N. Römgens, T. Grießmann and R. Rolfes.
> Embedded feature selection using dual-network architecture.
> *Machine Learning with Applications* 21 (2025) 100672.
> [doi:10.1016/j.mlwa.2025.100672](https://doi.org/10.1016/j.mlwa.2025.100672)

The accepted manuscript is in [paper/accepted_manuscript.pdf](paper/accepted_manuscript.pdf).
The published version is open access under the DOI above.

<p align="center">
  <img src="docs/figures/method.gif" width="100%"
       alt="Animation of one DNFS training step: batch, shuffled batch, selection network, mask, masked batch, task network and the two losses">
</p>

DNFS selects features by training two networks together. The selection network sees the batch
with its rows shuffled and outputs a mask over the features. The task network is trained on the
masked batch, and the selection network is trained to keep the mask small while the task loss
stays low. The animation is driven by a real run on the linear synthetic regression data:
features x3, x5, x7 and x8 keep a large mask value, and the other six drop below the threshold
within about 60 epochs.

## Method

DNFS trains two multilayer perceptrons together: a task network $\Pi$ that solves the
prediction task, and a selection network $\Gamma$ that decides which features $\Pi$ may use.
For a batch $x \in \mathbb{R}^{B \times d}$ with targets $y$, let $x'$ be the same batch with
its rows in random order. The selection network maps $x'$ to a mask

$$
m = \Gamma(x') \in [0, 1]^{B \times d},
$$

with a sigmoid output layer, one entry per sample and feature. Row $i$ of the mask is computed
from a different sample than row $i$ of $x$, so the mask cannot encode the individual sample
and becomes in effect a global weight per feature. The task network sees only the masked batch
$m \odot x$ ($\odot$ is the element-wise product) and is trained on the task loss

$$
L_T = l\big(\Pi(m \odot x),\, y\big) \qquad \text{(1)}
$$

where $l$ is the mean squared error for regression and the cross-entropy for classification.
After one optimizer step of $\Pi$ on $L_T$, the selection network takes one step on

$$
L_S = \lambda\, L_T + p(m), \qquad p(m) = \frac{1}{B d} \sum_{b=1}^{B} \sum_{i=1}^{d} m_{bi} \qquad \text{(2)}
$$

The penalization $p(m)$ pushes mask entries towards zero, and $\lambda L_T$ keeps those
features that the task network needs. The factor $\lambda > 0$ is the only hyperparameter of
the method. A small $\lambda$ makes the penalization dominate and removes features until the
task loss rises; a large $\lambda$ keeps more features.

Per batch, the training loop (Algorithm 1 of the paper) is:

1. shuffle the rows of $x$ to get $x'$ and compute $m = \Gamma(x')$;
2. update $\Pi$ with the gradient of $L_T$ with respect to its weights;
3. compute $L_T$ again with the updated $\Pi$ and update $\Gamma$ with the gradient of $L_S$.

The mask averaged over all samples of an epoch is recorded after every epoch. Let $m_i^{(e)}$
be this average for feature $i$ in epoch $e$, $E$ the number of epochs, and
$W = \{\lfloor (E-1)/2 \rfloor, \dots, E-1\}$ the second half of training. Feature $i$ is
selected (Section 6.5) if

$$
\frac{1}{|W|} \sum_{e \in W} \mathbf{1}\big[m_i^{(e)} > \delta\big] > p
$$

with a threshold $\delta$ and a fraction $p = 0.75$. The number of selected
features is not fixed in advance; it follows from $\lambda$. Counting over a window instead of
taking the last epoch means that a mask entry which moves up and down around $\delta$ does not
decide the selection by chance.

### Estimate of lambda

Section 6.3 of the paper chooses $\lambda$ so that $\lambda L_T$ and $p(m)$ start out of the
same order of magnitude:

$$
\lambda_\text{calc} = \frac{1}{\log |C|} \ \text{(classification, } |C| \text{ classes)},
\qquad
\lambda_\text{calc} = \frac{1}{0.1\, \bar{y}} \ \text{(regression)} \qquad \text{(7)}
$$

where $\bar{y}$ is the mean of the target after min-max scaling to $[0, 1]$. The section
[Choosing lambda](#choosing-lambda) below describes how the values used here were found.

### Synthetic data

The synthetic datasets of Section 4.1 have ten features. Six are independent standard normal
variables, $x_0, \dots, x_4, x_9 \sim \mathcal{N}(0, 1)$. Four are functions of the first four,
either linear (Eq. 3) or non-linear (Eq. 4):

| | Linear (Eq. 3) | Non-linear (Eq. 4) |
|---|---|---|
| $x_5$ | $6 x_2$ | $x_2^3$ |
| $x_6$ | $-0.5\, x_3$ | $-0.5\, x_3^5 / (1 + e^{x_0})$ |
| $x_7$ | $5 x_0$ | $5 \arctan x_0$ |
| $x_8$ | $-2 x_1$ | $-2 \exp(x_1^3)$ |

The regression target (Eq. 5) and the classification target (Eq. 6) depend on $x_0$ to $x_3$
only. The classification labels below are the ones the code uses; Eq. (6) of the paper writes
the complement, which is the same binary task.

$$
y = -2 \sin x_0 + \max(x_1, 0) + x_2 + e^{-x_3} + \varepsilon, \qquad
\varepsilon \sim \mathcal{N}(0, 0.1^2) \qquad \text{(5)}
$$

$$
y = \mathbf{1}\Big[\, 4 < \textstyle\sum_{j=0}^{3} x_j^2 < 16 \,\Big] \qquad \text{(6)}
$$

So $x_4$ and $x_9$ are noise, and each of the pairs $(x_0, x_7)$, $(x_1, x_8)$, $(x_2, x_5)$,
$(x_3, x_6)$ carries the same information, since each function is invertible. A selected subset
$S$ is called

- valid (Definition 1) if it contains at least one feature of each pair and neither $x_4$ nor
  $x_9$;
- minimal (Definition 2) if no valid subset is smaller, which here means $|S| = 4$;
- optimal (Definition 3) if it is valid and minimal, that is, exactly one feature of each pair.

There are $2^4 = 16$ optimal subsets. The tests in `tests/test_synthetic.py` check the
generated data against Eqs. (3) to (6) and these definitions.

## Installation

Two setups are supported.

The versions used for the paper (Python 3.10 is required for TensorFlow 2.9):

```bash
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-paper.txt
```

A current setup (tested with Python 3.12, TensorFlow 2.22 and Keras 3):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code runs on CPU; no GPU is needed for any of the experiments. It was tested on Linux
(for the paper) and on Windows 11. Optionally install the package with `pip install -e .` to
import `dnfs` from anywhere.

## Usage

```python
from dnfs import FeatureSelector

# X_train: (n, 276) array, y_train: (n,) target scaled to [0, 1]
selector = FeatureSelector(selector_nodes=[276, 256, 276],
                           task_nodes=[276, 128, 64, 32, 1],
                           task_activation="relu")
selector.compile(factor_loss=20)          # lambda
history = selector.fit(600, X_train, y_train, validation_data=(X_val, y_val))
selected = selector.eval()                # indices of the selected features
```

For classification, pass one-hot labels and
`compile(factor_loss=..., regression=False, loss="categorical_crossentropy", metric="categorical_accuracy")`.
`history["masks"]` holds the mask of every epoch (features x epochs), and `history["num"]` the
number of mask entries above the threshold per epoch. `compile` also accepts a custom
penalization function, custom optimizers, and early stopping on the validation metric
(`early_stopping=(patience, window)`).

The first and last layer of the selection network must equal the number of features. The
selection network uses dropout 0.5 after each hidden layer.

## Reproducing the experiments

All settings can be changed on the command line (`--help`). `--evaluate` additionally retrains
a task network and an RBF SVM/SVR (C = 1, epsilon = 0.01) on all features and on the selected
ones. `--compare-thresholds 0.05 0.1` reports the selection for further values of delta from
the same training run. `--output DIR` saves the training history and a JSON summary.

| Experiment | Command | Epochs | lambda | delta | Batch |
|---|---|---|---|---|---|
| Synthetic regression | `python experiments/synthetic.py --task regression` | 400 | 20 | 0.2 | 32 |
| Synthetic classification | `python experiments/synthetic.py --task classification` | 400 | 10 | 0.2 | 32 |
| Non-linear regression | add `--nonlinear` | 400 | 20 | 0.2 | 32 |
| Non-linear classification | add `--nonlinear` | 400 | 1 | 0.02 | 32 |
| MNIST | `python experiments/mnist.py` | 300 | 10 | 0.01 | 64 |
| MNIST, 3 against 8 | `python experiments/mnist.py --digits 3 8 --factor-loss 1.44` | 300 | 1.44 | 0.01 | 64 |
| Ames housing | `python experiments/ames.py` | 600 | 20 | 0.01 | 32 |
| 20 Newsgroups (Basehock) | `python experiments/basehock.py` | 200 | 2 | 0.01 | 64 |

The selection fraction is p = 0.75 everywhere. The synthetic script accepts `--trials N` to
repeat the selection with N seeds and report the share of valid and optimal subsets. MNIST is
downloaded by Keras and the 20 Newsgroups data by scikit-learn on first use. The Ames data are
included in `data/AmesHousing.csv` (De Cock, 2011).

On a 16-core CPU, one synthetic run takes about one minute, MNIST and Ames about 8 minutes,
and 20 Newsgroups with 20,000 terms 9 to 17 minutes.

## Results

All results below were obtained with the settings in the table above, TensorFlow 2.9 and a
sigmoid output layer for the synthetic tasks.

### Synthetic data

Ten runs per task (seeds 15 to 24, 400 epochs). Valid: the subset contains one feature of each
redundant pair and no noise feature. Optimal: valid and of size 4.

| Task | Valid | Optimal | Subset size |
|---|---|---|---|
| Regression, linear | 100 % | 100 % | 4.0 +- 0.0 |
| Classification, linear | 90 % | 90 % | 3.9 +- 0.3 |
| Regression, non-linear | 100 % | 90 % | 4.1 +- 0.3 |
| Classification, non-linear | 100 % | 90 % | 4.1 +- 0.3 |

The animation shows the mask during one of these runs (seed 15) for each task. Blue bars are
the independent features x0 to x3, orange bars the features x5 to x8 that are functions of
them, and gray bars the noise features x4 and x9.

<p align="center">
  <img src="docs/figures/synthetic_masks.gif" width="760"
       alt="Mask values of the ten synthetic features over 400 training epochs for the four synthetic tasks">
</p>

The number of features above delta settles at four in all tasks, after about 50 epochs for
non-linear classification and after 150 to 300 epochs for the other tasks.

<p align="center">
  <img src="docs/figures/convergence.png" width="100%"
       alt="Number of features above the threshold per epoch, mean and range over ten seeds">
</p>

### Benchmark data

One run per dataset (seed 0) with `--evaluate`. Accuracy and MAE are on the validation split,
for a task network and an SVM/SVR retrained on all and on the selected features.

| Dataset | Selected | Task network, all / selected | SVM, all / selected |
|---|---|---|---|
| MNIST | 67 of 784 | 95.2 % / 94.5 % | 95.3 % / 94.0 % |
| Ames housing | 21 of 276 | 18,068 $ / 17,365 $ | 18,186 $ / 16,604 $ |
| 20 Newsgroups (Basehock script) | 278 of 20,000 | 99.2 % / 98.0 % | 98.7 % / 96.7 % |

On Ames the selected features give a lower error than all features for both models, and the
DNFS task network itself reaches a validation MAE of 15,628 $ in the last epoch. On MNIST and
20 Newsgroups the accuracy with the selected features is 0.7 to 2 points lower, with 9 % and
1.4 % of the features. These are single runs, so differences of one point are within the
run-to-run spread.

<p align="center">
  <img src="docs/figures/benchmarks.png" width="100%"
       alt="Validation scores of a task network and an SVM retrained on all and on the selected features">
</p>

On MNIST the mask starts with all 784 pixels and shrinks to 67 within 250 epochs. The selected
pixels lie in the center of the image, where the digits differ; the border pixels, which are
almost always zero, are gone after a few epochs.

<p align="center">
  <img src="docs/figures/mnist_mask.gif" width="700"
       alt="MNIST mask over 300 epochs and the number of pixels above the threshold">
</p>

<p align="center">
  <img src="docs/figures/mnist_selected.png" width="520"
       alt="Mean MNIST digit and the 67 selected pixels">
</p>

With ten classes the selected pixels are spread over the whole digit, because almost every
region separates some pair of digits. The selection is easier to read for two classes. With only
the digits 3 and 8 (13,966 images, 10,000 used, lambda = 1.44 from Eq. 7), DNFS keeps 18 pixels.
A task network retrained on them reaches 97.6 % validation accuracy, against 99.3 % with all
784 pixels. An 8 differs from a 3 mainly on the left side, where the 8 closes both of its loops
and the 3 stays open. Fourteen of the 18 pixels lie on the left side of the lower loop, three on
the left side of the upper loop, and one on the right edge. With lambda = 5 and 20 DNFS kept 22 and 30
pixels in the same regions, with 98.3 % accuracy in both cases.

<p align="center">
  <img src="docs/figures/mnist38_mask.gif" width="700"
       alt="Mask for the digits 3 and 8 over 300 epochs, drawn over the difference of the mean digits">
</p>

<p align="center">
  <img src="docs/figures/mnist38_selected.png" width="100%"
       alt="Mean 3, mean 8, their difference and the 18 selected pixels">
</p>

On Ames two features dominate the mask, the above-ground living area and the overall quality
rating. The other 19 selected features have small but stable mask values over the second half
of training.

<p align="center">
  <img src="docs/figures/ames_features.png" width="560"
       alt="The 21 features selected on the Ames housing data and their mean mask value">
</p>

## Choosing lambda

Eq. (7) gives a first value of lambda. We used it as the starting point and trained DNFS for a
range of values around it. For the synthetic data, `experiments/sweep_synthetic.py` trained DNFS
for lambda in {0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30} on seeds 0 to 4 (5 to 14 for the most
promising values) and applied the selection rule to the stored masks for delta in
{0.005, 0.01, 0.02, 0.05, 0.1, 0.2} and p in {0.5, 0.75, 0.9}, which needs no retraining. The
settings in the table above are the best ones of this search. The results on seeds 15 to 24
were not used to choose them.

The heatmaps show the share of optimal subsets over lambda and delta (p = 0.75). For linear
regression many settings work. For the other tasks the good region is narrower, and for
non-linear classification it lies at a smaller lambda than for the other three tasks. A larger
lambda keeps the mask entries of the needed features high, so a larger delta can then separate
them from the redundant ones.

<p align="center">
  <img src="docs/figures/parameter_study.png" width="100%"
       alt="Heatmaps of the share of optimal subsets over lambda and delta for the four synthetic tasks">
</p>

We did not find a rule that picks lambda without such a search. Choosing per run the smallest
subset whose cross-validated SVM score is close to the best, or choosing delta at the largest
gap in the time-averaged mask, did not give better subsets than the fixed settings. For new
data we suggest training DNFS for values around the estimate of Eq. (7) on a logarithmic
scale and comparing the subset size and the validation score of a
model retrained on the selected features. `--compare-thresholds` shows the effect of delta from
the same run. On the benchmark data delta had almost no effect, because the mask entries end
close to 0 or 1. On 20 Newsgroups, lambda = 0.5, 2 and 5 kept 121, 278 and 386 terms with
95.5 %, 98.0 % and 96.7 % accuracy of the retrained task network; on MNIST, lambda = 3 and 30
kept 94 and 98 pixels without higher accuracy than lambda = 10.

### Scaled regression target

In the synthetic regression scripts the target is not scaled by default, while the task network
ends with a sigmoid. The task network then cannot fit the target: its validation MAE is about
1.8, close to always predicting the mean. The selection still works, but the trained task
network is not usable for prediction. With `--scale-target` the target is min-max scaled and the
task network fits. A sweep over lambda from 10 to 5000 (seeds 0 to 4) gave the best results at
lambda = 150 to 300 with delta = 0.01 to 0.02; 800 instead of 400 epochs did not help. On seeds
15 to 24:

| Regression setup | Linear: optimal | Non-linear: optimal | Task network validation MAE (units of y) |
|---|---|---|---|
| Unscaled target, lambda = 20, delta = 0.2 (default) | 100 % | 90 % | 1.8 |
| Scaled target, lambda = 200, delta = 0.01 (`--scale-target`) | 100 % | 70 % | 0.16 (linear), 0.30 (non-linear) |

In the non-linear runs with a scaled target that were not optimal, the subset was still valid
and kept x6 next to x3 (x6 = -0.5 x3^5 / (1 + exp(x0)) is hard to invert).

## Implementation notes

- The task network of the synthetic tasks ends with a sigmoid for regression and
  classification, as in the original scripts. `--task-activation` changes it.
- The synthetic classification labels are 1 inside the shell 4 < sum x_i^2 < 16, the
  complement of Eq. (6). This is the same binary task.
- MNIST: 10,000 samples, pixels scaled to [0, 1], loaded with Keras.
- 20 Newsgroups: `experiments/basehock.py` uses the classes sci.space and rec.autos with TF-IDF
  (up to 20,000 terms, 1977 documents), like the original script. The Basehock data of the
  paper (7862 features, 1992 documents) were preprocessed differently, and that preprocessing
  is not part of this repository.
- Models retrained with `--evaluate` are trained for 100 epochs by default.

## Changes to the original implementation

Version 1.0 (tag `v1.0.0`) is the code published with the paper. Version 1.1 keeps the method,
restructures the code and sets the defaults listed above; see [CHANGELOG.md](CHANGELOG.md). The
following bugs of the original code are fixed:

- The batch shuffle used `np.random.permutation` inside a `tf.function`, which is evaluated
  once when the graph is traced, so every batch used the same permutation. It is now
  `tf.random.shuffle`, which draws a new permutation for every batch.
- The recorded penalization was always zero because it was never accumulated.
- The `penalization_fn` and `optimizer` arguments of `compile` were ignored.
- `eval` left out the last epoch from the selection interval and returned a tuple, so the
  printed subset size was always 1.
- The classification script failed (typo `threhold`), the MNIST script passed integer labels to
  a categorical loss, the Basehock script crashed (training commented out, 20 outputs for two
  classes), and the Ames script used a fixed local path.
- `requirements.txt` was a full environment export including Windows-only and IDE packages.

## Repository structure

```
dnfs/
  selector.py      FeatureSelector (Algorithm 1) and the MLP builder
  synthetic.py     synthetic datasets (Eqs. 3 to 6) and the valid/optimal checks
  evaluation.py    retraining on selected features (task network, SVM/SVR)
experiments/       one script per dataset, and sweep_synthetic.py for the parameter study
docs/
  make_figures.py  makes the figures and animations of this README from docs/data
  data/            mask histories and scores of the runs shown in the figures
  figures/         the figures and animations
tests/             unit tests (pytest)
data/              Ames housing data
paper/             accepted manuscript
```

## Tests

```bash
pytest
```

The tests check the synthetic data against Eqs. (3) to (6), the selection rule of Section 6.5,
the loss bookkeeping, and short training runs for regression and classification. They take
about 20 seconds on CPU and run on GitHub Actions with both dependency sets.

## Citation

```bibtex
@article{abbassi2025dnfs,
  title   = {Embedded feature selection using dual-network architecture},
  author  = {Abbassi, Abderrahim and D{\"o}rpinghaus, Arved and R{\"o}mgens, Niklas and
             Grie{\ss}mann, Tanja and Rolfes, Raimund},
  journal = {Machine Learning with Applications},
  volume  = {21},
  pages   = {100672},
  year    = {2025},
  doi     = {10.1016/j.mlwa.2025.100672}
}
```

## License

MIT, see [LICENSE](LICENSE). The Ames housing data are from De Cock (2011), Journal of
Statistics Education 19(3).

## Acknowledgements

Funded by the German Federal Ministry for Economic Affairs and Climate Action through the
project SONYA (FKZ 03EE3026B).
