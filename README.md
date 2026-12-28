# DNFS

Embedded feature selection with a dual-network architecture

[![tests](https://github.com/abbassi95/DNFS/actions/workflows/tests.yml/badge.svg)](https://github.com/abbassi95/DNFS/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.mlwa.2025.100672-2563EB)](https://doi.org/10.1016/j.mlwa.2025.100672)

DNFS finds a small subset of the input features while it trains a neural network for a regression
or classification task. A second network, the selection network, learns a mask over the features
from the loss of the first. The number of selected features is not given in advance. It follows
from one hyperparameter that weighs the task loss against the size of the mask.

This is the code for the paper

> A. Abbassi, A. Dörpinghaus, N. Römgens, T. Grießmann and R. Rolfes.
> Embedded feature selection using dual-network architecture.
> *Machine Learning with Applications* 21 (2025) 100672.
> [doi:10.1016/j.mlwa.2025.100672](https://doi.org/10.1016/j.mlwa.2025.100672) (open access),
> [accepted manuscript](paper/accepted_manuscript.pdf)

<p align="center">
  <img src="docs/figures/method.gif" width="100%"
       alt="Animation of DNFS. The rows of a batch are shuffled, the selection network turns them into a mask, and the mask multiplies the original batch row by row, so that row 1 meets the mask made from sample 4. The task network predicts the target, and two losses update the two networks. Over 400 epochs four of ten mask columns stay above the threshold.">
</p>

The animation shows a recorded run on synthetic data with ten features, first one training step
and then all 400 epochs ([MP4](docs/figures/method.mp4), diagram as
[SVG](docs/figures/vector/method.svg) and [PDF](docs/figures/vector/method.pdf)).

## Overview

| Data | Features kept | Validation score, all features | Validation score, selected |
|---|---|---|---|
| MNIST, 3 vs. 8 | 18 of 784 | 99.3 % | 97.6 % |
| MNIST, ten digits | 67 of 784 | 95.3 % | 94.5 % |
| 20 Newsgroups, two classes | 278 of 20,000 | 99.2 % | 98.0 % |
| Ames housing | 21 of 276 | 18,068 USD | 17,365 USD |

Scores are the accuracy, and for Ames the mean absolute error, of a task network retrained on the
given features. Each row is one run with the code of this repository. On synthetic data with known
redundant features, DNFS found an optimal subset in 90 to 100 % of ten runs per task. The results
published in the paper were obtained with other settings;
[docs/experiments.md](docs/experiments.md) lists both.

## How DNFS works

DNFS trains two multilayer perceptrons together: a task network $\Pi$ that solves the prediction
task, and a selection network $\Gamma$ that decides which features $\Pi$ may use. For every batch
$x$ (Algorithm 1 of the paper):

1. The rows of $x$ are shuffled, which gives $x'$. The selection network computes the mask
   $m = \Gamma(x')$, with one row per sample and one value between 0 and 1 per feature.
2. The task network predicts the target from the masked batch $m \odot x$ and takes one optimizer
   step on the task loss $L_T$.
3. $L_T$ is computed again with the updated task network, and the selection network takes one step
   on $L_S = \lambda L_T + p(m)$, where $p(m)$ is the mean of the mask.

Because of the shuffling, a row of the mask is computed from a random sample of the batch and not
from the sample it multiplies. The mask can therefore not adapt to single samples. In the recorded
run its rows differ at first and become nearly equal during training, so that the mask acts as one
weight per feature.

<p align="center">
  <img src="docs/figures/shuffling.png" width="100%"
       alt="Left: rows of the batch and the mask rows they are multiplied with, which come from other samples. Middle: the complete mask of 32 rows and ten features at epochs 1, 10 and 400; the rows become equal and four columns remain. Right: the standard deviation over the rows falls from about 0.26 to about 0.02, for selected and for other features.">
</p>

## Installation

A current setup (tested with Python 3.12, TensorFlow 2.22 and Keras 3):

```bash
git clone https://github.com/abbassi95/DNFS.git
cd DNFS
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The versions used for the paper need Python 3.10: `pip install -r requirements-paper.txt`. No GPU
is needed. `pip install -e .` makes `dnfs` available outside of this folder.

## Quick start

This example takes one to two minutes on a CPU:

```python
from dnfs import FeatureSelector, generate_data

df = generate_data(linear=True)                  # x0 to x9, only x0 to x3 enter the target
X = df.drop(columns="y").to_numpy()
y = df["y"].to_numpy()

selector = FeatureSelector(selector_nodes=[10, 100, 75, 50, 10],
                           task_nodes=[10, 20, 100, 50, 50, 25, 1],
                           task_activation="sigmoid")
selector.compile(factor_loss=20, threshold=0.2)  # lambda and delta
history = selector.fit(400, X[:1000], y[:1000], validation_data=(X[1000:], y[1000:]))
print(selector.eval())                           # indices of the selected features
```

The first and last layer of the selection network must equal the number of features. For
classification, pass one-hot labels and
`compile(factor_loss=..., regression=False, loss="categorical_crossentropy", metric="categorical_accuracy")`.
`history["masks"]` holds the mask of every epoch, averaged over the samples (features x epochs).
`compile` also accepts a custom penalization function, custom optimizers and early stopping.

## Mathematical formulation

For a batch $x \in \mathbb{R}^{B \times d}$ with targets $y$ and the mask
$m = \Gamma(x') \in [0, 1]^{B \times d}$, the losses are

$$
L_T = l\big(\Pi(m \odot x),\, y\big) \qquad \text{(1)}
$$

$$
L_S = \lambda\, L_T + p(m), \qquad p(m) = \frac{1}{B d} \sum_{b=1}^{B} \sum_{i=1}^{d} m_{bi} \qquad \text{(2)}
$$

where $l$ is the mean squared error for regression and the cross-entropy for classification. The
penalization $p(m)$ pushes all mask entries towards zero, and $\lambda L_T$ keeps those that the
task network needs. A larger $\lambda$ keeps more features.

Let $m_i^{(e)}$ be the mask value of feature $i$ averaged over epoch $e$, $E$ the number of epochs,
and $W = \lbrace \lfloor (E-1)/2 \rfloor, \dots, E-1 \rbrace$ the second half of training. Feature $i$ is
selected (Section 6.5 of the paper) if

$$
\frac{1}{|W|} \sum_{e \in W} \mathbf{1}\big[m_i^{(e)} > \delta\big] > p
$$

with a threshold $\delta$ and a fraction $p = 0.75$. The fraction $p$ is not the penalization
$p(m)$; both names are from the paper.

## Synthetic experiments

The synthetic data have ten features. Four pairs carry the same information, for example $x_0$ and
$x_7 = 5 x_0$, and $x_4$ and $x_9$ are noise. An optimal subset has one feature of each pair and no
noise.

<p align="center">
  <img src="docs/figures/synthetic_masks.gif" width="100%"
       alt="Animation of the mask values of the ten synthetic features over 400 epochs, for linear and non-linear regression and classification. Stems show how far each value is above or below the threshold. At the end one feature of each of the four pairs is above it.">
</p>

| Task | Valid | Optimal | Subset size |
|---|---|---|---|
| Regression, linear | 100 % | 100 % | 4.0 ± 0.0 |
| Classification, linear | 90 % | 90 % | 3.9 ± 0.3 |
| Regression, non-linear | 100 % | 90 % | 4.1 ± 0.3 |
| Classification, non-linear | 100 % | 90 % | 4.1 ± 0.3 |

Ten runs per task (seeds 15 to 24), mean and standard deviation of the subset size. A valid subset
has at least one feature of each pair and no noise. The definitions, the convergence over the
epochs and the stability over the seeds are in [docs/experiments.md](docs/experiments.md).

## Real-world benchmarks

<p align="center">
  <img src="docs/figures/benchmarks.png" width="100%"
       alt="One row per data set. Left: 67 of 784, 18 of 784, 278 of 20,000 and 21 of 276 features are kept, which is 1.4 to 8.5 percent. Right: validation accuracy or error of a task network and an SVM retrained on all and on the selected features.">
</p>

On Ames the selected features give a lower error than all features, for the task network and for
the SVR. On the classification data the accuracy is 0.8 to 2 points lower. These are single runs.
The paper reports 50 ± 2 features for MNIST, 20 ± 3 for Ames and 53 ± 4 for its version of the
Basehock data.

## Interpretable feature selection: MNIST, 3 vs. 8

For images the selected features can be checked by eye. This experiment uses only the digits 3 and
8, so it is a binary task and not the ten-class problem.

<p align="center">
  <img src="docs/figures/mnist38_mask.gif" width="100%"
       alt="Animation of the mask for the digits 3 and 8 over 300 epochs, under the outlines of the mean 3 and the mean 8. The number of pixels falls from 784 to 18, and most remaining pixels lie on the left side, where an 8 has ink and a 3 has none.">
</p>

<p align="center">
  <img src="docs/figures/mnist38_selected.png" width="100%"
       alt="Mean 3 and mean 8, the 18 selected pixels numbered on the difference of the two, the accuracy with 18 and with 784 pixels, and the mean ink of both digits at every selected pixel.">
</p>

An 8 differs from a 3 mainly on the left side, where the 8 closes both loops and the 3 stays open.
Seventeen of the 18 selected pixels lie there, and one lies on the right edge of the lower loop,
where a 3 has more ink. Ten further runs with seeds 0 to 9 kept 16 to 20 pixels and reached 96.5 to
98.4 % accuracy. Most of their pixels are on the left side as well, but the single pixels differ
from run to run ([stability](docs/experiments.md#mnist-digits-3-and-8)). Fig. G.9 of the paper shows
a run with 36 pixels and 99 % accuracy.

## Parameter sensitivity

$\lambda$ has the largest effect on the selection. Eq. (7) of the paper gives a first estimate. We
suggest trying values around it on a logarithmic scale.
[docs/choosing_lambda.md](docs/choosing_lambda.md) shows the parameter study over $\lambda$ and
$\delta$ and the scores for subsets of different size.

## Reproducing the results

| Experiment | Command | Epochs | λ | δ | Batch |
|---|---|---|---|---|---|
| Synthetic regression | `python experiments/synthetic.py --task regression` | 400 | 20 | 0.2 | 32 |
| Synthetic classification | `python experiments/synthetic.py --task classification` | 400 | 10 | 0.2 | 32 |
| Non-linear regression | `... --task regression --nonlinear` | 400 | 20 | 0.2 | 32 |
| Non-linear classification | `... --task classification --nonlinear` | 400 | 1 | 0.02 | 32 |
| MNIST | `python experiments/mnist.py` | 300 | 10 | 0.01 | 64 |
| MNIST, 3 vs. 8 | `python experiments/mnist.py --digits 3 8 --factor-loss 1.44` | 300 | 1.44 | 0.01 | 64 |
| Ames housing | `python experiments/ames.py` | 600 | 20 | 0.01 | 32 |
| 20 Newsgroups (Basehock) | `python experiments/basehock.py` | 200 | 2 | 0.01 | 64 |

`--evaluate` retrains a task network and an RBF SVM/SVR (C = 1, epsilon = 0.01) on all and on the
selected features, `--output DIR` saves the training history, and `--trials N` repeats a synthetic
experiment with N seeds. All options are listed with `--help`. MNIST and the 20 Newsgroups data are
downloaded on first use; the Ames data are included. The settings of the paper are in its Tables
E.7 and E.8.

## Repository structure

```
dnfs/              FeatureSelector (Algorithm 1), synthetic data, retraining
experiments/       one script per data set, parameter sweep, recording of runs for the figures
visualizations/    figures and animations
docs/              detailed results, choice of lambda, stored results, figures
tests/             unit tests (pytest)
data/              Ames housing data
paper/             accepted manuscript
```

`pytest` runs the tests. They also check the numbers shown in the figures against the stored
results.

## Generating figures and animations

```bash
pip install -r requirements-figures.txt
python -m visualizations.generate_all
```

This uses the stored results in `docs/data` and needs no training. [docs/figures.md](docs/figures.md)
lists the data behind every figure. A
[graphical abstract](docs/figures/graphical_abstract.png) for talks and websites is available as
[SVG](docs/figures/vector/graphical_abstract.svg) and
[PDF](docs/figures/vector/graphical_abstract.pdf).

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

MIT, see [LICENSE](LICENSE). The Ames housing data are from De Cock (2011), Journal of Statistics
Education 19(3). The font IBM Plex Sans in `visualizations/fonts` is under the SIL Open Font License.

This work was funded by the German Federal Ministry for Economic Affairs and Climate Action through
the project SONYA (FKZ 03EE3026B).
