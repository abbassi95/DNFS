# Data for the figures

Results of the runs shown in the main README. The package `visualizations`
reads only this folder, so the figures can be made again without training (see
[figures.md](../figures.md)). The runs used a CPU, the default settings of the experiment scripts
and TensorFlow 2.9 (`requirements-paper.txt`), with one exception: the masks of
`mnist38_lambda1.44.npz` were made with TensorFlow 2.22 (`requirements.txt`). The
version was not checked for the runs of which no masks are stored.

| File | Content | Produced by |
|---|---|---|
| `sweep_seeds0-14.csv` | share of valid and optimal subsets and mean subset size for every task, lambda, delta and p | `experiments/sweep_synthetic.py run` on seeds 0 to 4 (all lambda) and 5 to 14 (selected lambda), then `analyze --csv` |
| `heldout_seeds15-24.csv` | the same for the default lambda of each task on seeds 15 to 24 | `sweep_synthetic.py run --seeds 15 ... 24`, then `analyze --csv` |
| `synthetic_masks_seeds15-24.npz` | mask history per task (keys `reg`, `cls`, `reg-nl`, `cls-nl`), shape (seeds, features, epochs) = (10, 10, 400) | the runs behind `heldout_seeds15-24.csv` |
| `mnist_lambda10.npz` | mask history (784 x 300, float16), selected pixels per epoch, validation accuracy, and the mean of all 70,000 MNIST images | `experiments/mnist.py --evaluate --output ...` |
| `mnist38_lambda1.44.npz` | the same for the digits 3 and 8 only (`--digits 3 8 --factor-loss 1.44`), with the mean 3 and the mean 8 | `experiments/mnist.py --digits 3 8 --evaluate --output ...` |
| `mnist38_lambda1.44_seeds0-9.npz` | ten more runs for the digits 3 and 8: selected pixels, scores of the retrained models, losses and penalization per epoch | `experiments/mnist.py` with `--seed 0` to `9`, then `experiments/collect_seeds.py` |
| `method_step_seed15.npz` | the run of linear classification with seed 15: losses and mask per epoch, and for one batch of 32 rows the row order, the mask of every row and the prediction after every epoch | `experiments/record_step.py` |
| `mnist_examples.npz` | the first six test images of every digit, with their index in the test set | `experiments/mnist_examples.py` |
| `ames_lambda20.npz` | mask history (276 x 600, float16), selected features per epoch, validation MAE | `experiments/ames.py --evaluate --output ...` |
| `*_summary.json` | selected features and retrained scores (task network, SVM/SVR) on all and on the selected features, for several delta | the JSON summary written by `--output` |

The benchmark runs used seed 0. The run in `mnist38_lambda1.44.npz` is the one shown in the figures;
seed 0 in `mnist38_lambda1.44_seeds0-9.npz` is a run with TensorFlow 2.9 and does not give the same
pixels. The MNIST summaries for lambda = 3 and 30, the 3 against 8
summaries for lambda = 5 and 20, and the 20 Newsgroups summaries for lambda = 0.5 and 5 belong to
the comparison in the figure `tradeoff`.
