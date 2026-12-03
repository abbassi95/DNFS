# Data for the figures

Results of the runs shown in the main README. `docs/make_figures.py` reads only this folder, so
the figures can be made again without training. All runs used TensorFlow 2.9
(`requirements-paper.txt`) on CPU and the default settings of the experiment scripts.

| File | Content | Produced by |
|---|---|---|
| `sweep_seeds0-14.csv` | share of valid and optimal subsets and mean subset size for every task, lambda, delta and p | `experiments/sweep_synthetic.py run` on seeds 0 to 4 (all lambda) and 5 to 14 (selected lambda), then `analyze --csv` |
| `heldout_seeds15-24.csv` | the same for the default lambda of each task on seeds 15 to 24 | `sweep_synthetic.py run --seeds 15 ... 24`, then `analyze --csv` |
| `synthetic_masks_seeds15-24.npz` | mask history per task (keys `reg`, `cls`, `reg-nl`, `cls-nl`), shape (seeds, features, epochs) = (10, 10, 400) | the runs behind `heldout_seeds15-24.csv` |
| `mnist_lambda10.npz` | mask history (784 x 300, float16), selected pixels per epoch, validation accuracy, and the mean of all 70,000 MNIST images | `experiments/mnist.py --evaluate --output ...` |
| `mnist38_lambda1.44.npz` | the same for the digits 3 and 8 only (`--digits 3 8 --factor-loss 1.44`), with the mean 3 and the mean 8 | `experiments/mnist.py --digits 3 8 --evaluate --output ...` |
| `ames_lambda20.npz` | mask history (276 x 600, float16), selected features per epoch, validation MAE | `experiments/ames.py --evaluate --output ...` |
| `*_summary.json` | selected features and retrained scores (task network, SVM/SVR) on all and on the selected features, for several delta | the JSON summary written by `--output` |

The benchmark runs used seed 0. The MNIST summaries for lambda = 3 and 30, the 3 against 8
summaries for lambda = 5 and 20, and the 20 Newsgroups summaries for lambda = 0.5 and 5 belong to
the comparisons in the README and are not plotted.
