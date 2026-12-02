# Data for the figures

These files hold the results of the runs shown in the main README. `docs/make_figures.py`
reads only this folder, so the figures can be made again without training. All runs used
TensorFlow 2.9 (`requirements-paper.txt`) on CPU.

| File | Content | Produced by |
|---|---|---|
| `sweep_seeds0-14.csv` | share of valid and optimal subsets and mean subset size for every task, lambda, delta and p | `experiments/sweep_synthetic.py run` on seeds 0 to 4 (all lambda) and 5 to 14 (the most promising lambda), then `analyze --csv` |
| `heldout_seeds15-24.csv` | the same for the Table E.7 and version 1.1 settings | `sweep_synthetic.py run --seeds 15 ... 24`, then `analyze --csv` |
| `synthetic_masks_seeds15-24.npz` | mask history, array of shape (seeds, features, epochs) = (10, 10, 400), one per task and setting, keys such as `reg__tuned` and `cls-nl__paper` | the runs behind `heldout_seeds15-24.csv` |
| `mnist_lambda10.npz` | mask history (784 x 300, float16), selected pixels per epoch, validation accuracy, and the mean of all 70,000 MNIST images | `experiments/mnist.py --evaluate --output ...` |
| `ames_lambda20.npz` | mask history (276 x 600, float16), selected features per epoch, validation MAE | `experiments/ames.py --evaluate --output ...` |
| `*_summary.json` | selected features and retrained scores (task network, SVM/SVR) on all and on the selected features, for several delta | the JSON summary written by `--output` |

The benchmark runs used seed 0. The MNIST summaries for lambda = 3 and 30 and the 20 Newsgroups
summaries for lambda = 0.5 and 5 belong to the comparison in the README and are not plotted.
