# Making the figures and animations

All figures are made from the stored results in [data](data/README.md). No training and no
TensorFlow are needed.

```bash
pip install -r requirements-figures.txt
python -m visualizations.generate_all          # everything
python -m visualizations.generate_figures      # static figures
python -m visualizations.generate_animations   # animations
```

Both commands take names to make only some of the files, for example
`python -m visualizations.generate_figures benchmarks stability`, and `--output DIR` to write to
another folder. ffmpeg comes with the package `imageio-ffmpeg`.

Static figures are written as PNG (300 dpi, 2640 pixels wide) to `docs/figures` and as SVG and PDF to
`docs/figures/vector`. Text in the SVG files is stored as outlines, so they look the same without
the fonts. The PDF files contain the fonts.

Animations are drawn at 1920 pixels width, and the GIF files (1100 or 1200 pixels, 20 frames
per second) are scaled down from these frames. By default only the method animation is also written
as MP4, with 60 frames per second. For talks:

```bash
python -m visualizations.generate_animations --video --uhd --output talk
```

writes MP4 files of all animations with a width of 3840 pixels.

## Figures and their data

| Figure | Content | Data in `docs/data` |
|---|---|---|
| `method` (GIF, MP4, static) | one training step on six rows of a batch, then the mask over 400 epochs | `method_step_seed15.npz` |
| `graphical_abstract` | summary with the digits 3 and 8 as example | `mnist38_lambda1.44.npz` and its summary, `mnist_examples.npz`, other summaries |
| `shuffling` | sample-level mask at four epochs, differences between its rows | `method_step_seed15.npz` |
| `synthetic_masks` (GIF) | mask values on the four synthetic tasks, seed 15 | `synthetic_masks_seeds15-24.npz` |
| `convergence` | number of runs with a given number of features above delta, ten seeds | `synthetic_masks_seeds15-24.npz` |
| `stability` | how often each feature or pixel is selected, ten seeds | `synthetic_masks_seeds15-24.npz`, `mnist38_lambda1.44_seeds0-9.npz` |
| `parameter_study` | share of optimal subsets over lambda and delta | `sweep_seeds0-14.csv` |
| `benchmarks` | scores with all and with the selected features | the summaries of the default settings |
| `tradeoff` | change of the score against the share of features kept | all summaries |
| `mnist_mask` (GIF), `mnist_selected` | mask and selected pixels, ten digits | `mnist_lambda10.npz`, `mnist_examples.npz` |
| `mnist38_mask` (GIF), `mnist38_selected` | the same for the digits 3 and 8 | `mnist38_lambda1.44.npz`, `mnist_examples.npz` |
| `training_dynamics` | weighted task loss, penalization and subset size, ten seeds | `mnist38_lambda1.44_seeds0-9.npz` |
| `ames_features` | mask values of the Ames features | `ames_lambda20.npz` |

Nothing in the figures is drawn by hand except the layer sizes of the networks in the method
figures, which are smaller than in the experiments. The epochs in the animations do not run at
constant speed. The first epochs, where most changes happen, take longer; the current epoch is
always shown.

The six rows in the method animation are shuffled among themselves and none keeps its place, so
that every row can be followed. In training the order of the whole batch is random. The matrices
show the networks after the epoch given in the figure, applied to the same batch, with dropout as in
training. The colours of the inputs show standardised values; the networks see the original ones.

A GIF stores the duration of a frame in hundredths of a second. The animations therefore use 20 frames
per second (0.05 s each), and 60 in the MP4 file, so that every GIF frame is also a video frame.

## Style

`visualizations/colors.py`, `typography.py` and `style.py` hold all settings. A colour always has
the same meaning:

| Colour | Meaning |
|---|---|
| blue `#2563EB` | task network, its loss and accuracy |
| teal `#0D9488` | selection network, mask, penalization |
| amber `#F59E0B` | feature above the threshold, or selected |
| gray `#CBD5E1` | feature below the threshold, or not selected |
| slate `#334155` and mauve `#A3476B` | positive and negative values of the data |

Blue, teal and amber can be told apart with the common forms of colour blindness. Amber has little
contrast on white, so amber marks have a dark outline or a label, and text is never amber. All
static figures are 8.8 inches wide. On a GitHub page the README shows them 838 pixels wide, and the text is then
10 to 17 pixels high.

Text is set in IBM Plex Sans (SIL Open Font License, files and license in `visualizations/fonts`),
formulas in STIX, which is part of matplotlib.

## Repeating the runs

The recorded training step and the ten seeds of the digits 3 and 8 were made with TensorFlow 2.9:

```bash
python experiments/record_step.py --output docs/data/method_step_seed15.npz
python experiments/mnist_examples.py --output docs/data/mnist_examples.npz
for s in 0 1 2 3 4 5 6 7 8 9; do
  python experiments/mnist.py --digits 3 8 --factor-loss 1.44 --seed $s --evaluate \
    --output results/mnist38/seed$s
done
python experiments/collect_seeds.py results/mnist38 docs/data/mnist38_lambda1.44_seeds0-9.npz
```
