# Checks of the figures and animations

Checks made in December 2026 on the files in `docs/figures`. The reasons for the changes are in
[visual_upgrade_plan.md](visual_upgrade_plan.md).

## Files

Animations:

| File | Size in pixels | Duration | Frames per second | File size |
|---|---|---|---|---|
| `method.gif` | 1200 x 675 | 20.0 s | 15 | 1.2 MB |
| `method.mp4` | 1920 x 1080 | 20.0 s | 30 | 1.1 MB |
| `synthetic_masks.gif` | 1100 x 737 | 12.5 s | 15 | 1.1 MB |
| `mnist_mask.gif` | 1100 x 575 | 13.0 s | 15 | 0.9 MB |
| `mnist38_mask.gif` | 1100 x 575 | 13.0 s | 15 | 0.4 MB |

Static figures are 2640 pixels wide (8.8 inches, 300 dpi):

| Figure | Height in pixels | PNG | SVG | PDF |
|---|---|---|---|---|
| `method` | 1485 | 401 kB | 264 kB | 71 kB |
| `graphical_abstract` | 1204 | 328 kB | 156 kB | 52 kB |
| `shuffling` | 1410 | 412 kB | 504 kB | 104 kB |
| `convergence` | 1650 | 314 kB | 210 kB | 51 kB |
| `stability` | 1245 | 200 kB | 122 kB | 41 kB |
| `parameter_study` | 2490 | 511 kB | 227 kB | 40 kB |
| `benchmarks` | 1470 | 283 kB | 110 kB | 27 kB |
| `tradeoff` | 1680 | 330 kB | 127 kB | 32 kB |
| `mnist_selected` | 1590 | 164 kB | 144 kB | 52 kB |
| `mnist38_selected` | 1875 | 243 kB | 134 kB | 43 kB |
| `training_dynamics` | 1620 | 326 kB | 198 kB | 62 kB |
| `ames_features` | 1890 | 380 kB | 167 kB | 46 kB |

## Data

| Check | Result |
|---|---|
| Recorded synthetic run (seed 15) against the stored masks | equal in all epochs |
| Selected features computed from the stored masks against the stored summaries | equal for MNIST (67), digits 3 and 8 (18) and Ames (21) |
| Digits 3 and 8: 18 of 784 pixels, 97.7 % removed, 97.6 % and 99.3 % accuracy | confirmed from the stored summary |
| Valid and optimal subsets of the synthetic tasks against the table in the README | equal |
| Digits 3 and 8 trained again with seed 0 and TensorFlow 2.22 | same 18 pixels, 97.6 % with them, 99.35 % instead of 99.30 % with all pixels |
| The same with TensorFlow 2.9 | 19 pixels and 96.7 % with all CPU threads, 20 pixels and 97.5 % with three threads |
| First epoch of MNIST (ten digits) and Ames with TensorFlow 2.9 | equal to the stored masks up to 2.4e-4 |

The first four are repeated by `tests/test_visualizations.py` (without training), together with the links of all pages
and the drawing of every animation at its transitions.

## Appearance

All figures were rendered and looked at. For the animations this was done with the first and last
frame, frames within every stage and the transition back to the start, for example with
`python -m visualizations.contact_sheet docs/figures/method.gif sheet.png`. Problems found and
corrected were clipped labels, labels touching lines or points, and a mask map that was too dark to
show differences.

| Width | Result |
|---|---|
| 880 pixels (GitHub page on a desktop) | all text readable |
| 720 to 760 pixels (laptop) | all text readable, the axis labels of the method animation are small |
| 360 to 390 pixels (phone) | titles and shapes readable, axis labels and matrix labels are not without zooming |

All images have a white background, also on a dark page. The README was looked at locally on a light
and a dark page. The rendering of the formulas on GitHub itself was not checked.

[before_after.jpg](before_after.jpg) shows the old and the new version of each figure. It is made
with `python -m visualizations.before_after OLD_DIR docs/before_after.jpg`, where `OLD_DIR` holds the
files of an older commit.

## Reproduction

All files were rendered a second time from a clean copy of the repository. The PNG, SVG, GIF and MP4
files are identical, and the PDF files look the same pixel by pixel. All 35 tests pass in a new
environment with Python 3.12 and TensorFlow 2.22, and the example in the README runs there and
selects x3, x5, x7 and x8.

## Limitations

- The scores for MNIST, Ames and 20 Newsgroups are from one run each. Ten seeds exist only for the
  synthetic tasks and the digits 3 and 8.
- For the digits 3 and 8 the number of pixels is stable over the seeds, the single pixels are not
  (see [experiments.md](experiments.md#mnist-digits-3-and-8)).
- The preprocessing of the Basehock data of the paper is not part of this repository, so that result
  cannot be repeated here.
- Losses per epoch were not stored for the older runs. They are shown only for the digits 3 and 8.
- The networks in the method figures are drawn smaller than they are.
