# Checks of the figures and animations

Checks made in December 2026 on the files in `docs/figures`. The reasons for the changes are in
[visual_upgrade_plan.md](visual_upgrade_plan.md).

## Files

Animations:

| File | Size in pixels | Duration | Frames per second | File size |
|---|---|---|---|---|
| `method.gif` | 1200 x 675 | 20.0 s | 20 | 2.0 MB |
| `method.mp4` | 1920 x 1080 | 20.0 s | 60 | 1.7 MB |
| `synthetic_masks.gif` | 1100 x 688 | 12.5 s | 20 | 1.5 MB |
| `mnist_mask.gif` | 1100 x 544 | 13.0 s | 20 | 1.3 MB |
| `mnist38_mask.gif` | 1100 x 544 | 13.0 s | 20 | 0.6 MB |

Static figures are 2640 pixels wide (8.8 inches, 300 dpi):

| Figure | Height in pixels | PNG | SVG | PDF |
|---|---|---|---|---|
| `method` | 1485 | 421 kB | 278 kB | 77 kB |
| `graphical_abstract` | 1204 | 360 kB | 198 kB | 64 kB |
| `shuffling` | 1365 | 341 kB | 344 kB | 72 kB |
| `convergence` | 1590 | 262 kB | 118 kB | 33 kB |
| `stability` | 1305 | 286 kB | 166 kB | 53 kB |
| `parameter_study` | 2100 | 476 kB | 217 kB | 40 kB |
| `benchmarks` | 1275 | 255 kB | 119 kB | 34 kB |
| `tradeoff` | 1185 | 285 kB | 117 kB | 39 kB |
| `mnist_selected` | 1530 | 170 kB | 149 kB | 53 kB |
| `mnist38_selected` | 1905 | 263 kB | 130 kB | 42 kB |
| `training_dynamics` | 1215 | 328 kB | 162 kB | 55 kB |
| `ames_features` | 1800 | 419 kB | 178 kB | 47 kB |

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

## Second review

The first version of the figures was reviewed again at the width of the README (838 pixels), frame by
frame for the animations. These defects were found and corrected:

| File | Defect | Change |
|---|---|---|
| all GIF files | 15 frames per second do not fit the time unit of a GIF (1/100 s), so the frames lasted 60 or 70 ms in turn | 20 frames per second, every frame lasts 50 ms |
| `method` | the lower part was empty for the first 12 s, no colour keys, the product appeared at once | six steps with their formulas, colour keys, mask and product built row by row |
| `synthetic_masks` | bars began at an arbitrary value of a logarithmic axis, so their length had no meaning | stems begin at the threshold and show the factor above or below it |
| `mnist_mask`, `mnist38_mask` | removed pixels and pixels without ink looked the same, and amber over the difference image gave mixed colours | removed pixels are gray, all ten digits are shown, the mean digits are outlines |
| `graphical_abstract` | the mask was drawn from the selected pixels and not from the stored mask | stored mask of the last epoch (the values are 0.99 to 1 at the 18 pixels and 0 elsewhere) |
| `benchmarks` | the scores had no data set names in their panel, most of the bar area was empty | one row per data set through both panels, axis to 10 % |
| `tradeoff` | four panels for twelve points | two panels with the change of the score |
| `convergence` | the mean of integer counts and a range hid the single runs | number of runs at every count and epoch |
| `stability` | the counts on the pixels were about 6 pixels high | enlarged part of the image, counts about 10 pixels high |
| `mnist38_selected` | the pixels of the lower panel could not be found in the image | numbered pixels |
| `training_dynamics` | two of four panels repeated a part of the others, the task loss was flat on a linear axis | the two parts of the selection loss on one logarithmic axis |
| `ames_features` | lines from an arbitrary start on a logarithmic axis, five features above the threshold but not selected were not explained | guide lines over the full width, a note explains the five features |
| `parameter_study` | text contrast below 4.5 on some cells, repeated axis labels | text colour by contrast (at least 4.7), shared labels |

## Appearance

`visualizations/layout.py` finds text that leaves the canvas or overlaps other text. The tests apply it
to all static figures and to every stage of the animations. It does not find text that lies on lines or
markers, so all figures and frames of every stage were also looked at, for example with
`python -m visualizations.contact_sheet docs/figures/method.gif sheet.png`.

| Width | Result |
|---|---|
| 1012 pixels (page of a file on GitHub) | all text readable |
| 838 pixels (README on GitHub, desktop) | all text readable |
| 360 to 390 pixels (phone) | titles and shapes readable, axis labels and matrix labels are not without zooming |

Blue, teal and amber can be told apart with simulated colour blindness (smallest difference 16.6 for red
or green deficiency, 6.4 for the rare blue deficiency, where labels and shapes help). Text in ink, gray,
blue and dark teal has a contrast of at least 5 on white. Labels of inactive parts are lighter on
purpose (2.6). All images have a white background, also on a dark page.

[before_after.jpg](before_after.jpg) shows the figures before the redesign next to the new ones. It is made
with `python -m visualizations.before_after OLD_DIR docs/before_after.jpg`, where `OLD_DIR` holds the
files of an older commit.

## Reproduction

All files were rendered a second time from a clean copy of the repository. The PNG, SVG, GIF and MP4
files are identical, and the PDF files look the same pixel by pixel. All 56 tests pass in an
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
