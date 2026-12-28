# Audit and plan for the figures and the documentation

This page records what was found when the repository, the accepted manuscript and the stored
results were checked in December 2026, and what was changed because of it. The checks of the
finished figures are in [visual_qa_report.md](visual_qa_report.md).

## Findings on the content

| Finding | Consequence |
|---|---|
| The text after Eq. (2) of the paper says that a larger lambda gives a sparser selection. In Eq. (2) and in the code lambda multiplies the task loss, so a larger lambda keeps more features. This agrees with Section 6.3 and the stored runs. | The documentation follows the equation. The manuscript is not changed. |
| In the code the task network is updated first, and the task loss is computed again before the selection network is updated. | The method animation and its captions follow this order. |
| The mask has one row per sample. The old method figure showed only the average over the batch. | The animation shows the sample-level mask. Averages are labelled as averages. |
| The mask row that multiplies a sample is computed from a random sample of the batch. By chance it can be the same sample. | Texts say "random sample" and do not claim that it is always another one. |
| The result with 18 pixels for the digits 3 and 8 comes from this repository. Fig. G.9 of the paper shows another run with 36 pixels and 99 % accuracy. | Both are given, with their source. |
| Published and repeated results were not listed next to each other. | [experiments.md](experiments.md) has a table with both. |
| The README said that the number of selected features settles after about 50 epochs for non-linear classification and later for the other tasks. The stored masks do not support this. | The epochs are now computed from the masks when the figure is made. |
| The accuracy of the task network with all MNIST pixels was printed as 95.2 % and that of the SVM as 95.3 %. Both are 1905 of 2000 images, 95.25 %. | Both are rounded in the same way, to 95.3 %. |
| The README said that all results were made with TensorFlow 2.9. The stored run with 18 pixels for the digits 3 and 8 was made with TensorFlow 2.22 instead. With 2.9 the same seed gives 19 or 20 pixels, depending on the number of threads. | The versions are given in [data/README.md](data/README.md), and ten more seeds were run. |
| No loss curves and no sample-level masks were stored. | One synthetic run and ten runs on the digits 3 and 8 were recorded with the existing training code. |

## Findings on the figures

- The bars of the benchmark figure started at 90 %, which makes small differences look large.
  Accuracy and error were shown with the same bars, and the reduction in features was only in the
  tick labels.
- Colours changed their meaning between figures. Orange was used for updates, for redundant
  features, for the SVM and for selected pixels.
- The smallest labels were about 6 pixels high at the width of a GitHub page.
- The Ames ranking had a linear axis on which 19 of the 21 features could not be compared.
- The parameter study did not show how many runs are behind a cell.
- The method animation changed all of its parts at the same time and had no order of events.
- Figures existed only as PNG or GIF, and making them needed TensorFlow.

## Plan

1. One module for colours, fonts, sizes and export, used by all figures.
2. A method animation in two parts, first one training step and then all epochs, made from a
   recorded run. The static diagram comes from the same code.
3. New versions of all existing figures under their old file names.
4. New figures where the data allow them: the effect of the shuffled input, scores against the
   number of features, losses during training, stability over seeds, and a graphical abstract.
5. A shorter README. Details move to pages in `docs/`.
6. Commands that make every figure from `docs/data`, and tests for the numbers that are shown.
7. Inspection of all figures at desktop, laptop and phone width.

The method, the training code, the default settings and the manuscript are not changed.
