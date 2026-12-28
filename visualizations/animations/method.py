"""One DNFS training step, followed by the mask over all epochs.

All values come from a recorded run (experiments/record_step.py): the matrices are six rows of
one batch, the mask has one row per sample, and the curves are the epoch averages.
"""

import numpy as np
from matplotlib.patches import Circle

from .. import colors as c
from .. import typography as ty
from ..data import FEATURES, load_npz
from ..drawing import UNITS, cells, ease, frame, network, page, path, ramp, text

ROWS, D, CELL = 6, 10, 0.25
WIDTH, HEIGHT = D * CELL, ROWS * CELL
TOP, LOW = 7.5, 4.72                     # upper edge of the matrices of the two rows
X_IN, X_GAMMA, X_MASK, X_MASKED, X_PI, X_OUT = 0.75, 4.0, 6.5, 9.35, 12.45, 14.65
GAMMA_W, PI_W, NET_H = 1.75, 1.6, 1.75
MID_TOP, MID_LOW = TOP - HEIGHT / 2, LOW - HEIGHT / 2
PRODUCT = (X_MASK + WIDTH / 2, MID_TOP)
LOSS_X, LT_Y, LS_Y = 14.35, 5.12, MID_LOW

STAGES = [  # start in seconds, caption
    (0.0, "A batch $x$: rows are samples, columns are features"),
    (1.2, "The rows are shuffled: $x′$ holds the same samples in random order"),
    (3.2, r"The selection network $\Gamma$ turns every shuffled row into a row of the mask"),
    (5.0, "The mask multiplies the original batch, so each row meets the mask of a random sample"),
    (7.0, r"The task network $\Pi$ predicts the target from the masked batch"),
    (8.6, r"The task loss $L_T$ updates $\Pi$"),
    (10.2, r"With $\Pi$ updated, $L_S$ weighs the new $L_T$ against the mean of the mask and updates $\Gamma$"),
    (12.2, "The step is repeated for every batch: the mask rows become equal, most columns vanish"),
    (17.2, "Four of ten features stay above the threshold"),
]
END = 20.0


class MethodScene:
    """Draws the scene at any time between 0 and ``duration`` seconds."""

    duration = END
    size = (ty.WIDTH, ty.WIDTH * 9 / UNITS)

    def __init__(self):
        run = load_npz("method_step_seed15.npz")
        self.x = run["x"][:ROWS]
        self.x = (self.x - run["x"].mean(0)) / run["x"].std(0)  # for the colours only
        self.order = run["permutation"][:ROWS]
        self.target = run["y"][:ROWS, 1:]
        self.mask = run["step_mask"][:, :ROWS]
        self.prediction = run["step_prediction"][:, :ROWS, 1:]
        self.curves = run["history_masks"]
        self.loss_task = run["history_loss_task"]
        self.penalty = run["history_penalization"]
        self.selected = run["selected"]
        self.delta = float(run["threshold"])
        self.factor = float(run["factor_loss"])
        self.epochs = self.curves.shape[1]

    def epoch(self, time):
        """Epoch shown at ``time``; the first epochs, where most changes happen, run slower."""
        u = np.clip((time - STAGES[7][0] - 0.3) / (STAGES[8][0] - STAGES[7][0] - 0.3), 0, 1)
        return 1 + int(round((self.epochs - 1) * u ** 2.3))

    def draw(self, time, static=False):
        """Return the figure at ``time``; ``static`` draws the complete diagram instead."""
        t = END - 1.0 if static else time
        start = [s for s, _ in STAGES]
        epoch = self.epoch(t)
        k = epoch - 1
        final = ramp(t, start[8], start[8] + 0.6)
        above = self.curves[:, k] > self.delta
        fig, ax = page()

        stage = max(i for i, s in enumerate(start) if t >= s - 1e-9)
        if static:
            text(ax, 0.75, 8.58, "Dual-network feature selection: one training step",
                 ty.TITLE + 1.5, ha="left", fontweight="semibold")
        else:
            fade = ramp(t, start[stage], start[stage] + 0.25) if stage else 1
            text(ax, 0.75, 8.58, STAGES[stage][1], ty.TITLE + 0.7, ha="left", alpha=fade)

        self._inputs(ax, t, start, above)
        self._selection(ax, t, start, k, above)
        self._product(ax, t, start, k, above)
        self._task(ax, t, start, k)
        self._losses(ax, t, start, k)
        self._epochs(ax, t, start, epoch, above, final, static)

        if not static:
            veil = ramp(t, END - 0.35, END)
            if veil > 0:
                frame(ax, 0, 9, UNITS, 9, color="none", fill=c.BACKGROUND, zorder=20, alpha=veil)
        return fig

    def _labels(self, ax, x, y, above=None, alpha=1.0):
        """Feature names above a matrix; names of features below the threshold are gray."""
        for i in range(D):
            on = above is None or above[i]
            text(ax, x + (i + 0.5) * CELL, y, FEATURES[i], ty.SMALL + (0.4 if on else 0),
                 c.INK if on else c.INACTIVE_LINE, alpha=alpha)

    def _marks(self, ax, x, y, above, alpha=1.0):
        """Amber bars at the columns above the threshold."""
        for i in np.flatnonzero(above):
            frame(ax, x + i * CELL + 0.03, y, CELL - 0.06, 0.065, color="none", fill=c.SELECTED,
                  zorder=5, alpha=alpha)

    def _row_ids(self, ax, x, y, ids, alpha=1.0):
        for r, number in enumerate(ids):
            text(ax, x - 0.1, y - (r + 0.5) * CELL, str(number + 1), ty.SMALL - 0.6,
                 c.INK_SECONDARY, ha="right", alpha=alpha)

    def _inputs(self, ax, t, start, above):
        text(ax, X_IN + WIDTH / 2, TOP + 0.46, "batch $x$")
        self._labels(ax, X_IN, TOP + 0.15)
        cells(ax, X_IN, TOP, self.x, c.SIGNED_MAP, -2.2, 2.2, CELL)
        self._row_ids(ax, X_IN, TOP, range(ROWS))

        seen = ramp(t, start[1], start[1] + 0.4)
        frame(ax, X_IN, LOW, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        text(ax, X_IN + WIDTH / 2, LOW - HEIGHT - 0.27, "shuffled batch $x′$",
             color=c.INK if seen > 0.5 else c.INACTIVE_LINE)
        for j, row in enumerate(self.order):
            # Rows leave one after another and move to their new position.
            u = ramp(t, start[1] + 0.25 + 0.08 * j, start[1] + 1.15 + 0.08 * j)
            if u <= 0:
                continue
            y0, y1 = TOP - row * CELL, LOW - j * CELL
            x = X_IN + 1.25 * np.sin(np.pi * u)  # around the matrix, not across it
            cells(ax, x, y0 + (y1 - y0) * u, self.x[row], c.SIGNED_MAP, -2.2, 2.2, CELL,
                  zorder=9 if u < 1 else 4)
            text(ax, X_IN - 0.1, y1 - CELL / 2, str(row + 1), ty.SMALL - 0.6, c.INK_SECONDARY,
                 ha="right", alpha=ease((u - 0.8) / 0.2))
        if u >= 1:
            text(ax, X_IN + WIDTH / 2 + 0.15, (TOP - HEIGHT + LOW) / 2, "shuffle rows", ty.NOTE,
                 c.INK_SECONDARY, ha="left")
            path(ax, [(X_IN + WIDTH / 2, TOP - HEIGHT - 0.1), (X_IN + WIDTH / 2, LOW + 0.1)])

    def _selection(self, ax, t, start, k, above):
        working = ramp(t, start[2], start[2] + 0.3)
        wave = (t - start[2] - 0.2) / 0.9 if start[2] < t < start[2] + 1.5 else None
        path(ax, [(X_IN + WIDTH + 0.12, MID_LOW), (X_GAMMA - 0.08, MID_LOW)], c.SELECTION,
             progress=working)
        level = self.mask[k].mean(0) if working else np.zeros(D)
        network(ax, X_GAMMA, MID_LOW + NET_H / 2, GAMMA_W, NET_H, [10, 7, 7, 10], c.SELECTION,
                c.SELECTION_LIGHT, active=working, wave=wave,
                last=level if t > start[2] + 1.0 else None)
        text(ax, X_GAMMA + GAMMA_W / 2, MID_LOW + NET_H / 2 + 0.24, r"selection network $\Gamma$")

        done = ramp(t, start[2] + 0.9, start[2] + 1.5)
        path(ax, [(X_GAMMA + GAMMA_W + 0.08, MID_LOW), (X_MASK - 0.32, MID_LOW)], c.SELECTION,
             progress=ramp(t, start[2] + 0.8, start[2] + 1.1))
        frame(ax, X_MASK, LOW, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        text(ax, X_MASK + WIDTH / 2, LOW - HEIGHT - 0.27, r"mask $m = \Gamma(x′)$",
             color=c.INK if done > 0.5 else c.INACTIVE_LINE)
        if done > 0:
            cells(ax, X_MASK, LOW, self.mask[k], c.MASK_MAP, 0, 1, CELL, alpha=done)
            self._row_ids(ax, X_MASK, LOW, self.order, done)
            self._labels(ax, X_MASK, LOW + 0.15, above, done)

    def _product(self, ax, t, start, k, above):
        px, py = PRODUCT
        up = ramp(t, start[3], start[3] + 0.6)
        across = ramp(t, start[3] + 0.1, start[3] + 0.7)
        path(ax, [(px, LOW + 0.34), (px, py - 0.27)], c.SELECTION, progress=up)
        path(ax, [(X_IN + WIDTH + 0.12, MID_TOP), (px - 0.27, MID_TOP)], progress=across)
        lit = up >= 1
        ax.add_patch(Circle(
            (px, py), 0.2, facecolor="white", edgecolor=c.INK_SECONDARY if lit else c.INACTIVE,
            linewidth=1.1, zorder=6))
        ax.add_patch(Circle((px, py), 0.045, color=c.INK if lit else c.INACTIVE_LINE, zorder=7))

        done = ramp(t, start[3] + 0.9, start[3] + 1.5)
        path(ax, [(px + 0.27, py), (X_MASKED - 0.32, py)],
             progress=ramp(t, start[3] + 0.6, start[3] + 0.95))
        frame(ax, X_MASKED, TOP, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        text(ax, X_MASKED + WIDTH / 2, TOP + 0.46, r"masked batch $m \odot x$",
             color=c.INK if done > 0.5 else c.INACTIVE_LINE)
        if done > 0:
            cells(ax, X_MASKED, TOP, self.mask[k] * self.x, c.SIGNED_MAP, -2.2, 2.2, CELL,
                  alpha=done)
            self._labels(ax, X_MASKED, TOP + 0.15, above, done)
            self._row_ids(ax, X_MASKED, TOP, range(ROWS), done)

    def _task(self, ax, t, start, k):
        working = ramp(t, start[4], start[4] + 0.3)
        wave = (t - start[4] - 0.2) / 0.8 if start[4] < t < start[4] + 1.4 else None
        path(ax, [(X_MASKED + WIDTH + 0.1, MID_TOP), (X_PI - 0.08, MID_TOP)], c.TASK,
             progress=working)
        network(ax, X_PI, MID_TOP + NET_H / 2, PI_W, NET_H, [10, 8, 5, 2], c.TASK, c.TASK_LIGHT,
                active=working, wave=wave, first=self.mask[k].mean(0) if working else None)
        text(ax, X_PI + PI_W / 2, TOP + 0.46, r"task network $\Pi$")

        done = ramp(t, start[4] + 0.8, start[4] + 1.2)
        path(ax, [(X_PI + PI_W + 0.08, MID_TOP), (X_OUT - 0.1, MID_TOP)], c.TASK,
             progress=ramp(t, start[4] + 0.7, start[4] + 0.95))
        for x, values, label in [(X_OUT, self.prediction[k], r"$\hat{y}$"),
                                 (X_OUT + 0.42, self.target, "$y$")]:
            shown = done if x == X_OUT else 1.0
            frame(ax, x, TOP, CELL, HEIGHT, fill=c.EMPTY, color=c.GRID)
            text(ax, x + CELL / 2, TOP + 0.2, label,
                 color=c.INK if shown > 0.5 else c.INACTIVE_LINE)
            if shown > 0:
                cells(ax, x, TOP, values, c.INTENSITY_MAP, 0, 1, CELL, alpha=shown)

    def _losses(self, ax, t, start, k):
        lt, ls = ramp(t, start[5], start[5] + 0.4), ramp(t, start[6], start[6] + 0.5)
        dim = c.INACTIVE_LINE
        x_out = X_OUT + 0.335
        path(ax, [(x_out, TOP - HEIGHT - 0.08), (x_out, LT_Y + 0.24)], c.TASK, progress=lt)
        text(ax, LOSS_X, LT_Y, r"$L_T = \ell\,(\hat{y},\, y)$", ty.TITLE + 0.8,
             c.INK if lt > 0.5 else dim)
        path(ax, [(LOSS_X - 0.92, LT_Y), (X_PI + 0.45, LT_Y),
                  (X_PI + 0.45, MID_TOP - NET_H / 2 - 0.05)], c.TASK, dashed=True,
             progress=ramp(t, start[5] + 0.5, start[5] + 1.1))
        text(ax, X_PI + 0.3, LT_Y, r"update $\Pi$", ty.NOTE, c.INK_SECONDARY, ha="right",
             alpha=ramp(t, start[5] + 0.8, start[5] + 1.1))

        path(ax, [(LOSS_X, LT_Y - 0.24), (LOSS_X, LS_Y + 0.26)], c.SELECTION, progress=ls)
        text(ax, LOSS_X + 0.12, (LT_Y + LS_Y) / 2, rf"$\lambda = {self.factor:g}$", ty.NOTE,
             c.INK_SECONDARY, ha="left", alpha=ls)
        path(ax, [(X_MASK + WIDTH + 0.12, MID_LOW), (LOSS_X - 1.25, MID_LOW)], c.SELECTION,
             progress=ls)
        text(ax, (X_MASK + WIDTH + LOSS_X - 1.2) / 2, MID_LOW + 0.2,
             "$p(m)$, mean of all mask entries", ty.NOTE, c.INK_SECONDARY, alpha=ls)
        text(ax, LOSS_X, LS_Y, r"$L_S = \lambda L_T + p(m)$", ty.TITLE + 0.8,
             c.INK if ls > 0.5 else dim)
        y_low = 2.62
        path(ax, [(LOSS_X, LS_Y - 0.24), (LOSS_X, y_low), (X_GAMMA + GAMMA_W / 2, y_low),
                  (X_GAMMA + GAMMA_W / 2, MID_LOW - NET_H / 2 - 0.05)], c.SELECTION, dashed=True,
             progress=ramp(t, start[6] + 0.6, start[6] + 1.5))
        text(ax, X_MASKED + WIDTH / 2 + 0.6, y_low + 0.19, r"update $\Gamma$", ty.NOTE,
             c.INK_SECONDARY, alpha=ramp(t, start[6] + 0.9, start[6] + 1.2))

    def _epochs(self, ax, t, start, epoch, above, final, static):
        x0, x1, y0, y1 = 1.05, 11.1, 0.5, 1.85
        ax.plot([0.75, UNITS - 0.75], [2.32, 2.32], color=c.GRID, lw=0.8)
        text(ax, 0.75, 2.1, "Mask value of each feature, averaged over every epoch", ty.NOTE,
             c.INK_SECONDARY, ha="left")

        def sx(e):
            return x0 + (np.asarray(e) - 1) / (self.epochs - 1) * (x1 - x0)

        def sy(v):
            return y0 + np.asarray(v) * (y1 - y0)

        ax.plot([x0, x1], [y0, y0], color=c.INK_SECONDARY, lw=0.8)
        for v in (0, 1):
            text(ax, x0 - 0.12, sy(v), str(v), ty.SMALL, c.INK_SECONDARY, ha="right")
        for e in (1, 100, 200, 300, 400):
            text(ax, sx(e), y0 - 0.2, f"epoch {e}" if e == 1 else str(e), ty.SMALL,
                 c.INK_SECONDARY)
        ax.plot([x0, x1], [sy(self.delta)] * 2, color=c.INK_SECONDARY, lw=0.8, ls=(0, (4, 3)))
        text(ax, x0 - 0.12, sy(self.delta), r"$\delta$", ty.NOTE, c.INK_SECONDARY, ha="right")

        e = np.arange(1, epoch + 1)
        for i in np.argsort(self.curves[:, epoch - 1]):
            values = self.curves[i, :epoch]
            color = c.SELECTED if above[i] else c.INACTIVE_LINE
            ax.plot(sx(e), sy(values), color=color, lw=1.6 if above[i] else 0.9,
                    zorder=5 if above[i] else 4)
            ax.plot(sx(epoch), sy(values[-1]), "o", ms=4.2, color=color, mec="white", mew=0.7,
                    zorder=6)
        if final > 0:
            top = [i for i in self.selected if self.curves[i, -1] > 0.8]
            low = [i for i in self.selected if self.curves[i, -1] <= 0.8]
            for group in (top, low):
                text(ax, x1 + 0.15, sy(self.curves[group, -1].mean()),
                     ", ".join(FEATURES[i] for i in group), ty.LABEL, ha="left", alpha=final)

        # The count and the task loss together show that fewer features suffice for the task.
        for x, value, label, unit in [
                (13.55, f"{self.loss_task[epoch - 1]:.2f}", "task loss $L_T$", "epoch mean"),
                (15.25, str(int(above.sum())), "of 10 features", r"above $\delta$")]:
            text(ax, x, 1.5, value, 21, ha="right", fontweight="semibold")
            text(ax, x, 1.0, label, ty.NOTE, c.INK_SECONDARY, ha="right")
            text(ax, x, 0.74, unit, ty.NOTE, c.INK_SECONDARY, ha="right")
        text(ax, 15.25, 0.3, f"epoch {epoch} of {self.epochs}", ty.NOTE, c.INK, ha="right")
        if t > start[7]:
            self._marks(ax, X_MASK, LOW - HEIGHT - 0.03, above)
            self._marks(ax, X_MASKED, TOP - HEIGHT - 0.03, above)
