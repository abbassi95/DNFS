"""One DNFS training step, followed by the mask over all epochs.

All values come from a recorded run (experiments/record_step.py): the matrices are six rows of
one batch, the mask has one row per sample, and the curves are the epoch averages.
"""

import numpy as np
from matplotlib.patches import Circle

from .. import colors as c
from .. import typography as ty
from ..data import FEATURES, load_npz
from ..drawing import UNITS, cells, frame, network, page, path, ramp, text

ROWS, D, CELL = 6, 10, 0.27
WIDTH, HEIGHT = D * CELL, ROWS * CELL
TOP, LOW = 7.55, 4.8                     # upper edge of the matrices of the two rows
X_IN, X_GAMMA, X_MASK, X_MASKED, X_PI, X_OUT = 0.75, 3.95, 6.3, 9.45, 12.6, 14.55
GAMMA_W, PI_W, NET_H = 1.6, 1.45, 1.7
MID_TOP, MID_LOW = TOP - HEIGHT / 2, LOW - HEIGHT / 2
PRODUCT = (X_MASK + WIDTH / 2, MID_TOP)
LOSS_X, LT_Y, LS_Y = 14.3, 5.2, MID_LOW

STAGES = [  # start in seconds, caption
    (0.0, "A batch $x$: rows are samples, columns are features"),
    (1.3, "The rows are shuffled: $x′$ holds the same samples in random order"),
    (3.4, r"The selection network $\Gamma$ turns every shuffled row into a row of the mask"),
    (5.4, "The mask multiplies the original batch, so row 1 meets the mask made from sample 4"),
    (7.9, r"The task network $\Pi$ predicts the target from the masked batch"),
    (9.3, r"The task loss $L_T$ updates $\Pi$"),
    (10.7, r"$L_S$ weighs the new $L_T$ against the mean of the mask, and updates $\Gamma$"),
    (12.5, "Repeated for every batch: the rows of the mask become equal, most columns vanish"),
    (17.3, "Four features stay above $\\delta$: one of each redundant pair, and no noise feature"),
]
END = 20.0
STEPS = [  # start of the step (index of the stage), name, formula, colour
    (1, "shuffle", r"$x′ = \mathrm{shuffle}(x)$", c.INK_SECONDARY),
    (2, "mask", r"$m = \Gamma(x′)$", c.SELECTION),
    (3, "multiply", r"$m \odot x$", c.INK_SECONDARY),
    (4, "predict", r"$\hat{y} = \Pi(m \odot x)$", c.TASK),
    (5, r"update $\Pi$", r"$L_T = \ell\,(\hat{y},\, y)$", c.TASK),
    (6, r"update $\Gamma$", r"$L_S = \lambda L_T + p(m)$", c.SELECTION),
]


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
        self.selected = run["selected"]
        self.delta = float(run["threshold"])
        self.factor = float(run["factor_loss"])
        self.epochs = self.curves.shape[1]

    def epoch(self, time):
        """Epoch shown at ``time``; the first epochs, where most changes happen, run slower."""
        first = STAGES[7][0] + 0.7
        u = np.clip((time - first) / (STAGES[8][0] - first), 0, 1)
        return 1 + int(round((self.epochs - 1) * u ** 2.3))

    def draw(self, time, static=False):
        """Return the figure at ``time``; ``static`` draws the complete diagram instead."""
        t = END - 1.0 if static else time
        start = [s for s, _ in STAGES]
        epoch = self.epoch(t)
        k = epoch - 1
        above = self.curves[:, k] > self.delta
        fig, ax = page()

        stage = max(i for i, s in enumerate(start) if t >= s - 1e-9)
        if static:
            text(ax, 0.75, 8.62, "DNFS: one training step", ty.TITLE + 1.5, ha="left",
                 fontweight="semibold")
            text(ax, UNITS - 0.75, 8.62, "Mask, products and predictions after epoch 400",
                 ty.NOTE, c.INK_SECONDARY, ha="right")
        else:
            fade = ramp(t, start[stage], start[stage] + 0.25) if stage else 1
            text(ax, 0.75, 8.62, STAGES[stage][1], ty.TITLE + 1, ha="left", alpha=fade)

        self._inputs(ax, t, start)
        self._selection(ax, t, start, k, above)
        self._product(ax, t, start, k, above)
        self._task(ax, t, start, k)
        self._losses(ax, t, start)
        self._keys(ax)
        self._strip(ax, t, start, epoch, above)

        if not static:
            veil = ramp(t, END - 0.35, END)
            if veil > 0:
                frame(ax, 0, 9, UNITS, 9, color="none", fill=c.BACKGROUND, zorder=20, alpha=veil)
        return fig

    def _labels(self, ax, x, y, above=None, alpha=1.0):
        """Feature names above a matrix; names of features below the threshold are gray."""
        for i in range(D):
            on = above is None or above[i]
            text(ax, x + (i + 0.5) * CELL, y, FEATURES[i], ty.NOTE if on else ty.SMALL,
                 c.INK if on else c.INACTIVE_LINE, alpha=alpha)

    def _marks(self, ax, x, y, above, alpha=1.0):
        """Amber bars at the columns above the threshold."""
        for i in np.flatnonzero(above):
            frame(ax, x + i * CELL + 0.03, y, CELL - 0.06, 0.07, color="none", fill=c.SELECTED,
                  zorder=5, alpha=alpha)

    def _row_id(self, ax, x, y, number, alpha=1.0, strong=False, color=c.INK):
        text(ax, x - 0.1, y - CELL / 2, str(number + 1), ty.NOTE if strong else ty.SMALL,
             color if strong else c.INK_SECONDARY, ha="right", alpha=alpha,
             fontweight="semibold" if strong else "normal", zorder=11)

    def _outline(self, ax, x, y, color, alpha):
        """Frame around one row of a matrix with its upper left corner at (x, y)."""
        if alpha > 0.01:
            frame(ax, x - 0.02, y + 0.02, WIDTH + 0.04, CELL + 0.04, color=color, lw=1.8,
                  zorder=10, alpha=alpha)

    def _inputs(self, ax, t, start):
        text(ax, X_IN + WIDTH / 2, TOP + 0.5, "batch $x$, 6 of 32 rows")
        self._labels(ax, X_IN, TOP + 0.17)
        cells(ax, X_IN, TOP, self.x, c.SIGNED_MAP, -2.2, 2.2, CELL)
        lit = self._product_row(t, start)
        for r in range(ROWS):
            self._row_id(ax, X_IN, TOP - r * CELL, r, strong=lit == r)
            if lit == r:
                self._outline(ax, X_IN, TOP - r * CELL, c.INK, 1)

        # A copy of the batch moves down as a block, then its rows change places.
        s = start[1]
        down = ramp(t, s + 0.15, s + 0.85)
        frame(ax, X_IN, LOW, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        text(ax, X_IN + WIDTH / 2, LOW - HEIGHT - 0.28, "shuffled batch $x′$",
             color=c.INK if down > 0.5 else c.INACTIVE_LINE)
        if down <= 0:
            return
        reading = self._mask_row(t, start)
        for j, row in enumerate(self.order):
            u = ramp(t, s + 0.95, s + 1.75)
            y0 = TOP + (LOW - TOP) * down - row * CELL
            y = y0 + (row - j) * CELL * u
            x = X_IN + 0.16 * np.sin(np.pi * u) * np.sign(j - row)
            moving = 0 < u < 1
            layer = 9 if down < 1 else 8 + 0.1 * (row - j) if moving else 4
            if moving:  # opaque, so that crossing rows do not mix
                frame(ax, x, y, WIDTH, CELL, color=c.INACTIVE_LINE, fill=c.BACKGROUND, lw=0.8,
                      zorder=layer - 0.05)
            cells(ax, x, y, self.x[row], c.SIGNED_MAP, -2.2, 2.2, CELL, zorder=layer)
            self._row_id(ax, X_IN, y, row, alpha=ramp(t, s + 1.7, s + 1.85))
            if reading == j:
                self._outline(ax, X_IN, y, c.SELECTION, 1)
        arrow = ramp(t, s + 0.85, s + 1.1)
        text(ax, X_IN + WIDTH / 2 + 0.15, (TOP - HEIGHT + LOW) / 2, "shuffle rows", ty.NOTE,
             c.INK_SECONDARY, ha="left", alpha=arrow)
        path(ax, [(X_IN + WIDTH / 2, TOP - HEIGHT - 0.1), (X_IN + WIDTH / 2, LOW + 0.1)],
             progress=arrow)

    @staticmethod
    def _mask_row(t, start):
        """Row that the selection network works on at time ``t``, or None."""
        j = int(np.floor((t - start[2] - 0.35) / 0.2))
        return j if 0 <= j < ROWS else None

    @staticmethod
    def _product_row(t, start):
        """Row that is multiplied at time ``t``, or None; the first row is shown longer."""
        u = t - start[3] - 0.55
        if u < 0:
            return None
        r = 0 if u < 0.6 else 1 + int((u - 0.6) / 0.2)
        return r if r < ROWS else None

    def _selection(self, ax, t, start, k, above):
        s = start[2]
        working = ramp(t, s, s + 0.3)
        reading = self._mask_row(t, start)
        wave = ((t - s - 0.35) % 0.4) / 0.4 if reading is not None else None
        path(ax, [(X_IN + WIDTH + 0.12, MID_LOW), (X_GAMMA - 0.08, MID_LOW)], c.SELECTION,
             progress=working)
        level = self.mask[k].mean(0) if working else np.zeros(D)
        network(ax, X_GAMMA, MID_LOW + NET_H / 2, GAMMA_W, NET_H, [10, 7, 7, 10], c.SELECTION,
                c.SELECTION_LIGHT, active=working, wave=wave,
                last=level if t > s + 0.35 + 0.2 * ROWS else None)
        text(ax, X_GAMMA + GAMMA_W / 2, MID_LOW + NET_H / 2 + 0.25, r"selection network $\Gamma$")

        path(ax, [(X_GAMMA + GAMMA_W + 0.08, MID_LOW), (X_MASK - 0.34, MID_LOW)], c.SELECTION,
             progress=ramp(t, s + 0.25, s + 0.5))
        frame(ax, X_MASK, LOW, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        begun = ramp(t, s + 0.4, s + 0.7)
        text(ax, X_MASK + WIDTH / 2, LOW - HEIGHT - 0.28, r"mask $m = \Gamma(x′)$",
             color=c.INK if begun > 0.5 else c.INACTIVE_LINE)
        if begun <= 0:
            return
        self._labels(ax, X_MASK, LOW + 0.17, above, begun)
        lit = self._product_row(t, start)
        for j, sample in enumerate(self.order):
            done = ramp(t, s + 0.4 + 0.2 * j, s + 0.62 + 0.2 * j)
            if done > 0:
                y = LOW - j * CELL
                cells(ax, X_MASK, y, self.mask[k][j], c.MASK_MAP, 0, 1, CELL, alpha=done)
                self._row_id(ax, X_MASK, y, sample, done, strong=lit == j, color=c.SELECTION_TEXT)
                if reading == j or lit == j:
                    self._outline(ax, X_MASK, y, c.SELECTION, 1)

    def _product(self, ax, t, start, k, above):
        px, py = PRODUCT
        s = start[3]
        path(ax, [(px, LOW + 0.37), (px, py - 0.27)], c.SELECTION, progress=ramp(t, s, s + 0.45))
        path(ax, [(X_IN + WIDTH + 0.12, MID_TOP), (px - 0.27, MID_TOP)],
             progress=ramp(t, s, s + 0.45))
        on = t >= s + 0.45
        ax.add_patch(Circle(
            (px, py), 0.21, facecolor="white", edgecolor=c.INK_SECONDARY if on else c.INACTIVE,
            linewidth=1.2, zorder=6))
        ax.add_patch(Circle((px, py), 0.05, color=c.INK if on else c.INACTIVE_LINE, zorder=7))

        path(ax, [(px + 0.28, py), (X_MASKED - 0.34, py)],
             progress=ramp(t, s + 0.4, s + 0.65))
        frame(ax, X_MASKED, TOP, WIDTH, HEIGHT, fill=c.EMPTY, color=c.GRID)
        begun = ramp(t, s + 0.5, s + 0.8)
        text(ax, X_MASKED + WIDTH / 2, TOP + 0.5, r"masked batch $m \odot x$",
             color=c.INK if begun > 0.5 else c.INACTIVE_LINE)
        if begun <= 0:
            return
        self._labels(ax, X_MASKED, TOP + 0.17, above, begun)
        lit = self._product_row(t, start)
        for r in range(ROWS):
            first = s + 0.7 if r == 0 else s + 1.15 + 0.2 * (r - 1)
            done = ramp(t, first, first + 0.2)
            if done > 0:
                y = TOP - r * CELL
                cells(ax, X_MASKED, y, self.mask[k][r] * self.x[r], c.SIGNED_MAP, -2.2, 2.2, CELL,
                      alpha=done)
                self._row_id(ax, X_MASKED, y, r, done, strong=lit == r)
                if lit == r:
                    self._outline(ax, X_MASKED, y, c.INK, 1)

    def _task(self, ax, t, start, k):
        s = start[4]
        working = ramp(t, s, s + 0.3)
        wave = (t - s - 0.2) / 0.7 if s < t < s + 1.2 else None
        path(ax, [(X_MASKED + WIDTH + 0.1, MID_TOP), (X_PI - 0.08, MID_TOP)], c.TASK,
             progress=working)
        network(ax, X_PI, MID_TOP + NET_H / 2, PI_W, NET_H, [10, 8, 5, 2], c.TASK, c.TASK_LIGHT,
                active=working, wave=wave, first=self.mask[k].mean(0) if working else None)
        text(ax, X_PI + PI_W / 2, TOP + 0.5, r"task network $\Pi$")

        done = ramp(t, s + 0.75, s + 1.1)
        path(ax, [(X_PI + PI_W + 0.08, MID_TOP), (X_OUT - 0.1, MID_TOP)], c.TASK,
             progress=ramp(t, s + 0.6, s + 0.85))
        for x, values, label in [(X_OUT, self.prediction[k], r"$\hat{y}$"),
                                 (X_OUT + 0.43, self.target, "$y$")]:
            shown = done if x == X_OUT else 1.0
            frame(ax, x, TOP, CELL, HEIGHT, fill=c.EMPTY, color=c.GRID)
            text(ax, x + CELL / 2, TOP + 0.21, label, ty.LABEL + 1,
                 color=c.INK if shown > 0.5 else c.INACTIVE_LINE)
            if shown > 0:
                cells(ax, x, TOP, values, c.INTENSITY_MAP, 0, 1, CELL, alpha=shown)

    def _losses(self, ax, t, start):
        s5, s6 = start[5], start[6]
        lt, ls = ramp(t, s5, s5 + 0.35), ramp(t, s6, s6 + 0.5)
        dim = c.INACTIVE_LINE
        x_out = X_OUT + 0.35
        path(ax, [(x_out, TOP - HEIGHT - 0.08), (x_out, LT_Y + 0.25)], c.TASK, progress=lt)
        text(ax, LOSS_X, LT_Y, r"$L_T = \ell\,(\hat{y},\, y)$", ty.TITLE + 1,
             c.INK if lt > 0.5 else dim)
        corner = X_PI + 0.35
        path(ax, [(LOSS_X - 0.98, LT_Y), (corner, LT_Y),
                  (corner, MID_TOP - NET_H / 2 - 0.05)], c.TASK, dashed=True,
             progress=ramp(t, s5 + 0.4, s5 + 1.0))
        text(ax, corner + 0.12, (LT_Y + MID_TOP - NET_H / 2) / 2, r"update $\Pi$", ty.NOTE,
             c.INK_SECONDARY, ha="left", alpha=ramp(t, s5 + 0.7, s5 + 1.0))

        path(ax, [(LOSS_X, LT_Y - 0.25), (LOSS_X, LS_Y + 0.27)], c.SELECTION, progress=ls)
        text(ax, LOSS_X + 0.12, (LT_Y + LS_Y) / 2, rf"$\lambda = {self.factor:g}$", ty.NOTE,
             c.INK_SECONDARY, ha="left", alpha=ls)
        path(ax, [(X_MASK + WIDTH + 0.12, MID_LOW), (LOSS_X - 1.3, MID_LOW)], c.SELECTION,
             progress=ls)
        text(ax, (X_MASK + WIDTH + LOSS_X - 1.2) / 2, MID_LOW + 0.2,
             "$p(m)$, mean of all mask entries", ty.NOTE, c.INK_SECONDARY, alpha=ls)
        text(ax, LOSS_X, LS_Y, r"$L_S = \lambda L_T + p(m)$", ty.TITLE + 1,
             c.INK if ls > 0.5 else dim)
        y_low = 2.62
        path(ax, [(LOSS_X, LS_Y - 0.25), (LOSS_X, y_low), (X_GAMMA + GAMMA_W / 2, y_low),
                  (X_GAMMA + GAMMA_W / 2, MID_LOW - NET_H / 2 - 0.05)], c.SELECTION, dashed=True,
             progress=ramp(t, s6 + 0.55, s6 + 1.5))
        text(ax, X_MASKED + WIDTH / 2 + 0.5, y_low + 0.2, r"update $\Gamma$", ty.NOTE,
             c.INK_SECONDARY, alpha=ramp(t, s6 + 0.8, s6 + 1.1))

    def _keys(self, ax):
        """Colour scales of the matrices, in the free space below the masked batch."""
        side, n = 0.17, 7
        for k, (cmap, low, high, name) in enumerate([
                (c.SIGNED_MAP, "\N{MINUS SIGN}2", "2", "inputs, standardised"),
                (c.MASK_MAP, "0", "1", "mask values"),
                (c.INTENSITY_MAP, "0", "1", r"$\hat{y}$ and $y$, class 1")]):
            x, y = X_MASKED - 0.05, 5.58 - 0.3 * k
            cells(ax, x, y, np.linspace(0, 1, n), cmap, 0, 1, side, gap=0)
            text(ax, x - 0.08, y - side / 2, low, ty.SMALL, c.INK_SECONDARY, ha="right")
            text(ax, x + n * side + 0.08, y - side / 2, high, ty.SMALL, c.INK_SECONDARY,
                 ha="left")
            text(ax, x + n * side + 0.33, y - side / 2, name, ty.SMALL, c.INK_SECONDARY,
                 ha="left")

    def _strip(self, ax, t, start, epoch, above):
        """Lower part: the steps of the algorithm, later the mask over the epochs."""
        ax.plot([0.75, UNITS - 0.75], [2.36, 2.36], color=c.GRID, lw=0.8)
        change = start[7]
        if t < change + 0.35:
            self._steps(ax, t, start)
            veil = ramp(t, change, change + 0.35)
        else:
            self._epochs(ax, t, start, epoch, above)
            veil = 1 - ramp(t, change + 0.35, change + 0.7)
        if veil > 0:
            frame(ax, 0, 2.32, UNITS, 2.32, color="none", fill=c.BACKGROUND, zorder=15, alpha=veil)
        if t > change:
            shown = ramp(t, change, change + 0.35)
            self._marks(ax, X_MASK, LOW - HEIGHT - 0.03, above, shown)
            self._marks(ax, X_MASKED, TOP - HEIGHT - 0.03, above, shown)

    def _steps(self, ax, t, start):
        """The six steps for one batch with their formulas; the current one is coloured."""
        text(ax, 0.75, 2.08, "One training step (Algorithm 1)", ty.NOTE, c.INK_SECONDARY, ha="left")
        width = (UNITS - 1.5) / len(STEPS)
        for k, (stage, name, formula, color) in enumerate(STEPS):
            x = 0.75 + k * width
            on = ramp(t, start[stage], start[stage] + 0.25)
            current = on > 0 and t < start[stage + 1]
            shade = c.SELECTION_TEXT if color == c.SELECTION else color
            ax.plot([x, x + width - 0.2], [1.62] * 2, lw=3, solid_capstyle="butt",
                    color=c.blend(color, 0.35) if on else c.GRID, zorder=3)
            if on:
                end = min(1.0, (t - start[stage]) / (start[stage + 1] - start[stage]))
                ax.plot([x, x + (width - 0.2) * end], [1.62] * 2, lw=3, solid_capstyle="butt",
                        color=color if current else c.blend(color, 0.55), zorder=4)
            ink = c.INK if current else c.INK_SECONDARY if on else c.INACTIVE_LINE
            text(ax, x, 1.24, f"{k + 1}", ty.LABEL, shade if current else ink, ha="left",
                 fontweight="semibold")
            text(ax, x + 0.24, 1.24, name, ty.LABEL, ink, ha="left",
                 fontweight="semibold" if current else "normal")
            text(ax, x, 0.72, formula, ty.LABEL + 1, ink, ha="left")

    def _epochs(self, ax, t, start, epoch, above):
        x0, x1, y0, y1 = 1.05, 10.3, 0.5, 1.8
        final = ramp(t, start[8], start[8] + 0.5)
        text(ax, 0.75, 2.12, "Mask value of each feature, averaged over every epoch", ty.NOTE,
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
            ax.plot(sx(e), sy(values), color=color, lw=1.7 if above[i] else 0.9,
                    zorder=5 if above[i] else 4)
            ax.plot(sx(epoch), sy(values[-1]), "o", ms=4.2, color=color, mec="white", mew=0.7,
                    zorder=6)
        if final > 0:
            top = [i for i in self.selected if self.curves[i, -1] > 0.8]
            low = [i for i in self.selected if self.curves[i, -1] <= 0.8]
            for group in (top, low):
                text(ax, x1 + 0.15, sy(self.curves[group, -1].mean()),
                     ", ".join(FEATURES[i] for i in group), ty.LABEL + 0.5, ha="left", alpha=final)

        # The count and the task loss together show that fewer features suffice for the task.
        loss = self.loss_task[epoch - 1]
        for x, value, label in [
                (13.15, f"{loss:.4f}" if loss < 0.01 else f"{loss:.2f}", "task loss $L_T$"),
                (UNITS - 0.75, str(int(above.sum())), r"features above $\delta$")]:
            text(ax, x, 1.5, value, 18, ha="right", fontweight="semibold")
            text(ax, x, 1.02, label, ty.NOTE, c.INK_SECONDARY, ha="right")
        text(ax, UNITS - 0.75, 0.42, f"epoch {epoch} of {self.epochs}", ty.LABEL, c.INK, ha="right")
