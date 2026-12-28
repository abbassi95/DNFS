"""Drawing primitives of the animated scenes, in the coordinates of one full-page axes."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection, PolyCollection
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from . import colors as c
from . import typography as ty

UNITS = 16  # width of the page in drawing units


def ease(value):
    """Smooth step from 0 to 1 with zero slope at both ends."""
    u = float(np.clip(value, 0, 1))
    return u * u * (3 - 2 * u)


def ramp(time, start, end):
    """Eased progress of an event that runs from ``start`` to ``end`` seconds."""
    return ease((time - start) / (end - start))


def page(height_units=9.0):
    """Return a figure and axes of 16 x ``height_units`` drawing units without decoration."""
    fig = plt.figure(figsize=(ty.WIDTH, ty.WIDTH * height_units / UNITS))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, UNITS)
    ax.set_ylim(0, height_units)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, string, size=ty.LABEL, color=c.INK, ha="center", va="center", alpha=1.0,
         **kwargs):
    """Write text; nothing is drawn for alpha 0."""
    if alpha <= 0.01:
        return None
    return ax.text(x, y, string, fontsize=size, color=color, ha=ha, va=va, alpha=alpha,
                   zorder=kwargs.pop("zorder", 8), **kwargs)


def cells(ax, x, y, values, cmap, vmin, vmax, cell, alpha=1.0, zorder=3, gap=0.08):
    """Draw a matrix with its top left corner at (x, y), one square per entry."""
    values = np.atleast_2d(values)
    norm = np.clip((values - vmin) / (vmax - vmin), 0, 1)
    pad = gap * cell / 2
    rows, columns = np.indices(values.shape)
    left = x + columns.ravel() * cell + pad
    top = y - rows.ravel() * cell - pad
    side = cell - 2 * pad
    corners = np.array([[0, 0], [side, 0], [side, -side], [0, -side]])
    squares = np.stack([left, top], axis=1)[:, None, :] + corners
    ax.add_collection(PolyCollection(squares, facecolors=cmap(norm.ravel()), edgecolors=c.GRID,
                                     linewidths=0.4, alpha=alpha, zorder=zorder))


def frame(ax, x, y, width, height, color=c.INACTIVE, lw=0.8, fill="none", zorder=2, alpha=1.0,
          radius=0.0):
    """Draw a rectangle with its top left corner at (x, y)."""
    if radius:
        ax.add_patch(FancyBboxPatch((x, y - height), width, height,
                                    boxstyle=f"round,pad=0,rounding_size={radius}",
                                    facecolor=fill, edgecolor=color, linewidth=lw,
                                    zorder=zorder, alpha=alpha))
    else:
        ax.add_patch(Rectangle((x, y - height), width, height, facecolor=fill, edgecolor=color,
                               linewidth=lw, zorder=zorder, alpha=alpha))


def path(ax, points, color=c.INACTIVE_LINE, lw=1.3, progress=1.0, dashed=False, head=0.15,
         zorder=6, alpha=1.0):
    """Draw a polyline with an arrow head; ``progress`` below 1 draws only its first part."""
    if progress <= 1e-6 or alpha <= 0.01:
        return
    points = np.asarray(points, dtype=float)
    steps = np.diff(points, axis=0)
    lengths = np.hypot(*steps.T)
    remaining = progress * lengths.sum()
    drawn = [points[0]]
    direction = steps[0] / lengths[0]
    for step, length in zip(steps, lengths):
        if remaining <= 1e-9:
            break
        direction = step / length
        drawn.append(drawn[-1] + direction * min(length, remaining))
        remaining -= length
    drawn = np.array(drawn)
    tip = drawn[-1].copy()
    head = min(head, progress * lengths.sum())  # no head longer than the line drawn so far
    if np.hypot(*(drawn[-1] - drawn[-2])) > head:
        drawn[-1] = tip - 0.8 * head * direction
    ax.plot(*drawn.T, color=color, lw=lw, zorder=zorder, alpha=alpha, solid_capstyle="butt",
            solid_joinstyle="round", dash_capstyle="butt",
            linestyle=(0, (3.2, 2.0)) if dashed else "-")
    normal = np.array([-direction[1], direction[0]])
    ax.add_patch(Polygon([tip, tip - head * direction + 0.45 * head * normal,
                          tip - head * direction - 0.45 * head * normal],
                         closed=True, facecolor=color, edgecolor="none", zorder=zorder,
                         alpha=alpha))


def network(ax, x, y, width, height, sizes, color, light, active=1.0, wave=None,
            first=None, last=None, zorder=3):
    """Draw a multilayer perceptron in a box with its top left corner at (x, y).

    ``active`` fades the network between idle (0) and working (1). ``wave`` between 0 and 1
    is the position of a signal passing from the first to the last layer. ``first`` and
    ``last`` are values between 0 and 1 that shade the input and output nodes.
    """
    frame(ax, x, y, width, height, color=c.blend(color, 0.25 + 0.45 * active), lw=1.0,
          fill=light, radius=0.14, zorder=zorder - 1)
    xs = np.linspace(x + 0.24, x + width - 0.24, len(sizes))
    usable = height - 0.44
    spacing = usable / (max(sizes) - 1)
    nodes = [[(cx, y - height / 2 + (n - 1) / 2 * spacing - j * spacing) for j in range(n)]
             for cx, n in zip(xs, sizes)]
    for layer, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        glow = 0.0
        if wave is not None:
            glow = np.exp(-((wave * (len(sizes) - 1) - layer - 0.5) / 0.55) ** 2)
        weights = np.ones(len(a)) if layer or first is None else np.asarray(first)
        segments = [(p, q) for p in a for q in b]
        shades = [c.blend(color, (0.10 + 0.10 * active + 0.45 * glow) * (0.15 + 0.85 * w), light)
                  for w in weights for _ in b]
        ax.add_collection(LineCollection(segments, colors=shades, linewidths=0.45 + 0.35 * glow,
                                         zorder=zorder))
    radius = min(0.075, 0.42 * spacing)
    for layer, column in enumerate(nodes):
        glow = 0.0 if wave is None else np.exp(-((wave * (len(sizes) - 1) - layer) / 0.5) ** 2)
        shade = np.ones(len(column))
        if layer == 0 and first is not None:
            shade = np.asarray(first)
        if layer == len(nodes) - 1 and last is not None:
            shade = np.asarray(last)
        strength = (0.45 + 0.35 * active + 0.2 * glow) * (0.12 + 0.88 * shade)
        size = 2 * radius * (1 + 0.25 * glow)
        ax.add_collection(EllipseCollection(
            [size], [size], [0], units="xy", offsets=column, offset_transform=ax.transData,
            facecolors=[c.blend(color, s) for s in strength], edgecolors="white",
            linewidths=0.6, zorder=zorder + 1))


def picture(ax, x, y, side, values, cmap=None, vmin=0.0, vmax=1.0, zorder=3, border=True):
    """Draw a square image, values or RGB colours, with its top left corner at (x, y)."""
    limits = ax.get_xlim(), ax.get_ylim()
    big = np.asarray(values, float).repeat(16, axis=0).repeat(16, axis=1)
    ax.imshow(big, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
              extent=(x, x + side, y - side, y), zorder=zorder, aspect="equal")
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    if border:
        frame(ax, x, y, side, side, color=c.INACTIVE, lw=0.8, zorder=zorder + 0.5)
