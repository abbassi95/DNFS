"""Check of a drawn figure for clipped and overlapping text."""

from itertools import combinations

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text


def problems(fig, tolerance=1.0):
    """Return a list of texts that leave the canvas or overlap, as strings.

    ``tolerance`` is in points. Boxes of rotated text and the empty border of a text box count as
    text, so the check is slightly stricter than the eye.
    """
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    margin = tolerance * fig.dpi / 72
    boxes = []
    for item in fig.findobj(Text):
        if item.get_text().strip() and item.get_visible() and (item.get_alpha() or 1) > 0.5:
            box = item.get_window_extent(renderer)
            if box.width and _drawn(item):
                boxes.append((item.get_text().replace("\n", " / "), box))
    found = []
    for name, box in boxes:
        if (box.x0 < -margin or box.y0 < -margin or box.x1 > fig.bbox.x1 + margin
                or box.y1 > fig.bbox.y1 + margin):
            found.append(f"outside the canvas: {name}")
    for (a, box), (b, other) in combinations(boxes, 2):
        width = min(box.x1, other.x1) - max(box.x0, other.x0)
        height = min(box.y1, other.y1) - max(box.y0, other.y0)
        if width > margin and height > 2 * margin:
            found.append(f"overlap: {a} | {b}")
    return found


def _drawn(item):
    """Tick labels exist for all ticks, but only those inside the limits are drawn."""
    axes = item.axes
    if axes is None or item in axes.texts:
        return True
    if not axes.axison:
        return False
    for axis, limits, k in [(axes.xaxis, axes.get_xlim(), 0), (axes.yaxis, axes.get_ylim(), 1)]:
        if item in axis.get_ticklabels(which="both"):
            return min(limits) - 1e-9 <= item.get_position()[k] <= max(limits) + 1e-9
    return True
