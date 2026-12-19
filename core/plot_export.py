"""Saves an analysis plot (core.analyses.base.Plot) as a PNG with matplotlib, in the style of the old notebooks"""

import re

import numpy as np
from matplotlib.figure import Figure

from core.log_reader import thin

MAX_POINTS = 20000  # longer lines are thinned (keeping each stretch's min and max) so saving stays quick


def _rgb(color):
    return None if color is None else tuple(c / 255 for c in color)


def _thinned(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) > MAX_POINTS and np.all(np.diff(x) >= 0):
        x, v = thin(x, y[:, None], x[0], x[-1], MAX_POINTS)
        return x, v[:, 0]
    return x, y


def file_name(title):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", title).strip("_")[:120] + ".png"


def save_png(plot, path, extra_series=(), dpi=100):
    """extra_series: [Series] drawn too, like points kept from earlier runs"""
    fig = Figure(figsize=(12, 8))
    ax = fig.add_subplot()
    ax2 = ax.twinx() if any(s.right_axis for s in plot.series) else None
    for s in list(plot.series) + list(extra_series):
        axis = ax2 if s.right_axis and ax2 is not None else ax
        color = _rgb(s.color)
        if s.style == "vline":
            for i, x in enumerate(np.atleast_1d(s.x)):
                axis.axvline(x, color=color or "gray", linestyle=":", linewidth=1, label=s.label if i == 0 else None)
        elif s.style == "scatter":
            axis.scatter(s.x, s.y, color=color, label=s.label)
        elif s.style == "shade":
            x, y = np.asarray(s.x, dtype=float), np.asarray(s.y, dtype=float)
            axis.fill_between(x, s.y2, y, color=color, alpha=0.6, label=s.label)
        else:
            x, y = _thinned(s.x, s.y)
            axis.plot(x, y, color=color, linestyle={"dashed": "--", "dotted": ":"}.get(s.style, "-"), linewidth=1.5, label=s.label)
    fig.suptitle(plot.title, fontsize=14)
    ax.set_xlabel(plot.xlabel, labelpad=12)
    ax.set_ylabel(plot.ylabel, labelpad=12)
    ax.grid(True, alpha=0.4)
    if ax2 is not None:
        ax2.set_ylabel(plot.y2label, labelpad=12)
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    if handles:
        ax.legend(handles, labels, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
