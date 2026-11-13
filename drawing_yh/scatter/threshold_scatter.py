# -*- coding: utf-8 -*-
"""threshold_scatter — continuous x/y scatter with threshold guides + highlight mask.

Typical use
-----------
* effect size (log2FC) versus a multivariate importance score (PLS-DA VIP)
* any two continuous scores where a *rule* (threshold lines / quadrant mask)
  decides which points are highlighted.

``volcano_plot.volcano`` stays the template for the special case
``x = log2FC, y = -log10 p`` (it also handles label placement and the
up/down colour legend). Use this template whenever the y axis is **not** a
transformed p value; before it existed those panels were hand-written in every
project.

Public helpers
--------------
threshold_scatter(x, y, *, highlight=None, ...)
    Draw the scatter, optional dashed threshold lines and a legend; returns
    ``(fig, ax)``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from drawing_yh import DEFAULT_FONT_SIZE as FS
from drawing_yh.palettes import OKABE_ITO


def threshold_scatter(
    x,
    y,
    *,
    highlight=None,
    ax=None,
    figsize: tuple[float, float] | None = None,
    base_color: str = "#BDBDBD",
    base_size: float = 4.0,
    base_alpha: float = 0.55,
    highlight_color: str = "#C0392B",
    highlight_size: float = 6.0,
    highlight_alpha: float = 0.85,
    edgecolor: str = "none",
    linewidth: float = 0.0,
    vlines: Sequence[float] | None = None,
    hlines: Sequence[float] | None = None,
    line_color: str = "#666666",
    line_style: str = "--",
    line_width: float = 0.6,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool = True,
    legend_labels: tuple[str, str] = ("not significant", "highlighted"),
    legend_outside: bool = True,
    grid: bool = False,
    spine_off: bool = True,
) -> tuple:
    """Scatter of two continuous variables with a highlight mask.

    Parameters
    ----------
    x, y : array-like
        Point coordinates (e.g. ``log2FC`` and ``VIP``); NaNs are dropped.
    highlight : array-like of bool, optional
        Mask of points drawn with ``highlight_color`` (e.g. FDR<0.05 & |FC|>=1.2).
    ax, figsize :
        Draw into an existing axes, or create one (default ``(3.6, 3.0)``).
    base_color / base_size / base_alpha, highlight_color / highlight_size / highlight_alpha :
        Styling of the non-highlighted and highlighted points.
    edgecolor, linewidth :
        Marker edge (default: no edge, so dense clouds stay light).
    vlines, hlines : sequence of float, optional
        Dashed threshold guides (e.g. ``vlines=[0]``, ``hlines=[1.0]`` for VIP = 1).
    line_color, line_style, line_width :
        Threshold guide styling.
    xlabel, ylabel, title : str
        Axis labels / axes title (8 pt via rcParams).
    xlim, ylim : (lo, hi), optional
        Explicit limits (otherwise matplotlib's automatic margins).
    legend : bool
        Legend outside below the axes by default (``frameon=False``).
    legend_labels : (str, str)
        Text for the two legend entries (non-highlighted, highlighted).
    grid : bool
        Light horizontal + vertical grid.
    spine_off : bool
        Hide the top / right spines (package default).

    Returns
    -------
    fig : Figure
    ax : Axes
    """
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    keep = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[keep], yv[keep]
    if highlight is None:
        hi = np.zeros(xv.size, dtype=bool)
    else:
        hi = np.asarray(highlight, dtype=bool)[keep]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (3.6, 3.0))
        if legend:
            fig.subplots_adjust(left=0.17, right=0.975, top=0.90, bottom=0.28)
    else:
        fig = ax.figure

    lo = ~hi
    if lo.any():
        ax.scatter(xv[lo], yv[lo], s=base_size, c=base_color, alpha=base_alpha,
                   edgecolors=edgecolor, linewidths=linewidth, zorder=2)
    if hi.any():
        ax.scatter(xv[hi], yv[hi], s=highlight_size, c=highlight_color,
                   alpha=highlight_alpha, edgecolors=edgecolor,
                   linewidths=linewidth, zorder=3)

    for v in (vlines or []):
        ax.axvline(v, color=line_color, lw=line_width, ls=line_style, zorder=1)
    for h in (hlines or []):
        ax.axhline(h, color=line_color, lw=line_width, ls=line_style, zorder=1)

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    if grid:
        ax.grid(color="#E6E6E6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    if spine_off:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS)

    if legend:
        handles = [
            Line2D([0], [0], marker="o", ls="", mfc=base_color, mec="none",
                   ms=np.sqrt(base_size), label=legend_labels[0]),
            Line2D([0], [0], marker="o", ls="", mfc=highlight_color, mec="none",
                   ms=np.sqrt(highlight_size), label=legend_labels[1]),
        ]
        if legend_outside:
            ax.legend(handles=handles, loc="upper center",
                      bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False,
                      fontsize=FS, handletextpad=0.4, columnspacing=1.0)
        else:
            ax.legend(handles=handles, frameon=False, fontsize=FS)

    return fig, ax


__all__ = ["threshold_scatter"]
