# -*- coding: utf-8 -*-
"""histogram — single-panel histogram template for feature-level QC metrics.

Why this module exists
----------------------
``drawing_yh`` had no reusable histogram template: QC figures kept calling
``ax.hist`` by hand (font sizes, bins, reference lines and panel notes were
re-coded every time). This template centralises that:

* 8 pt everywhere via the package rcParams (no ``labelsize=`` overrides);
* ``vline`` reference line + optional legend entry (e.g. QC CV = 30 %);
* in-panel note (e.g. "n features = 1,783") with the checklist's black ink;
* one function for a single axes and one for a grid of panels, so callers
  never re-implement the histogram body.

Public helpers
--------------
hist_panel(values, *, bins=40, ...)
    Draw one histogram into a new figure or an existing axes. Returns ``(fig, ax)``.
hist_grid(panels, *, ncols=2, ...)
    Draw several histograms on one figure with shared styling; ``panels`` is a
    list of dicts (``values`` + any ``hist_panel`` keyword). Returns ``(fig, axes)``.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import matplotlib.pyplot as plt

from drawing_yh import DEFAULT_FONT_SIZE as FS
from drawing_yh.palettes import OKABE_ITO


def hist_panel(
    values,
    *,
    bins: int | Sequence = 40,
    ax=None,
    figsize: tuple[float, float] | None = None,
    color: str | None = None,
    alpha: float = 1.0,
    edgecolor: str = "none",
    linewidth: float = 0.0,
    density: bool = False,
    xlabel: str = "",
    ylabel: str = "# features",
    title: str = "",
    vline: float | None = None,
    vline_label: str | None = None,
    vline_color: str = "#C0392B",
    vline_ls: str = "--",
    vline_lw: float = 1.0,
    panel_note: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    log_y: bool = False,
    empty_text: str = "no data",
    legend: bool | None = None,
) -> tuple:
    """Histogram of one numeric vector.

    Parameters
    ----------
    values : array-like
        Observations; ``NaN`` values are dropped.
    bins : int or sequence
        Passed to ``ax.hist``.
    ax : matplotlib Axes, optional
        Draw into an existing axes (grid mode); the figure is ``ax.figure``.
    figsize : (w, h), optional
        Only used when ``ax is None``; default ``(3.4, 2.6)``.
    color : hex, optional
        Bar fill (default grey-blue ``#4C72B0``).
    density, edgecolor, linewidth, alpha :
        Passed to ``ax.hist``.
    xlabel, ylabel, title : str
        Axis labels / axes title (8 pt via rcParams).
    vline : float, optional
        Vertical dashed reference line (e.g. a QC threshold).
    vline_label : str, optional
        Legend label for ``vline``; no legend entry when omitted.
    panel_note : str, optional
        In-panel note, drawn top-right in black 8 pt.
    xlim, ylim : (lo, hi), optional
        Explicit limits.
    log_y : bool
        Log-scale the count axis (e.g. long-tailed feature counts).
    empty_text : str
        Text shown when ``values`` has no finite observations.
    legend : bool, optional
        Show a legend (default: only when ``vline_label`` is given).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    col = color or OKABE_ITO[0]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (3.4, 2.6))
        fig.subplots_adjust(left=0.15, right=0.985, top=0.90, bottom=0.21)
    else:
        fig = ax.figure

    if v.size == 0:
        ax.text(0.5, 0.5, empty_text, ha="center", va="center", transform=ax.transAxes)
    else:
        ax.hist(v, bins=bins, color=col, alpha=alpha, edgecolor=edgecolor,
                linewidth=linewidth, density=density, zorder=3)

    if vline is not None:
        ax.axvline(vline, color=vline_color, ls=vline_ls, lw=vline_lw, zorder=4,
                   label=vline_label or None)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if log_y:
        ax.set_yscale("log")

    ax.tick_params(labelsize=FS)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    if panel_note:
        ax.text(0.98, 0.99, panel_note, transform=ax.transAxes,
                ha="right", va="top", color="#000000", fontsize=FS)

    show_legend = vline_label is not None if legend is None else legend
    if show_legend:
        ax.legend(frameon=False, loc="upper right",
                  bbox_to_anchor=(0.98, 0.90), fontsize=FS, handlelength=1.0)

    return fig, ax


def hist_grid(
    panels: Sequence[Mapping],
    *,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    title: str = "",
    share_y: bool = False,
    subplots_kw: Mapping | None = None,
) -> tuple:
    """Several histograms on one figure with shared styling.

    Parameters
    ----------
    panels : sequence of dict
        One dict per panel; each needs ``values`` and may pass any
        ``hist_panel`` keyword (``bins``, ``title``, ``xlabel``, ``vline`` ...).
    ncols : int
        Number of columns; rows are derived from ``len(panels)``.
    figsize : (w, h), optional
        Default ``(3.6 * ncols, 2.6 * nrows)`` — width driven by the column count.
    title : str
        Figure-level title (drawn top-left, 8 pt).
    share_y : bool
        Share the count axis across panels.
    subplots_kw : dict, optional
        Extra ``plt.subplots`` keywords (e.g. ``gridspec_kw``).
    """
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (3.6 * ncols, 2.6 * nrows)
    kw = dict(sharey=share_y)
    kw.update(dict(subplots_kw or {}))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19,
                        top=0.86 if title else 0.90,
                        wspace=0.28, hspace=0.55)

    for k, spec in enumerate(panels):
        r, c = divmod(k, ncols)
        spec = dict(spec)
        values = spec.pop("values")
        hist_panel(values, ax=axes[r, c], **spec)
    for k in range(n, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r, c].set_visible(False)

    if title:
        fig.suptitle(title, x=0.02, ha="left", y=0.985, fontsize=FS)
        fig.subplots_adjust(top=0.88)
    return fig, axes


__all__ = ["hist_panel", "hist_grid"]
