# SOURCE: original
"""Two-tissue volcano pair stacked on ONE shared horizontal effect axis.

Approved compact manuscript-panel template (Retina Aging bulk retina + choroid,
user-approved 2026-12-24). It wraps :func:`volcano_with_gene_rails` twice and
packages the layout decisions that made the approved mini figure readable:

* two rows on one figure; same x limits/scale on both, only bottom row draws
  the shared x tick labels and x title; independent y limits/ticks;
* small black regular-weight 8 pt tissue headings above each row's upper-left;
* exact tissue-by-direction colours passed per panel for points, rail chips and
  dashed leaders; grey sub-threshold points;
* each side lists ``top_per_direction`` significant, annotated genes; the
  default miniature uses five per side ranked by |effect| x -log10(FDR);
* solid light-grey horizontal gridlines tied to y ticks are disabled. Only the
  dashed statistical thresholds (horizontal p/FDR and vertical +/- effect)
  remain;
* the template's in-plot numerical threshold annotations are removed so they
  cannot cover points in a tiny multi-row panel; record thresholds in caption;
* spacing safeguards for compact panels: raise the lowest chip/name slot above
  the horizontal FDR dashed guide (``rail_bottom_pad_frac``) and leave daylight
  between a square chip and its gene name (``label_gap_frac``). These are
  optional pass-through parameters on ``volcano_with_gene_rails`` whose own
  defaults remain unchanged;
* fixed rail geometry uses the largest |effect| actually plotted in EITHER
  panel, so rail columns line up vertically across rows.

This wrapper returns the raw figure and per-panel plotted tables. Callers are
responsible for project-specific plotted-data CSV, description, export via
``drawing_yh.save_fig`` and any stricter clearance audits (for example text
bbox vs the FDR dashed stroke or chip stroke vs gene name).

Simple use
----------
>>> panels = [
...     dict(name="Tissue A", df=df_a, x="log2FC", y="padj", label_col="gene",
...          up_color="#B2182B", down_color="#1D4E9A"),
...     dict(name="Tissue B", df=df_b, x="log2FC", y="padj", label_col="gene",
...          up_color="#D48800", down_color="#009E73"),
... ]
>>> fig, axes, plotted = volcano_tissues_shared_x(panels)
>>> save_fig(fig, "tissue_volcano_pair.pdf", also=(".png", ".svg"))
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from .volcano_rails import _to_neglog10, volcano_with_gene_rails

__all__ = ["volcano_tissues_shared_x"]


def _plotted_effect_max(df: pd.DataFrame, x: str, y: str) -> float:
    """Largest |effect| among rows the low-level template will actually plot."""
    xv = pd.to_numeric(df[x], errors="coerce").to_numpy(dtype=float)
    yv = pd.to_numeric(df[y], errors="coerce").to_numpy(dtype=float)
    neglog = _to_neglog10(yv)
    valid = np.isfinite(xv) & np.isfinite(neglog)
    if not valid.any():
        raise ValueError(f"No finite rows in x={x!r}, y={y!r}")
    return float(np.max(np.abs(xv[valid])))


def volcano_tissues_shared_x(
    panels: Sequence[dict],
    *,
    figsize: tuple = (3.60, 2.40),
    p_cutoff: float = 0.05,
    fc_cutoff: float = 0.5,
    top_per_direction: int = 5,
    rank_by: str = "combined",
    xlabel: str = "Old vs Young log2FC",
    ylabel: str = "\u2212log10(FDR)",
    weak_color: str = "#BDBDBD",
    xlim_pad: float = 1.95,
    height_pad: float = 1.08,
    rail_bottom_pad_frac: float = 0.10,
    label_gap_frac: float = 0.060,
    left: float = 0.11,
    right: float = 0.992,
    top: float = 0.979167,
    bottom: float = 0.183333,
    hspace: float = 0.14,
    title_pad: float = 1.0,
    xticks: Optional[Sequence[float]] = None,
    yticks: Optional[Sequence[Sequence[float]]] = None,
) -> tuple:
    """Draw exactly two tissue volcano panels stacked vertically, sharing x.

    Parameters
    ----------
    panels : sequence of two dicts
        Each supplies ``name`` (row heading), ``df`` (one gene per row),
        ``x``, ``y``, ``label_col``, ``up_color`` and ``down_color``. Optional
        per-panel low-level keyword overrides: ``rank_by``, ``label_wrap``,
        ``chip_size_pt2``, ``leader_lw``, ``threshold_lw``.
        ``y`` follows ``volcano_with_gene_rails``: raw P/FDR or already
        -log10-transformed values. Positive x is right/up; negative is left/down.
    figsize : (width, height) in inches
        Default 3.60 x 2.40 is the approved compact panel (PNG ink trim about
        1078 x 723 px at 300 dpi). Text stays 8 pt regular; enlarge the canvas
        rather than shrinking labels if different data need more room.
    top_per_direction, rank_by
        Gene-rail selection; default five significant annotated names per side,
        ranked by |effect| x -log10(FDR).
    xlim_pad, height_pad
        Common x limits = +/- max(|effect| plotted in either panel) * xlim_pad.
        y limits = per-panel 0 .. max(-log10 P/FDR) * height_pad.
    rail_bottom_pad_frac
        Bottom rail vertical padding as a fraction of each panel's max y.
        Default 0.10 keeps the lowest name/chips clear above horizontal guide.
    label_gap_frac
        Horizontal chip-to-name spacing as a fraction of common max |effect|.
        Default 0.060 gives visible daylight for 8 pt names in the mini panel.
    left, right, top, bottom, hspace, title_pad
        Figure geometry. The defaults are tuned for the two-row mini panel;
        the final saved PNG is ink-trimmed by ``save_fig``.
    xticks, yticks
        Optional explicit round-number ticks. ``xticks`` applies once to the
        shared bottom x-axis. ``yticks=(row0_ticks, row1_ticks)`` sets each
        independent y axis. Leave ``None`` for Matplotlib automatic ticks.

    Returns
    -------
    (fig, axes, plotted_by_name) : (Figure, ndarray[Axes], dict[str, DataFrame])
        ``plotted_by_name`` holds the actual rendered per-gene table for each
        row, in the same column format returned by ``volcano_with_gene_rails``.
    """
    if len(panels) != 2:
        raise ValueError("volcano_tissues_shared_x expects exactly two panel dicts")
    required = ("name", "df", "x", "y", "label_col", "up_color", "down_color")
    for i, spec in enumerate(panels):
        missing = [k for k in required if k not in spec]
        if missing:
            raise ValueError(f"panel {i} missing keys: {missing}")
    names = [str(p["name"]) for p in panels]
    if len(set(names)) != 2:
        raise ValueError("panel names must be distinct (used as row headings and result keys)")
    if yticks is not None and len(yticks) != 2:
        raise ValueError("yticks must be None or a pair (row0 ticks, row1 ticks)")

    common_xmax = max(_plotted_effect_max(p["df"], p["x"], p["y"]) for p in panels)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize)
    plotted_by_name = {}
    for i, (spec, ax) in enumerate(zip(panels, axes)):
        _fig, _ax, plotted = volcano_with_gene_rails(
            spec["df"], spec["x"], spec["y"],
            label_col=spec["label_col"], p_cutoff=p_cutoff, fc_cutoff=fc_cutoff,
            top_per_direction=top_per_direction,
            rank_by=spec.get("rank_by", rank_by),
            label_wrap=spec.get("label_wrap"),
            up_cmap=(spec["up_color"], spec["up_color"]),
            down_cmap=(spec["down_color"], spec["down_color"]),
            weak_color=weak_color, figsize=figsize,
            chip_size_pt2=spec.get("chip_size_pt2", 21),
            leader_lw=spec.get("leader_lw", 0.75),
            threshold_lw=spec.get("threshold_lw", 0.8),
            rail_bottom_pad_frac=rail_bottom_pad_frac,
            label_gap_frac=label_gap_frac,
            legend=False, xlabel="", ylabel=ylabel,
            xlim_pad=xlim_pad, height_pad=height_pad,
            rail_xmax=common_xmax, audit=False, ax=ax,
        )
        # The template has exactly two numeric threshold annotations. Strip
        # them for tiny rows; the dashed guides themselves stay drawn.
        numeric_annotations = [
            t for t in ax.texts
            if t.get_text().startswith("FDR = ") or t.get_text().startswith("|")
        ]
        if len(numeric_annotations) != 2:
            raise RuntimeError(f"Expected 2 template threshold annotations in {names[i]!r}, got {len(numeric_annotations)}")
        for txt in numeric_annotations:
            txt.remove()
        ax.set_title(names[i], loc="left", fontsize=8, fontweight="normal", color="#000000", pad=title_pad)
        plotted_by_name[names[i]] = plotted

    # Pack the rows after both template calls. Only the bottom axis shows the
    # single shared x title and ticks.
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, hspace=hspace)
    ax_top, ax_bottom = axes
    ax_top.set_xlabel("")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_bottom.set_xlabel(xlabel)
    if yticks is not None:
        ax_top.set_yticks(yticks[0])
        ax_bottom.set_yticks(yticks[1])
    if xticks is not None:
        ax_bottom.set_xticks(xticks)
    if yticks is not None or xticks is not None:
        fmt = FuncFormatter(lambda v, _: ("\u2212" if v < 0 else "") + f"{abs(v):g}")
        if yticks is not None:
            ax_top.yaxis.set_major_formatter(fmt)
            ax_bottom.yaxis.set_major_formatter(fmt)
        if xticks is not None:
            ax_bottom.xaxis.set_major_formatter(fmt)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    # Approved clean style: remove the solid grey horizontal tick grid in both
    # panels; only dashed statistical guides remain inside the plotting area.
    for ax in axes:
        ax.grid(False, axis="y")
    return fig, axes, plotted_by_name
