# -*- coding: utf-8 -*-
"""box_plot — grouped distribution boxes with optional per-sample points.

Registered templates
--------------------
box_strip(groups, *, labels=None, ...)
    Draw one box (median / IQR / 1.5 x IQR whiskers) per group and, optionally,
    overlay every individual observation as a jittered point.  The same call
    covers the two common layouts:

    * **grouped boxes + sample points** — e.g. FH vs NC for one metric:
      ``box_strip([fh_values, nc_values], labels=["FH (n=32)", "NC (n=24)"],
      colors={"FH": "#D1495B", "NC": "#2E86AB"})``
    * **one box per sample** (profile / stage panels) — pass one array per
      sample, ``xticks_hidden=True`` and ``points=False``.

Helpers
-------
box_stats(groups)
    Median / IQR / whisker summary per group, shaped exactly like the plotted
    geometry, so callers can write the plotted-data sidecar and the caption from
    the same numbers the template used.

The module is deliberately a thin, dependency-light wrapper (numpy + matplotlib
only) so it can be reused outside single-cell / omics projects.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import matplotlib.pyplot as plt

from drawing_yh import DEFAULT_FONT_SIZE as FS
from drawing_yh.palettes import OKABE_ITO


def _as_group_list(groups) -> list:
    """Normalise ``groups`` (list / tuple / dict of arrays) into a list of arrays."""
    if isinstance(groups, Mapping):
        return [np.asarray(v, dtype=float) for v in groups.values()]
    return [np.asarray(g, dtype=float) for g in groups]


def _labels_from(groups, labels) -> list:
    if labels is not None:
        return list(labels)
    if isinstance(groups, Mapping):
        return [str(k) for k in groups.keys()]
    return ["" for _ in groups]


def _resolve_colors(labels: Sequence[str], colors) -> list:
    """Colour per group: mapping label -> colour, or sequence, or OKABE_ITO cycle."""
    n = len(labels)
    if isinstance(colors, Mapping):
        fallback = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(n)]
        return [colors.get(lab, colors.get(str(lab), fallback[i]))
                for i, lab in enumerate(labels)]
    if colors is not None and not isinstance(colors, str):
        cols = list(colors)
        return [cols[i % len(cols)] for i in range(n)]
    if isinstance(colors, str):
        return [colors] * n
    return [OKABE_ITO[i % len(OKABE_ITO)] for i in range(n)]


def box_stats(groups, labels: Sequence[str] | None = None) -> list[dict]:
    """Per-group summary identical to the plotted geometry.

    Returns one dict per group with ``n``, ``median``, ``q1``, ``q3``,
    ``whisker_lo`` / ``whisker_hi`` (1.5 x IQR rule, matching matplotlib's
    default) and the raw ``min`` / ``max``.
    """
    arrs = _as_group_list(groups)
    labs = _labels_from(groups, labels)
    out = []
    for lab, arr in zip(labs, arrs):
        v = arr[~np.isnan(arr)]
        if v.size == 0:
            out.append({"group": lab, "n": 0})
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo_lim, hi_lim = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inliers = v[(v >= lo_lim) & (v <= hi_lim)]
        out.append({
            "group": lab, "n": int(v.size),
            "median": float(med), "q1": float(q1), "q3": float(q3),
            "whisker_lo": float(inliers.min()) if inliers.size else float(v.min()),
            "whisker_hi": float(inliers.max()) if inliers.size else float(v.max()),
            "min": float(v.min()), "max": float(v.max()),
        })
    return out


def box_strip(
    groups,
    *,
    labels: Sequence[str] | None = None,
    colors=None,
    positions: Sequence[float] | None = None,
    ax=None,
    figsize: tuple[float, float] | None = None,
    points: bool = True,
    point_size: float = 9.0,
    point_alpha: float = 0.75,
    point_jitter: float = 0.16,
    point_color=None,
    point_edgecolor: str = "white",
    point_edgewidth: float = 0.3,
    box_width: float = 0.52,
    box_alpha: float = 0.55,
    showfliers: bool = False,
    median_lw: float = 0.8,
    edge_color: str = "#333333",
    whisker_lw: float = 0.5,
    label_rotation: float = 0.0,
    xticks_hidden: bool = False,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    ref_line: float | None = None,
    ref_line_label: str | None = None,
    ref_line_color: str = "#7A7A7A",
    panel_note: str | None = None,
    ylim: tuple[float, float] | None = None,
    ylim_pad: float = 0.10,
    xlim: tuple[float, float] | None = None,
    seed: int = 0,
) -> tuple:
    """Grouped box plot with optional jittered per-sample points.

    Parameters
    ----------
    groups : sequence of arrays, or mapping name -> array
        One array of observations per box. ``NaN`` values are ignored.
    labels : sequence of str, optional
        X tick labels; defaults to the mapping keys (empty for plain lists).
    colors : mapping label -> colour, sequence, or single colour, optional
        Box fill colour per group. Points inherit the group colour when
        ``point_color is None``. Defaults to ``OKABE_ITO``.
    positions : sequence of float, optional
        Explicit box positions (default ``1..n``).
    ax : matplotlib Axes, optional
        Panel mode: draw into an existing axes (the figure is then ``ax.figure``).
    figsize : (w, h), optional
        Only used when ``ax is None``; defaults to ``(3.6, 2.8)``.
    points : bool
        Overlay one jittered point per observation (drawn *under* the boxes so the
        box / whisker / median stay legible).
    point_size, point_alpha, point_jitter, point_color, point_edgecolor, point_edgewidth :
        Point styling. ``point_jitter`` is the half-width of the uniform jitter
        band in x data units.
    box_width, box_alpha, showfliers, median_lw, edge_color, whisker_lw :
        Box styling (face alpha keeps the overlay points visible through the box).
    label_rotation : float
        X tick label rotation in degrees.
    xticks_hidden : bool
        Hide x tick labels and ticks (profile / per-sample layout).
    xlabel, ylabel, title : str
        Axis labels / axes title (8 pt via the package rcParams).
    ref_line : float, optional
        Horizontal dashed reference line (e.g. overall median of a stage).
    ref_line_label : str, optional
        Legend label for the reference line; no legend entry when omitted.
    panel_note : str, optional
        Small in-panel note placed in the top-right corner (black, 8 pt).
    ylim, xlim : (lo, hi), optional
        Explicit limits. When ``ylim`` is omitted the range is padded by
        ``ylim_pad`` x the data span so first / last whisker caps are not clipped.
    seed : int
        RNG seed for the point jitter (reproducible figure).

    Returns
    -------
    fig : Figure
    ax : Axes
    """
    arrs = _as_group_list(groups)
    labs = _labels_from(groups, labels)
    cols = _resolve_colors(labs, colors)
    pos = list(positions) if positions is not None else list(range(1, len(arrs) + 1))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (3.6, 2.8))
    else:
        fig = ax.figure

    rng = np.random.default_rng(seed)

    # ---- points first (low zorder) so boxes stay on top ----
    if points:
        for k, (p, arr) in enumerate(zip(pos, arrs)):
            v = arr[~np.isnan(arr)]
            if v.size == 0:
                continue
            xs = p + rng.uniform(-point_jitter, point_jitter, v.size)
            pc = point_color if point_color is not None else cols[k]
            ax.scatter(xs, v, s=point_size, color=pc, alpha=point_alpha,
                       edgecolors=point_edgecolor, linewidths=point_edgewidth,
                       zorder=2)

    bp = ax.boxplot(arrs, positions=pos, widths=box_width, patch_artist=True,
                    showfliers=showfliers, medianprops={"lw": median_lw},
                    zorder=3)
    for k, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cols[k])
        patch.set_alpha(box_alpha)
        patch.set_edgecolor(edge_color)
        patch.set_linewidth(0.5)
        patch.set_zorder(3)
    for key in ("whiskers", "caps", "medians"):
        for artist in bp[key]:
            artist.set_color(edge_color)
            artist.set_linewidth(median_lw if key == "medians" else whisker_lw)
            artist.set_zorder(4)

    if ref_line is not None:
        ax.axhline(ref_line, color=ref_line_color, lw=0.7, ls="--", zorder=1,
                   label=ref_line_label or None)

    if xticks_hidden:
        ax.set_xticks([])
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(labs, rotation=label_rotation,
                           ha="center" if label_rotation == 0 else "right")

    # x limits: centre each box, half a box of air at both ends
    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(min(pos) - 0.55, max(pos) + 0.55)

    # y limits: pad so the extreme caps are never clipped
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        flat = [a[~np.isnan(a)] for a in arrs if np.size(a)]
        allv = np.concatenate(flat) if flat else np.array([0.0, 1.0])
        if ref_line is not None:
            allv = np.append(allv, ref_line)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        pad = (hi - lo) * ylim_pad if hi > lo else max(abs(hi), 1.0) * 0.1
        ax.set_ylim(lo - pad, hi + pad)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    ax.tick_params(labelsize=FS)
    if panel_note:
        ax.text(0.98, 0.99, panel_note, transform=ax.transAxes,
                ha="right", va="top", color="#000000", fontsize=FS)

    return fig, ax


__all__ = ["box_strip", "box_stats"]
