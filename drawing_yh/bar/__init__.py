# -*- coding: utf-8 -*-
"""bar — grouped / stacked bar templates for category comparisons.

Registered templates
--------------------
grouped_stack_bar(categories, groups, *, stacks, values, colors, ...)
    Bars grouped by category (e.g. POS / NEG / MERGED), one bar per group inside
    the category (e.g. full vs robust set), and each bar optionally stacked by
    2+ components (e.g. up / down in FH).  Per-group hatching distinguishes
    e.g. solid = full set vs hatched = robust set; bar totals can be annotated.

grouped_hbar(categories, series, *, ...)
    Horizontal grouped bars, one bar per series inside each category, with an
    optional highlight colour per category (e.g. the only FDR-significant
    enrichment term), per-bar value annotations and a reference line at 1.0.

Both return ``(fig, ax)`` and use only package rcParams (Arial / 8 pt), so they
pass the ``drawing_yh.save_fig`` / ``audit_layout`` gate without extra styling.

Legacy modules under ``drawing_yh/bar/`` (``enrichment_bar``, ``horizontal``,
``waterfall``, ``circle``) remain available but are scripts with hard-coded
sizes; new project figures should use the two templates above, or keep using
``enrichment_bar.enrich_up_down`` when the gene-list -> enrichment computation
is itself wanted.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from drawing_yh import DEFAULT_FONT_SIZE as FS
from drawing_yh.palettes import OKABE_ITO


def _as_values(values, key) -> np.ndarray:
    return np.asarray(values[key], dtype=float)


def grouped_stack_bar(
    categories: Sequence,
    groups: Sequence,
    *,
    stacks: Sequence,
    values: Mapping,
    colors: Mapping | Sequence | None = None,
    ax=None,
    figsize: tuple[float, float] | None = None,
    bar_width: float = 0.34,
    group_gap: float = 0.035,
    hatches: Mapping | None = None,
    edgecolor: str = "white",
    linewidth: float = 0.5,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    xtick_labels: Sequence[str] | None = None,
    show_totals: bool = True,
    total_fmt: Callable | None = None,
    total_offset_frac: float = 0.02,
    ylim: tuple[float, float] | None = None,
    ylim_pad_frac: float = 0.42,
    legend: bool = True,
    legend_ncol: int = 2,
    legend_kwargs: Mapping | None = None,
    stack_labels: Mapping | None = None,
    hatch_labels: Mapping | None = None,
    grid: bool = False,
    spine_off: bool = True,
    bottom_margin: float = 0.32,
    left_margin: float = 0.125,
    right_margin: float = 0.985,
    top_margin: float = 0.90,
) -> tuple:
    """Grouped (and optionally stacked) bar chart.

    Parameters
    ----------
    categories : sequence
        X categories, e.g. ``["POS", "NEG", "MERGED"]``.
    groups : sequence
        Group keys placed side by side inside each category
        (e.g. ``["full", "robust"]``); order is left -> right.
    stacks : sequence
        Stack keys drawn bottom -> top inside each bar (e.g. ``["up", "down"]``).
        A single stack key gives a plain grouped bar chart.
    values : mapping ``(group, stack) -> sequence``
        One value per category, all sequences ``len(categories)`` long.
    colors : mapping stack -> colour, sequence, or None
        Stack colours (defaults to ``OKABE_ITO`` per stack).
    ax, figsize :
        Draw into an existing axes, or create one (default ``(3.8, 2.8)``).
    bar_width : float
        Width of one group's bar in x data units.
    group_gap : float
        Gap between the two group bars inside a category.
    hatches : mapping group -> hatch pattern, optional
        e.g. ``{"robust": "///"}``; the legend then shows "solid vs hatched".
    show_totals : bool
        Annotate the stack total above each bar (black, 8 pt).
    total_fmt : callable (total, parts, category_index) -> str, optional
        Default: ``str(int(total))`` for single-stack bars and
        ``"<total>\\n(<first>/<second>)"`` for two-stack bars.
    ylim_pad_frac : float
        Head-room above the tallest bar reserved for the total labels.
    ylim : (lo, hi), optional
        Explicit y limits (overrides the automatic head-room).
    legend : bool
        Legend outside, below the axes (one entry per stack + one per hatch).
    stack_labels, hatch_labels : mapping, optional
        Custom legend wording, e.g. ``{"up": "up in FH"}`` /
        ``{"full": "full set (solid)"}``.
    bottom_margin : float
        Figure-relative bottom margin used when the template creates the figure
        (needs to leave room for the external legend).
    left_margin / right_margin / top_margin : float
        Figure-relative margins used when the template creates the figure
        (increase ``left_margin`` for wide y tick labels such as long category
        names; default 0.125 / 0.985 / 0.90).
    """
    cats = list(categories)
    grp = list(groups)
    stk = list(stacks)
    n_cat, n_grp = len(cats), len(grp)

    if isinstance(colors, Mapping):
        col_of = {s: colors[s] for s in stk}
    elif colors is not None:
        seq = list(colors)
        col_of = {s: seq[i % len(seq)] for i, s in enumerate(stk)}
    else:
        col_of = {s: OKABE_ITO[i % len(OKABE_ITO)] for i, s in enumerate(stk)}

    hatches = dict(hatches or {})

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (3.8, 2.8))
        fig.subplots_adjust(left=left_margin, right=right_margin,
                            top=top_margin,
                            bottom=bottom_margin if legend else 0.14)
    else:
        fig = ax.figure

    x = np.arange(n_cat, dtype=float)
    # total width occupied by all group bars inside one category
    total_w = n_grp * bar_width + (n_grp - 1) * group_gap
    offsets = [(-total_w / 2) + bar_width / 2 + k * (bar_width + group_gap)
               for k in range(n_grp)]

    for k, g in enumerate(grp):
        bottom = np.zeros(n_cat)
        for s in stk:
            vals = _as_values(values, (g, s))
            ax.bar(x + offsets[k], vals, width=bar_width, bottom=bottom,
                   color=col_of[s], edgecolor=edgecolor, linewidth=linewidth,
                   hatch=hatches.get(g), zorder=3, label=None)
            bottom = bottom + vals

    # ---- totals above each bar ----
    if show_totals:
        ymax = 0.0
        stack_vals = {g: [_as_values(values, (g, s)) for s in stk] for g in grp}
        for k, g in enumerate(grp):
            tot = np.sum(stack_vals[g], axis=0) if stack_vals[g] else np.zeros(n_cat)
            ymax = max(ymax, float(np.nanmax(tot)) if tot.size else 0.0)
            for ci, t in enumerate(tot):
                if total_fmt is not None:
                    parts = {s: float(stack_vals[g][j][ci]) for j, s in enumerate(stk)}
                    txt = total_fmt(float(t), parts, ci)
                elif len(stk) >= 2:
                    txt = (f"{int(round(t))}\n"
                           f"({int(round(stack_vals[g][0][ci]))}"
                           f"/{int(round(stack_vals[g][1][ci]))})")
                else:
                    txt = f"{int(round(t))}"
                ax.text(x[ci] + offsets[k], t + ymax * total_offset_frac, txt,
                        ha="center", va="bottom", color="#000000", fontsize=FS,
                        linespacing=1.0)

    ax.set_xticks(x)
    ax.set_xticklabels(list(xtick_labels) if xtick_labels is not None else cats)
    ax.set_xlim(-0.6, n_cat - 0.4)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)

    # head-room for the total labels
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + (y1 - y0) * ylim_pad_frac)

    if grid:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    if spine_off:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS)

    if legend:
        sl = dict(stack_labels or {})
        hl = dict(hatch_labels or {})
        handles = [Patch(facecolor=col_of[s], label=sl.get(s, str(s))) for s in stk]
        if hatches:
            for g in grp:
                if g in hatches:
                    handles.append(Patch(facecolor="#BFBFBF", hatch=hatches[g],
                                         label=hl.get(g, f"{g} set (hatched)")))
        lk = dict(loc="upper center", bbox_to_anchor=(0.5, -0.175),
                  ncol=legend_ncol, frameon=False, handlelength=1.1,
                  columnspacing=1.2)
        lk.update(dict(legend_kwargs or {}))
        ax.legend(handles=handles, **lk)

    return fig, ax


def grouped_hbar(
    categories: Sequence,
    series: Sequence,
    *,
    ax=None,
    figsize: tuple[float, float] | None = None,
    bar_height: float = 0.34,
    ref_line: float | None = 1.0,
    highlight: Sequence[bool] | None = None,
    highlight_color: str = "#B2182B",
    annotations: Sequence[str] | None = None,
    label_side: str = "right",
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    xlim: tuple[float, float] | None = None,
    value_fmt: Callable[[float], str] | None = None,
    legend: bool = True,
    legend_ncol: int = 3,
    left_margin: float | None = None,
    right_margin: float = 0.985,
    spine_off: bool = True,
    bottom_margin: float | None = None,
) -> tuple:
    """Horizontal grouped bar chart (one bar per series inside each category).

    Parameters
    ----------
    categories : sequence
        Row labels, drawn bottom -> top in the given order (reversed on the axis).
    series : sequence of dicts
        One dict per bar series:
        ``{"name": str, "values": sequence, "color": hex, "edgecolor": hex?,
        "alpha": float?}``.  The first series is the primary one; categories
        flagged by ``highlight`` recolour *that* bar with ``highlight_color``.
    bar_height : float
        Height of one bar in y data units.
    ref_line : float, optional
        Vertical reference line (e.g. fold = 1.0); ``None`` disables it.
    highlight / highlight_color :
        Boolean mask per category; flagged rows recolour the first series bar
        (e.g. the only category passing FDR).
    annotations : sequence of str, optional
        Per-category text drawn at the right end of the longest bar.
    label_side : {'right', 'inside'}
        Side for the annotations.
    value_fmt : callable value -> str, optional
        When given, annotate every first-series bar with its value.
    left_margin : float, optional
        Figure-relative left margin (increase for long category labels).
    """
    cats = list(categories)
    n = len(cats)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (4.95, 3.35))
        if bottom_margin is None:
            bottom_margin = 0.34 if legend else 0.16
        fig.subplots_adjust(left=left_margin if left_margin is not None else 0.20,
                            right=right_margin, top=0.905, bottom=bottom_margin)
    else:
        fig = ax.figure

    y = np.arange(n)[::-1].astype(float)
    ns = len(series)
    offsets = [(ns - 1) / 2.0 - i for i in range(ns)]  # first series on top

    hi = list(highlight) if highlight is not None else [False] * n

    xmax = 0.0
    for i, spec in enumerate(series):
        vals = np.asarray(spec["values"], dtype=float)
        base_color = spec.get("color", OKABE_ITO[i % len(OKABE_ITO)])
        cols = [highlight_color if (i == 0 and hi[k]) else base_color
                for k in range(n)]
        ax.barh(y + offsets[i] * bar_height, vals, height=bar_height,
                color=cols,
                edgecolor=spec.get("edgecolor", "none"),
                linewidth=spec.get("linewidth", 0.0),
                alpha=spec.get("alpha", 1.0),
                zorder=3)
        xmax = max(xmax, float(np.nanmax(vals)) if n else 0.0)

    if ref_line is not None:
        ax.axvline(ref_line, color="#7A7A7A", lw=0.7, ls="--", zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels(cats)
    ax.set_ylim(-0.75, n - 0.25)

    if xlim is not None:
        ax.set_xlim(*xlim)
    elif xmax > 0:
        # leave room for the per-row annotations written to the right of the bars
        ax.set_xlim(0.0, xmax * (1.30 if annotations is not None else 1.18))
    else:
        ax.set_xlim(0.0, 1.0)

    if annotations is not None:
        for k in range(n):
            longest = max(float(np.asarray(s["values"], dtype=float)[k]) for s in series
                          if len(s["values"]) > k)
            if label_side == "inside":
                ax.text(0.02 * xmax, y[k], annotations[k], va="center", ha="left",
                        color="#000000", fontsize=FS)
            else:
                ax.text(longest + xmax * 0.015, y[k], annotations[k],
                        va="center", ha="left", color="#000000", fontsize=FS)

    if value_fmt is not None and series:
        vals0 = np.asarray(series[0]["values"], dtype=float)
        for k in range(n):
            ax.text(vals0[k], y[k] + offsets[0] * bar_height,
                    value_fmt(float(vals0[k])), va="center", ha="left",
                    color="#000000", fontsize=FS)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if spine_off:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS)

    if legend:
        handles = [Patch(facecolor=s.get("color", OKABE_ITO[i % len(OKABE_ITO)]),
                         edgecolor=s.get("edgecolor", "none"),
                         label=s.get("name", f"series {i}"))
                   for i, s in enumerate(series)]
        if highlight is not None and any(hi):
            handles.append(Patch(facecolor=highlight_color,
                                 label=series[0].get("highlight_label", "highlight")))
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=legend_ncol, frameon=False,
                  handlelength=0.8, columnspacing=0.6, handletextpad=0.3)

    return fig, ax


def enrich_up_down(*args, **kwargs):
    """Up/down enrichment bars: two stacked panels (e.g. up- vs down-with-age terms).

    实现在 ``bar/enrichment_bar/enrichment_bar.py``；该 legacy 模块顶层 import 需要
    ``gseapy`` / ``tenacity``，这里按需导入，避免 ``import drawing_yh`` 被可选依赖拖住。

    Returns ``(fig, ax_up, ax_down, df_up, df_down)``；字号 8 pt 由包内常量提供。
    """
    from drawing_yh.bar.enrichment_bar.enrichment_bar import enrich_up_down as _impl
    return _impl(*args, **kwargs)


# Restored 2026-12-11 template: opaque stacked bars joined by translucent ribbons.
from .stacked_step_panel import stacked_step_panel, draw_step_stack  # noqa: E402

__all__ = ["grouped_stack_bar", "grouped_hbar", "enrich_up_down",
           "stacked_step_panel", "draw_step_stack"]
