# -*- coding: utf-8 -*-
"""Pathway / subclass effect summary: one row per pathway, dot colour = direction score,
dot size = mean |effect|, right-side label = significant / total.

Layout mirrors the "sub-pathway aging summary" style: a coloured strip on the far left
marks the parent group, pathway names sit next to the strip, a single dot column encodes
colour + size, and a right-hand text column reports counts.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def pathway_effect_summary(
    df: pd.DataFrame,
    *,
    label_col: str = "name",
    group_col: str = "group",
    score_col: str = "da_score",
    size_col: str = "mean_abs_fc",
    sig_col: str = "n_sig",
    total_col: str = "n_detected",
    group_colors: Mapping[str, str] | None = None,
    group_order: Sequence[str] | None = None,
    figsize: tuple[float, float] | None = None,
    dot_x: float = 0.0,
    strip_x: float = -0.62,
    name_x: float = -0.56,
    count_x: float = 0.55,
    size_scale: float = 320.0,
    size_min: float = 12.0,
    score_label: str = "DA score",
    size_title: str = "mean |effect|",
    dot_face_alpha: float = 0.95,
):
    """One-row-per-pathway summary with colour = score, size = mean |effect|, text = k/n.

    Parameters
    ----------
    df : DataFrame
        One row per pathway; must contain ``label_col``, ``group_col``, ``score_col``,
        ``size_col``, ``sig_col`` and ``total_col``.
    dot_x, strip_x, name_x, count_x : float
        Horizontal positions in axis-fraction-like data units; the axis x range is fixed
        to ``(-0.7, 0.7)`` so these are stable across datasets.
    """
    data = df.copy()
    if group_order is None:
        group_order = list(dict.fromkeys(data[group_col]))
    else:
        data["__g"] = pd.Categorical(data[group_col], categories=list(group_order), ordered=True)
        data = data.sort_values("__g", kind="stable")
    data = data.reset_index(drop=True)

    n = len(data)
    if figsize is None:
        figsize = (7.2, max(2.6, 0.20 * n + 1.5))

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.72, 0.72)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    # 左侧分组色带（连续行共用一条带）
    palette = group_colors or {}
    default_cols = ["#A6CEE3", "#B2DF8A", "#FDBF6F", "#CAB2D6", "#FB9A99", "#BDBDBD"]
    start = 0
    for i in range(1, n + 1):
        if i == n or data.loc[i, group_col] != data.loc[start, group_col]:
            gname = data.loc[start, group_col]
            color = palette.get(gname, default_cols[group_order.index(gname) % len(default_cols)]
                                if gname in list(group_order) else "#BDBDBD")
            ax.add_patch(Rectangle((strip_x - 0.035, start - 0.5), 0.07, i - start,
                                   facecolor=color, edgecolor="none", zorder=1))
            start = i

    # 行标签
    for i, name in enumerate(data[label_col]):
        ax.text(name_x, i, str(name), ha="right", va="center", fontsize=8, color="black")

    # 点：颜色 = score，大小 = mean|effect|
    scores = data[score_col].astype(float).to_numpy()
    sizes = data[size_col].astype(float).to_numpy()
    smax = float(np.nanmax(np.abs(scores))) or 1.0
    norm = TwoSlopeNorm(vmin=-smax, vcenter=0.0, vmax=smax)
    cmap = plt.get_cmap("RdBu_r")
    s_lo, s_hi = float(np.nanmin(sizes)), float(np.nanmax(sizes))
    span = max(s_hi - s_lo, 1e-9)
    areas = size_min + size_scale * (sizes - s_lo) / span
    ax.scatter(np.full(n, dot_x), np.arange(n), s=areas, c=scores, cmap=cmap, norm=norm,
               edgecolor="black", linewidth=0.35, alpha=dot_face_alpha, zorder=3)

    # 右侧计数 k/n
    for i, (k, tot) in enumerate(zip(data[sig_col], data[total_col])):
        ax.text(count_x, i, f"{int(k)}/{int(tot)}", ha="left", va="center", fontsize=8, color="black")

    # 顶部列标题
    ax.text(dot_x, -1.15, "effect", ha="center", va="bottom", fontsize=8, color="black")
    ax.text(count_x, -1.15, "significant / detected", ha="left", va="bottom", fontsize=8, color="black")

    # 色标
    cax = fig.add_axes([0.80, 0.55, 0.16, 0.03])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(score_label, fontsize=8)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_linewidth(0.4)

    # 尺寸图例
    handles = []
    for frac in (0.0, 0.5, 1.0):
        v = s_lo + frac * span
        handles.append(Line2D([0], [0], marker="o", linestyle="none",
                              markersize=float(np.sqrt(size_min + size_scale * frac) / 2.0),
                              markerfacecolor="#BDBDBD", markeredgecolor="black",
                              markeredgewidth=0.35,
                              label=f"{v:.2f}"))
    leg = ax.legend(handles=handles, title=size_title, loc="upper left",
                    bbox_to_anchor=(0.80, 0.50), frameon=False, fontsize=8,
                    title_fontsize=8, handletextpad=1.0, labelspacing=0.9)
    leg._legend_box.align = "left"

    fig.subplots_adjust(left=0.34, right=0.78, top=0.93, bottom=0.05)
    return fig, ax
