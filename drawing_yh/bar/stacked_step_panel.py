"""stacked_step_panel — composed rectangles with translucent connector ribbons.

图型（2026-12-11 从文献图逐像素反解并定稿）
--------------------------------------------
每个 x 类别画一段**矩形台阶柱**（不透明，段间白色分隔线），台阶之间用**半透明斜接带**
线性连接。视觉上既有柱子的"每个时间点一个确定值"，又有面积图的时间连贯性。

文献图实测参数（用户提供的 IgM+ plasma / Pstpip2+ 图，787×320 px 原始截图）：
  · 柱宽 ≈ 0.48–0.54 个相邻类别间距          → ``bar_half_width=0.24``
  · 首/末柱缘到轴 ≈ 0.16–0.18 个间距          → ``side_pad=0.16``
  · 斜接带为同色约 50% 透明                    → ``ribbon_alpha=0.50``
  · 色带之间 1 px 白色描边（降采样后亮度 205–228）→ ``sep_lw=0.55``
  · 柱子左右两侧**无**白边（实测直连斜接带）   → bar 的 ``edgecolor="none"``

实现要点
--------
1. 台阶 = 把每个类别拆成左右两个 x、y 值重复两遍，``stackplot`` 线性连接即得
   「平台 → 斜面 → 平台」。用 ``step="mid"`` 是错的（只有竖直跳变、没有斜面）。
2. 斜接带（底层，``alpha=0.50``）画满整个 x 范围；台阶柱（上层，不透明）只覆盖
   各类别的那一段。柱子必须 ``edgecolor="none"``，否则会多出文献图没有的竖白边。
3. 色带之间的白线用 ``ax.hlines`` 只画水平段。
4. 每个面板的**绘图区为正方形**（手动 ``add_axes``，宽高同给 ``panel_size_in``），
   不用 ``set_aspect`` —— 多面板下它会重排宽度导致各面板尺寸不一致。

Returns ``(fig, axes)``，``axes`` 是 ``nrow × ncol`` 的 ndarray。
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from drawing_yh import DEFAULT_FONT_SIZE as FS

__all__ = ["stacked_step_panel", "draw_step_stack"]


def draw_step_stack(
    ax,
    df,
    *,
    categories: Sequence,
    stacks: Sequence,
    colors: Mapping,
    bar_half_width: float = 0.24,
    side_pad: float = 0.16,
    ribbon_alpha: float = 0.50,
    ribbon_lw: float = 0.40,
    sep_lw: float = 0.55,
    y_fmt: str = "%.3f",
    ytick_nbins: int = 4,
    ylim_head_frac: float = 0.04,
    xtick_labels: Sequence | None = None,
    title: str = "",
) -> None:
    """在给定 axes 上画一联「台阶柱 + 半透明斜接带」。

    抽出来是为了让调用方能把这一联和别的行（例如物种总量曲线）放在同一张图里，
    不必整张图都交给 ``stacked_step_panel``。几何与 ``stacked_step_panel`` 完全一致。

    ``df`` 的行索引须与 ``categories`` 对应、列名为 ``stacks``。
    """
    cats = [str(c) for c in categories]
    stk = list(stacks)
    xs = np.arange(len(cats), dtype=float)
    xw = np.ravel([[x - bar_half_width, x + bar_half_width] for x in xs])

    piv = df.reindex(index=list(categories), columns=stk).astype(float).fillna(0.0)
    mat = [piv[s].to_numpy() for s in stk]

    # 1) 半透明斜接带，铺满整个 x 范围（线性插值自动形成斜面）
    ax.stackplot(xw, [np.repeat(v, 2) for v in mat],
                 colors=[colors[s] for s in stk],
                 alpha=ribbon_alpha, edgecolor="white",
                 linewidth=ribbon_lw, zorder=2)
    # 2) 不透明台阶柱（无描边 → 不产生竖白线）
    base = np.zeros(len(xs))
    for k, s in enumerate(stk):
        v = piv[s].to_numpy()
        ax.bar(xs, v, bottom=base, width=2 * bar_half_width,
               color=colors[s], edgecolor="none", zorder=3)
        base = base + v
        # 3) 白线只画在相邻色带之间（水平），柱子左右两侧不加
        if k < len(stk) - 1:
            ax.hlines(base, xs - bar_half_width, xs + bar_half_width,
                      colors="white", linewidth=sep_lw, zorder=4)

    ax.set_xlim(-bar_half_width - side_pad,
                len(cats) - 1 + bar_half_width + side_pad)
    ax.set_xticks(xs)
    ax.set_xticklabels(list(xtick_labels) if xtick_labels is not None else cats)
    top = float(piv.sum(axis=1).max()) if len(cats) else 1.0
    ax.set_ylim(0.0, top * (1.0 + ylim_head_frac) if top > 0 else 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=ytick_nbins))
    ax.yaxis.set_major_formatter(FormatStrFormatter(y_fmt))
    if title:
        ax.set_title(str(title), fontsize=FS, pad=5)
    ax.tick_params(axis="both", labelsize=FS, length=2.5, width=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.margins(x=0)


def stacked_step_panel(
    data: Mapping[str, pd.DataFrame],
    *,
    categories: Sequence,
    stacks: Sequence,
    colors: Mapping | Sequence | None = None,
    stack_labels: Mapping | None = None,
    panel_order: Sequence | None = None,
    panel_titles: Mapping | None = None,
    ncol: int = 3,
    panel_size_in: float = 1.32,
    bar_half_width: float = 0.24,
    side_pad: float = 0.16,
    ribbon_alpha: float = 0.50,
    ribbon_lw: float = 0.40,
    sep_lw: float = 0.55,
    ylabel: str = "",
    xlabel: str = "",
    y_fmt: str = "%.3f",
    ytick_nbins: int = 4,
    ylim_head_frac: float = 0.04,
    legend: bool = True,
    legend_marker: str = "o",
    legend_marker_size: float = 4.2,
    left_in: float = 0.62,
    wgap_in: float = 0.58,
    top_in: float = 0.26,
    hgap_in: float = 0.46,
    bottom_in: float = 0.44,
    legend_w_in: float = 1.00,
    xtick_labels: Sequence | None = None,
) -> tuple:
    """Draw square-panel stacked step charts (rectangles + translucent ribbons).

    Parameters
    ----------
    data : mapping panel_name -> DataFrame
        Each DataFrame has ``index = categories`` (in draw order) and
        ``columns = stacks`` (subset is fine; missing stacks count as 0).
    categories : sequence
        X categories, e.g. ``["03", "06", "12", "16", "23"]``.  The index of
        every DataFrame is reindexed to this order.
    stacks : sequence
        Stack keys, bottom -> top.
    colors : mapping stack -> hex, or sequence
        Ribbon / bar colours.  Must be distinguishable without red-blue since
        those two hues usually encode direction elsewhere.
    stack_labels : mapping stack -> str
        Legend wording (defaults to the key itself).
    panel_order, panel_titles :
        Panel draw order (defaults to ``data`` insertion order) and per-panel
        titles (defaults to the panel key).
    ncol : int
        Panels per row; rows are computed from the panel count.
    panel_size_in : float
        Side length (inches) of **one plot area**.  Both width and height use
        this value, so every panel is exactly square.
    bar_half_width, side_pad :
        In units of one category spacing: bar width = ``2 * bar_half_width``,
        white space from the axis to the first/last bar = ``side_pad``.
    ribbon_alpha, ribbon_lw :
        Opacity and white outline of the translucent connector ribbon.
    sep_lw : float
        Width of the white separator drawn *between* stacked segments inside a
        bar (horizontal only — the reference has no vertical white edges).
    y_fmt, ytick_nbins, ylim_head_frac :
        y tick formatter, tick density and head-room fraction.
    legend, legend_marker :
        External legend on the right (one row per stack).  ``frameon=False``.
    left_in ... legend_w_in :
        Physical inches reserved for the y label band, column gap, top (titles),
        row gap, bottom (x label) and the legend column.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"Lung": [.01, .02], "BAT": [.02, .01]},
    ...                   index=["03", "06"])
    >>> fig, axes = stacked_step_panel({"Sub A": df}, categories=["03", "06"],
    ...                                stacks=["Lung", "BAT"],
    ...                                colors={"Lung": "#DC2765", "BAT": "#1D4D9E"})
    """
    names = list(panel_order) if panel_order is not None else list(data.keys())
    n = len(names)
    if n == 0:
        raise ValueError("data is empty")
    nrow = int(np.ceil(n / ncol))
    cats = [str(c) for c in categories]
    stk = list(stacks)

    # ---- colours ----
    if isinstance(colors, Mapping):
        col_of = {s: colors[s] for s in stk}
    elif colors is not None:
        seq = list(colors)
        col_of = {s: seq[i % len(seq)] for i, s in enumerate(stk)}
    else:
        from drawing_yh.palettes import DEEP_20
        col_of = {s: DEEP_20[i % len(DEEP_20)] for i, s in enumerate(stk)}

    # ---- figure & square axes (manual placement; never set_aspect here) ----
    S = float(panel_size_in)
    fig_w = left_in + ncol * S + (ncol - 1) * wgap_in + (legend_w_in if legend else 0.0)
    fig_h = top_in + nrow * S + (nrow - 1) * hgap_in + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    axes = np.empty((nrow, ncol), dtype=object)
    for i in range(nrow * ncol):
        r, c = divmod(i, ncol)
        x0 = left_in + c * (S + wgap_in)
        y0 = fig_h - top_in - (r + 1) * S - r * hgap_in
        axes[r, c] = fig.add_axes([x0 / fig_w, y0 / fig_h, S / fig_w, S / fig_h])

    xs = np.arange(len(cats), dtype=float)
    xw = np.ravel([[x - bar_half_width, x + bar_half_width] for x in xs])

    flat = list(axes.ravel())[:n]
    for ax, key in zip(flat, names):
        draw_step_stack(
            ax, data[key],
            categories=categories, stacks=stk, colors=col_of,
            bar_half_width=bar_half_width, side_pad=side_pad,
            ribbon_alpha=ribbon_alpha, ribbon_lw=ribbon_lw, sep_lw=sep_lw,
            y_fmt=y_fmt, ytick_nbins=ytick_nbins, ylim_head_frac=ylim_head_frac,
            xtick_labels=xtick_labels,
            title=(panel_titles or {}).get(key, str(key)),
        )

    # 面板数不是 ncol 整数倍时，把多余的格子关掉（否则会留一个带默认 0–1 刻度的空面板）
    for ax in list(axes.ravel())[n:]:
        ax.set_axis_off()

    # ---- shared labels and external legend ----
    panel_block_w = ncol * S + (ncol - 1) * wgap_in
    panel_block_h = nrow * S + (nrow - 1) * hgap_in
    if ylabel:
        fig.text(0.16 / fig_w, (bottom_in + panel_block_h / 2.0) / fig_h,
                 ylabel, rotation=90, ha="center", va="center", fontsize=FS)
    if xlabel:
        fig.text((left_in + panel_block_w / 2.0) / fig_w, 0.16 / fig_h,
                 xlabel, ha="center", va="center", fontsize=FS)
    if legend:
        handles = [
            Line2D([0], [0], linestyle="none", marker=legend_marker,
                   markerfacecolor=col_of[s], markeredgecolor=col_of[s],
                   markersize=legend_marker_size,
                   label=str((stack_labels or {}).get(s, s)))
            for s in reversed(stk)
        ]
        fig.legend(handles=handles, loc="center left",
                   bbox_to_anchor=((fig_w - legend_w_in + 0.10) / fig_w,
                                   (bottom_in + panel_block_h / 2.0) / fig_h),
                   frameon=False, fontsize=FS, handlelength=0.8,
                   handletextpad=0.35, labelspacing=0.55, borderaxespad=0.0)
    return fig, axes
