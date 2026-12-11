#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rescue GO grid — 多组织 GO 富集分栏列表图（横条 + 基因列表 + 组织图标）。

形态：整图按 ``ncols`` 分栏，每栏纵向堆若干组织块；每个组织块 = 组织图标 +
组织名 + 若干「富集方向」子块；每个子块内每行一个 GO term——横向色条长度编码
−log10(padj)，term 名换行不截断，其下斜体列基因符号。

来源：``B_Cell_Aging/B_cell_bulk/code/plot_rescue_go_enrichment.py`` 的
``plot_per_sex_grid()``（2026-04 版，手写 matplotlib）。本模块把它模板化，
并按 2026 年之后的作图规范收紧：

- 全部文字 8 pt（基因行 7 pt，与显著性星号同档）；
- 去掉原脚本的 ``fontweight='bold'/'heavy'``（2026-10-17 杨令禁止加粗）；
- term 文字纯黑 ``#000000``；基因行用方向色（分类着色，需加深）；
- 组织图标改用矢量 SVG（``drawing_yh.icon.load_icon_vector``），不再贴 PNG 位图；
- 排版用实测文字宽度驱动 figsize（不写死格子尺寸），可复现；
- 落盘前由 ``save_fig`` 触发 ``audit_layout``。

与原脚本的差别：原脚本把「取 top-N 富集结果」也写在绘图函数里，
本模板只负责作图——**数据筛选由调用方完成**，模板不碰统计判定。
"""
from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch
from matplotlib.transforms import Bbox

DEFAULT_FONT_SIZE = 8
GENE_FONT_SIZE = 8   # 硬规则:整图 8 pt 锁死,基因行不降档

# 版面常量（英寸）——由实测行高决定，不写死整图尺寸
TERM_LINE_H_IN = 0.145
GENE_LINE_H_IN = 0.155  # 8 pt 行高
ROW_PAD_IN = 0.025
BAR_H_IN = 0.14
ROW_TOP_PAD_IN = 0.01
TITLE_STRIP_H_IN = 0.20
DIRECTION_GAP_IN = 0.03
TISSUE_GAP_IN = 0.14
COL_GAP_IN = 0.14

_AX_PAD_L = 0.03
_AX_PAD_R = 0.03
_ICON_W_IN = 0.17
_ICON_GAP_IN = 0.04


# ---------------------------------------------------------------------------
# 文字实测（排版按真实渲染宽度，不按字符数猜）
# ---------------------------------------------------------------------------
def _measure_text_w(texts: Sequence[str], fontsize: float,
                    fontstyle: str = "normal") -> list[float]:
    """返回每个字符串按 matplotlib 渲染后的宽度（英寸）。"""
    if not texts:
        return []
    fig_m = plt.figure(figsize=(1, 1), dpi=100)
    ax_m = fig_m.add_axes([0, 0, 1, 1])
    ax_m.set_axis_off()
    fig_m.canvas.draw()
    rend = fig_m.canvas.get_renderer()
    widths: list[float] = []
    for t in texts:
        tt = ax_m.text(0, 0, str(t), fontsize=fontsize, fontstyle=fontstyle)
        bb = tt.get_window_extent(rend)
        widths.append(bb.width / fig_m.dpi)
        tt.remove()
    plt.close(fig_m)
    return widths


def _wrap_to_width(text: str, max_w_in: float, fontsize: float,
                   fontstyle: str = "normal") -> list[str]:
    """贪心按词换行，使每行渲染宽度 ≤ ``max_w_in``（英寸）。

    单个超长词允许独占一行溢出，不在词内硬切。
    """
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = cur + " " + w
        if _measure_text_w([trial], fontsize, fontstyle)[0] <= max_w_in:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _row_h_in(n_term_lines: int, n_gene_lines: int) -> float:
    return (ROW_TOP_PAD_IN + n_term_lines * TERM_LINE_H_IN
            + n_gene_lines * GENE_LINE_H_IN + ROW_PAD_IN)


def _darken(color, f: float = 0.78):
    """分类色向黑加深一档，保证文字在白底可读。"""
    from matplotlib.colors import to_rgb

    return tuple(c * f for c in to_rgb(color))


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
_ICON_CACHE: dict[tuple[str, str], tuple | None] = {}


def _load_tissue_icon(tissue: str, color: str):
    """取图标库里的同名矢量图标，染色后返回 ``(items, aspect)``；缺失返回 None。

    ``load_icon_vector`` 返回 ``([(Path, fill), ...], aspect)``，坐标已归一
    （y∈[0,1]、x∈[0,aspect]）；这里按目标色重新分层染色。
    """
    key = (tissue, color)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    got = None
    try:
        from drawing_yh.icon import load_icon_vector, tint_items

        res = load_icon_vector(tissue)
        if res is not None:
            items, asp = res
            got = (tint_items(items, color), asp)
    except Exception:  # 图标缺失 / 解析失败 -> 不画图标
        got = None
    _ICON_CACHE[key] = got
    return got


def rescue_go_grid(
    data: pd.DataFrame,
    *,
    tissue_col: str = "tissue",
    direction_col: str = "direction",
    term_col: str = "term",
    genes_col: str = "genes",
    padj_col: str = "padj",
    direction_order: Sequence[str] | None = None,
    direction_colors: Mapping[str, str] | None = None,
    direction_labels: Mapping[str, str] | None = None,
    top_n_per_dir: int = 5,
    ncols: int | None = None,
    gene_max: int = 7,
    title: str = "",
    tissue_order: Sequence[str] | None = None,
    tissue_label_map: Mapping[str, str] | None = None,
    use_icons: bool = True,
    icon_dir=None,  # 已弃用，保留仅为向后兼容（改用内置图标库）
    icon_color: str = "#333333",
    col_w_in: float = 3.0,
    bar_alpha: float = 0.35,
    gene_sep: str = ";",
    show_legend: bool = True,
    xlabel: str = "-Log10(padj)",
    auto_col_h_max: float = 7.0,
    max_ncols: int = 5,
) -> plt.Figure:
    """多组织 GO 富集分栏列表图。

    Parameters
    ----------
    data : DataFrame
        长表，每行一个 (tissue, direction, term)。必需列见下面各 ``*_col``。
        本函数只作图，**不做显著性筛选**——调用方先过滤好再传进来。
    direction_col : str
        富集方向列。默认两条方向，见 ``direction_order``。
    direction_order : sequence of str, optional
        方向渲染顺序（也是上下堆叠顺序）。默认取 ``data`` 中出现顺序。
    direction_colors : mapping, optional
        ``{direction: color}``；缺省用橙 / 蓝（避用纯红纯绿）。
    direction_labels : mapping, optional
        图例文字 ``{direction: label}``；为 ``None`` 时不画图例。
    top_n_per_dir : int
        每个 (tissue, direction) 最多画几个 term，按 −log10(padj) 取前 N。
    ncols : int, optional
        分栏数；``None`` 时按内容高度自动决定（见 ``auto_col_h_max``）。
    gene_max : int
        每行 term 下列几个基因符号，超出以 ``", ..."`` 收尾。
    tissue_order : sequence, optional
        组织排列顺序；缺省按 ``data`` 中首次出现顺序。
    tissue_label_map : mapping, optional
        组织显示名映射，如 ``{"lymphnode": "Lymph node"}``。
    use_icons : bool
        是否在组织名左侧画矢量图标（取 ``drawing_yh.icon`` 图标库，
        按组织名同名查找；缺失则跳过该图标，不影响其余排版）。
    icon_color : str
        图标主色；``tint_items`` 会按视觉主色分层染色。
    icon_dir : optional
        已弃用。早期调用方传 ``icon.ICON_DIR``；现统一走内置图标库，此参数被忽略。
    col_w_in : float
        每栏宽度（英寸）。文字换行宽度由此减去坐标区留白得到。
    gene_sep : str
        基因列分隔符。
    show_legend : bool
        是否在底部画方向图例。

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    字体：整图 8 pt(term 行与基因行同档)；无加粗。term 文字纯黑，基因行用方向色加深。
    整图尺寸由内容实测高度累加得到，不留多余空白。
    """
    need = [tissue_col, direction_col, term_col, genes_col, padj_col]
    missing = [c for c in need if c not in data.columns]
    if missing:
        raise KeyError(f"rescue_go_grid: data 缺少列 {missing}")

    df = data.copy()
    df["_neglog10p"] = -np.log10(
        pd.to_numeric(df[padj_col], errors="coerce").clip(lower=1e-300))
    df = df[np.isfinite(df["_neglog10p"])]
    if df.empty:
        raise ValueError("rescue_go_grid: 过滤后没有可绘制的行")

    dirs = list(direction_order) if direction_order else list(
        pd.unique(df[direction_col].astype(str)))
    colors = dict(direction_colors or {})
    for i, d in enumerate(dirs):
        colors.setdefault(d, ("#DD8452", "#4C72B0", "#55A868", "#8172B3")[i % 4])
    labels = direction_labels

    tissues = [t for t in (tissue_order or pd.unique(df[tissue_col].astype(str)))]
    tissues = [t for t in tissues if not df[df[tissue_col].astype(str) == t].empty]
    if not tissues:
        raise ValueError("rescue_go_grid: 没有组织可画")

    label_map = dict(tissue_label_map or {})
    text_w_in = max(0.7, col_w_in - _AX_PAD_L - _AX_PAD_R - 0.18)

    # ---- 预排版：每个组织的每行文字换行 + 行高，一次性算好 ----
    blocks: dict[str, dict[str, list[dict]]] = {}
    heights: dict[str, float] = {}
    for tis in tissues:
        per_dir: dict[str, list[dict]] = {}
        for d in dirs:
            sub = df[(df[tissue_col].astype(str) == tis)
                     & (df[direction_col].astype(str) == d)]
            if sub.empty:
                per_dir[d] = []
                continue
            sub = sub.sort_values("_neglog10p", ascending=False).head(top_n_per_dir)
            rows = []
            for _, r in sub.iterrows():
                term = str(r[term_col]).strip()
                lines = _wrap_to_width(term, text_w_in, DEFAULT_FONT_SIZE)
                genes = [g.strip() for g in str(r[genes_col]).split(gene_sep)
                         if g.strip()]
                shown = genes[:gene_max]
                gtxt = "(" + ", ".join(shown) + (
                    ", ..." if len(genes) > gene_max else "") + ")"
                glines = _wrap_to_width(gtxt, text_w_in, GENE_FONT_SIZE,
                                        fontstyle="italic")
                rows.append({
                    "lines": lines,
                    "gene_lines": glines,
                    "neg_log10_p": float(r["_neglog10p"]),
                    "h": _row_h_in(len(lines), len(glines)),
                })
            per_dir[d] = rows
        blocks[tis] = per_dir
        h = TITLE_STRIP_H_IN
        present = [d for d in dirs if per_dir[d]]
        h += sum(b["h"] for d in present for b in per_dir[d])
        if len(present) > 1:
            h += DIRECTION_GAP_IN * (len(present) - 1)
        heights[tis] = h

    # ---- 分栏：按高度降序装箱，尽量平衡 ----
    def _pack(nc: int) -> tuple[list[list[str]], float]:
        nc = max(1, min(nc, len(tissues)))
        contents: list[list[str]] = [[] for _ in range(nc)]
        running = [0.0] * nc
        for t in sorted(tissues, key=lambda x: -heights[x]):
            c = min(range(nc), key=lambda i: running[i])
            contents[c].append(t)
            running[c] += heights[t] + TISSUE_GAP_IN
        tallest = max(
            (sum(heights[t] for t in col)
             + TISSUE_GAP_IN * max(0, len(col) - 1)) for col in contents if col
        ) if any(contents) else 0.0
        return [c for c in contents if c], tallest

    if ncols is None:
        nc = max(1, min(max_ncols, max(1, int(np.ceil(len(tissues) / 3)))))
        cols, tallest = _pack(nc)
        while tallest > auto_col_h_max and nc < min(len(tissues), max_ncols):
            nc += 1
            cols, tallest = _pack(nc)
    else:
        nc = max(1, min(int(ncols), len(tissues)))
        cols, tallest = _pack(nc)

    ncols_eff = len(cols)
    content_h = tallest

    # ---- 画布尺寸：内容实测高 + 标题条 + x 轴条 + 图例条 ----
    top_pad = 0.26 if title else 0.10
    xaxis_strip_h = 0.44
    legend_h = 0.46 if (show_legend and labels) else 0.08
    fig_w = ncols_eff * col_w_in + (ncols_eff - 1) * COL_GAP_IN
    fig_h = top_pad + content_h + xaxis_strip_h + legend_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    if title:
        fig.text(0.5, 1 - (top_pad * 0.42) / fig_h, title,
                 ha="center", va="center",
                 fontsize=DEFAULT_FONT_SIZE, color="#000000")

    # 共享 x 范围：让各栏横条可比
    xmax = float(df["_neglog10p"].max()) * 1.05

    col_x = [i * (col_w_in + COL_GAP_IN) for i in range(ncols_eff)]

    # ---- 逐栏绘制 ----
    for c, col_tissues in enumerate(cols):
        ax_w_in = col_w_in - _AX_PAD_L - _AX_PAD_R
        n_gaps = max(0, len(col_tissues) - 1)
        col_h = sum(heights[t] for t in col_tissues)
        gap = TISSUE_GAP_IN
        if n_gaps:
            spare = content_h - col_h
            gap = max(TISSUE_GAP_IN, min(0.50, spare / n_gaps))

        y_cursor = fig_h - top_pad

        for tis in col_tissues:
            per_dir = blocks[tis]
            present = [d for d in dirs if per_dir[d]]
            cell_top = y_cursor

            # --- 组织标签（居中，可带矢量图标）---
            label = label_map.get(tis, tis)
            label_w = _measure_text_w([label], DEFAULT_FONT_SIZE)[0]

            icon = _load_tissue_icon(tis, icon_color) if use_icons else None
            icon_w = _ICON_W_IN * icon[1] if icon else _ICON_W_IN

            unit_w = label_w + (icon_w + _ICON_GAP_IN if icon else 0)
            center_x = col_x[c] + _AX_PAD_L + ax_w_in / 2
            left_x = center_x - unit_w / 2
            title_y = cell_top - TITLE_STRIP_H_IN * 0.45

            text_x = left_x
            if icon:
                items, _aspect = icon
                icon_ax = fig.add_axes([
                    left_x / fig_w,
                    (title_y - _ICON_W_IN / 2) / fig_h,
                    icon_w / fig_w,
                    _ICON_W_IN / fig_h,
                ])
                for pth, col in items:
                    icon_ax.add_patch(PathPatch(pth, facecolor=col,
                                                edgecolor="none", lw=0))
                icon_ax.set_xlim(0, _aspect)
                icon_ax.set_ylim(0, 1)
                icon_ax.set_axis_off()
                text_x = left_x + icon_w + _ICON_GAP_IN

            fig.text(text_x / fig_w, title_y / fig_h, label,
                     ha="left", va="center",
                     fontsize=DEFAULT_FONT_SIZE, color="#000000")

            y_sub = cell_top - TITLE_STRIP_H_IN

            for di, d in enumerate(present):
                rows = per_dir[d]
                blk_h = sum(b["h"] for b in rows)
                y_sub -= blk_h
                ax = fig.add_axes([
                    (col_x[c] + _AX_PAD_L) / fig_w,
                    y_sub / fig_h,
                    ax_w_in / fig_w,
                    blk_h / fig_h,
                ])
                _draw_rows(ax, rows, blk_h_in=blk_h,
                           bar_color=colors[d], bar_alpha=bar_alpha)
                ax.set_xlim(0, xmax)
                if di < len(present) - 1:
                    y_sub -= DIRECTION_GAP_IN

            y_cursor = cell_top - heights[tis] - gap

        # --- 每栏一条共享 x 轴（只画基线 + 刻度 + 轴名）---
        # 基线抬高：下方要留 xlabel 的高度，且必须在图例之上
        x_strip_y = legend_h + xaxis_strip_h * 0.62
        ax_x = fig.add_axes([
            (col_x[c] + _AX_PAD_L) / fig_w,
            x_strip_y / fig_h,
            ax_w_in / fig_w,
            0.001 / fig_h,
        ])
        ax_x.set_xlim(0, xmax)
        ax_x.set_yticks([])
        ax_x.set_ylim(0, 1)
        ax_x.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax_x.tick_params(axis="x", direction="out", length=3, pad=3,
                         labelsize=DEFAULT_FONT_SIZE)
        for sp in ("top", "left", "right"):
            ax_x.spines[sp].set_visible(False)
        ax_x.spines["bottom"].set_position(("outward", 0))
        if c == 0:   # 只最左栏写轴名；每栏都写会与相邻栏重叠
            ax_x.set_xlabel(xlabel, fontsize=DEFAULT_FONT_SIZE, labelpad=2)

    # ---- 底部图例：方向色块 ----
    if show_legend and labels:
        handles = [
            mpatches.Patch(facecolor=colors[d], alpha=0.45,
                           label=str(labels.get(d, d)))
            for d in dirs if labels.get(d)
        ]
        if handles:
            leg_ax = fig.add_axes([0.0, 0.02 / fig_h, 1.0,
                                   max(0.02, (legend_h - 0.06)) / fig_h])
            leg_ax.set_axis_off()
            _ncol = 2 if fig_w >= 9.0 else 1
            leg = leg_ax.legend(handles=handles, loc="center", ncol=_ncol,
                                frameon=False, handlelength=1.4,
                                handleheight=0.9, columnspacing=1.8,
                                fontsize=DEFAULT_FONT_SIZE)
            for t in leg.get_texts():
                t.set_color("#000000")

    return fig


def _draw_rows(ax, rows: list[dict], *, blk_h_in: float,
               bar_color, bar_alpha: float) -> None:
    """在一个坐标区内按英寸坐标自上而下画 term 行（横条 + term + 基因）。"""
    ax.set_ylim(blk_h_in, 0)          # y 单位 = 英寸，向下为正
    ax.set_yticks([])
    gene_color = _darken(bar_color)

    y = 0.0
    for r in rows:
        n_term = len(r["lines"])
        term_top = y + ROW_TOP_PAD_IN
        term_h = n_term * TERM_LINE_H_IN
        term_mid = term_top + term_h * 0.5

        ax.barh(term_mid, r["neg_log10_p"], height=BAR_H_IN,
                color=bar_color, alpha=bar_alpha, edgecolor="none", zorder=1)

        for i, line in enumerate(r["lines"]):
            ax.text(0.06, term_top + (i + 0.5) * TERM_LINE_H_IN, line,
                    va="center", ha="left",
                    color="#000000", fontsize=DEFAULT_FONT_SIZE, zorder=3)

        for i, line in enumerate(r["gene_lines"]):
            gy = term_top + term_h + (i + 0.5) * GENE_LINE_H_IN
            ax.text(0.06, gy, line, va="center", ha="left",
                    fontsize=GENE_FONT_SIZE, color=gene_color,
                    fontstyle="italic", zorder=3)

        y += r["h"]

    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)


def _bbox_in(fig, artist) -> Bbox:
    """调试辅助：返回 artist 在画布上的英寸 bbox。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = artist.get_window_extent(r)
    return Bbox.from_extents(bb.x0 / fig.dpi, bb.y0 / fig.dpi,
                             bb.x1 / fig.dpi, bb.y1 / fig.dpi)