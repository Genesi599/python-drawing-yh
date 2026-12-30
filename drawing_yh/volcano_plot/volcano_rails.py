"""Volcano plot with per-direction gene rails — drawing-yh template.

定稿版式（2026-10-25 视网膜 RPE aging DEG 实测定稿，用户确认）：
- x = effect（log2FC 等），左负右正；y = −log10(p/FDR)，连续轴；
- 阈值：水平 p 虚线 + 两侧 |effect| 竖虚线，**阈值线绘制在散点之上**（zorder 可调）；
- 配色：双向 diverging——负向冷色阶、正向暖色阶，**散点与侧栏色块共用同一取色函数**，
  颜色深浅编码 |effect|（离散分档，比连续渐变易分辨）；
- 侧栏：上/下调各取 top-N（默认 20）有标准符号的基因，**按 |effect| 降序**自上而下；
  每行 = 正方形色块 + 基因名；引线 = 等长水平短横线 + 斜线直达数据点（同色虚线）；
- 侧栏整体位于 p 阈值线之上，避免末行压线；
- 机械审计：文字两两不重叠、不出画布、色块与文字不交叠。

典型用法
--------
>>> from drawing_yh.volcano_plot import volcano_with_gene_rails
>>> fig, ax, plotted = volcano_with_gene_rails(
...     df, x="log2FC", y="padj", label_col="gene", fc_cutoff=0.25, p_cutoff=0.05,
...     xlabel="Old vs Young log2FC", ylabel="−log10(FDR)",
... )
>>> save_fig(fig, "deg_volcano.pdf", also=(".png", ".svg"))
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib
import matplotlib.transforms as mtransforms
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["volcano_with_gene_rails"]

_UNANNOTATED_PREFIXES = ("ENSMFAG", "ENSMUSG", "ENSG", "ENSMMUG", "LOC")


def _looks_unannotated(name: str) -> bool:
    return str(name).startswith(_UNANNOTATED_PREFIXES)


def _to_neglog10(values: np.ndarray) -> np.ndarray:
    """raw p (0-1) → −log10(p)；已是 −log10 值则原样返回。"""
    finite = values[np.isfinite(values)]
    if finite.size and finite.max() <= 1.0 and finite.min() >= 0.0:
        return -np.log10(np.clip(values, 1e-300, None))
    return values


def _elbow(x_chip, y_row, x_elbow, y_elbow, x_point, y_point) -> MplPath:
    return MplPath(
        [(x_chip, y_row), (x_elbow, y_elbow), (x_point, y_point)],
        [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO],
    )


def volcano_with_gene_rails(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    label_col: Optional[str] = None,
    p_cutoff: float = 0.05,
    fc_cutoff: float = 0.25,
    top_per_direction: int = 20,
    rank_by: str = "effect",
    significance_exponent: float = 1.0,
    label_wrap: Optional[int] = None,
    up_cmap: Sequence[str] = ("#F8C9C2", "#7E0A02"),
    down_cmap: Sequence[str] = ("#BDD9F0", "#05264A"),
    weak_color: str = "#BDBDBD",
    level_edges: Optional[Sequence[float]] = None,
    level_shades: Sequence[float] = (0.16, 0.38, 0.60, 0.80, 1.0),
    figsize: tuple = (6.89, 3.90),
    chip_size_pt2: float = 21,
    label_gap_frac: float = 0.030,
    leader_stub_frac: float = 0.085,
    leader_lw: float = 0.75,
    leader_alpha: float = 0.70,
    threshold_lw: float = 0.8,
    threshold_color: str = "#333333",
    threshold_zorder: float = 4.5,
    rail_bottom_pad_frac: float = 0.025,
    legend: bool = True,
    legend_ncol: int = 4,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    xlim_pad: float = 1.36,
    height_pad: float = 1.04,
    rail_xmax: Optional[float] = None,
    audit: bool = True,
    ax=None,
    mark_col: Optional[str] = None,
    mark_values: Optional[Sequence[str]] = None,
    mark_edge_color: str = "#333333",
    mark_lw: float = 0.6,
    mark_scale: float = 2.1,
    mark_label: Optional[str] = None,
    label_by_col: Optional[str] = None,
    label_per_group: Optional[int] = None,
    label_values: Optional[Sequence[str]] = None,
    label_by_direction: bool = False,
    chip_shape_col: Optional[str] = None,
    chip_shape_markers: Optional[dict] = None,
    chip_group_order: Optional[Sequence[str]] = None,
    fill_col: Optional[str] = None,
    open_values: Optional[Sequence[str]] = None,
    open_edge_lw: float = 1.1,
    open_label: Optional[str] = None,
    shape_col: Optional[str] = None,
    shape_markers: Optional[dict] = None,
):
    """Draw a volcano with square log-FC chips + leader lines on both rails.

    Parameters
    ----------
    df : DataFrame
        必含 ``x``、``y``；``label_col`` 给出基因/feature 名（缺省用索引）。
    x : str
        effect 列（log2FC 等）。
    y : str
        p / FDR 列；自动识别 raw p 或 −log10 值。
    label_col : str | None
        名称列。以 ENSMFAG/ENSG/LOC 等开头的视为未注释，只画点不标注。
    p_cutoff, fc_cutoff : float
        判定阈值；同时满足才算显著（决定配色与是否可标注）。
    top_per_direction : int
        上、下调各标注多少个基因。
    label_wrap : int | None
        标签折行宽度（字符）。``None`` = 不折行；给值时用 textwrap 在词/分隔符处折行，
        使完整名称可显示而不被截断。
    rank_by : {"effect", "combined"}
        名单排序依据：``effect`` = 仅按 |effect| 降序（默认，向后兼容）；
        ``combined`` = 按 |effect| × −log10(p) 降序，同时兼顾效应量与显著性。
    significance_exponent : float
        Used only with ``rank_by="combined"``. Display score is
        ``|effect| * (-log10(p))**significance_exponent``. Default 1.0 preserves
        existing ranking; values above 1 give statistical significance more weight.
    level_edges : Sequence[float] | None
        |effect| 分档边界；缺省按 ``fc_cutoff`` 到数据最大 |effect| 等分 4 段。
    level_shades : Sequence[float]
        各档在色阶上的位置（0=最浅，1=最深），档位越高越深。
    figsize : tuple
        默认双栏 6.89 × 3.90 in（8 pt 文本下 20+20 标签的最小高度）。
    label_gap_frac : float
        色块中心到基因名锚点的水平间距，按 ``rail_xmax``（未指定时为数据最大
        |effect|）的比例计。默认 0.030 保持原布局；紧凑小图可适当增大，使文字
        与色块边缘之间留出可见白隙而不改变字号或基因位置。

    Returns
    -------
    (fig, ax, plotted) : (Figure, Axes, DataFrame)
        ``plotted`` 为图上实际绘制的逐基因表（含 direction/passes/labelled 等列）。
    """
    data = df.copy()
    if label_col is None:
        data["_label"] = data.index.astype(str)
        label_col = "_label"

    effect = pd.to_numeric(data[x], errors="coerce").to_numpy(dtype=float)
    pvals = pd.to_numeric(data[y], errors="coerce").to_numpy(dtype=float)
    yvals = _to_neglog10(pvals)

    plotted = pd.DataFrame(
        {
            "feature": data[label_col].astype(str),
            "effect": effect,
            "neglog10_p": yvals,
        }
    ).dropna(subset=["effect", "neglog10_p"])
    # 透传类别标记列（mark_col）到 plotted，供空心圈标记使用
    if fill_col is not None and fill_col in data.columns:
        plotted[fill_col] = data.loc[plotted.index, fill_col].astype(str).to_numpy()
    if shape_col is not None and shape_col in data.columns:
        plotted[shape_col] = data.loc[plotted.index, shape_col].astype(str).to_numpy()
    if mark_col is not None and mark_col in data.columns:
        plotted[mark_col] = data.loc[plotted.index, mark_col].astype(str).to_numpy()
    plotted["abs_effect"] = plotted["effect"].abs()
    plotted["passes_threshold"] = (
        (plotted["neglog10_p"] >= -np.log10(p_cutoff))
        & (plotted["abs_effect"] >= fc_cutoff)
    )
    plotted["direction"] = np.select(
        [~plotted["passes_threshold"], plotted["effect"].lt(0)],
        ["down", "down"],
        default="up",
    )
    plotted.loc[~plotted["passes_threshold"], "direction"] = "below"
    plotted["has_symbol"] = ~plotted["feature"].map(_looks_unannotated)

    max_abs = float(plotted["abs_effect"].max()) if len(plotted) else fc_cutoff * 2
    if level_edges is None:
        span = max(max_abs - fc_cutoff, 1e-9)
        level_edges = [fc_cutoff] + [fc_cutoff + span * q for q in (0.2, 0.4, 0.6, 0.8)]
    level_edges = list(level_edges)
    shades = np.asarray(level_shades, dtype=float)

    cmaps = {
        "up": LinearSegmentedColormap.from_list("volcano_up", list(up_cmap)),
        "down": LinearSegmentedColormap.from_list("volcano_down", list(down_cmap)),
    }

    def colour_for(direction: str, abs_effect: float):
        level = int(np.digitize(abs_effect, level_edges[1:]))
        level = max(0, min(level, len(shades) - 1))
        return shades[level], cmaps[direction](float(shades[level]))

    # 名单排序：默认按 |effect|；combined = |effect| × −log10(p)，兼顾效应量与显著性
    if rank_by == "combined":
        if not np.isfinite(significance_exponent) or significance_exponent <= 0:
            raise ValueError("significance_exponent must be finite and > 0")
        plotted["rank_score"] = (
            plotted["abs_effect"]
            * plotted["neglog10_p"].clip(lower=1e-12).pow(float(significance_exponent))
        )
        rank_col = "rank_score"
    else:
        rank_col = "abs_effect"
    labelled_names: list[str] = []
    if label_by_col is not None and label_per_group and label_by_col in plotted.columns:
        # 按类别各取 top-N（不分方向），例如内源 top5 + 外源 top5
        base_sel = plotted[plotted["passes_threshold"] & plotted["has_symbol"]]
        if label_values:
            base_sel = base_sel[base_sel[label_by_col].astype(str).isin([str(v) for v in label_values])]
        keys = [label_by_col] if not label_by_direction else ["direction", label_by_col]
        sel = (base_sel.sort_values(rank_col, ascending=False)
               .groupby(keys, group_keys=False).head(int(label_per_group)))
        labelled_names = sel["feature"].tolist()
    else:
        for direction in ("up", "down"):
            sel = plotted[
                plotted["passes_threshold"] & plotted["has_symbol"] & plotted["direction"].eq(direction)
            ].nlargest(top_per_direction, rank_col)
            labelled_names.extend(sel["feature"].tolist())
    plotted["labelled"] = plotted["feature"].isin(labelled_names)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # --- 散点 ---
    below = plotted[plotted["direction"].eq("below")]
    if not below.empty:
        ax.scatter(
            below["effect"], below["neglog10_p"], s=6, marker="o", color=weak_color,
            alpha=0.40, edgecolor="none", zorder=2, rasterized=True,
        )
    for direction in ("down", "up"):
        part = plotted[plotted["direction"].eq(direction)]
        if part.empty:
            continue
        colors = [colour_for(direction, a)[1] for a in part["abs_effect"].to_numpy()]
        if shape_col is not None and shape_col in part.columns and shape_markers:
            cats = part[shape_col].astype(str)
            # 实心/空心拆分：fill_col 命中 open_values 的点画空心（候选命名）
            if fill_col is not None and fill_col in part.columns:
                oflag = part[fill_col].astype(str)
                ov = set(open_values) if open_values else None
                open_mask = oflag.isin(ov).to_numpy() if ov else (oflag.str.len() > 0).to_numpy()
            else:
                open_mask = np.zeros(len(part), dtype=bool)
            for cat, mk in shape_markers.items():
                m = cats.eq(str(cat)).to_numpy()
                if not m.any():
                    continue
                solid = m & ~open_mask
                if solid.any():
                    ax.scatter(
                        part.loc[solid, "effect"], part.loc[solid, "neglog10_p"], s=18, marker=mk,
                        c=[c for c, keep in zip(colors, solid) if keep],
                        alpha=0.95, edgecolor="white", linewidth=0.3, zorder=3,
                    )
                hollow = m & open_mask
                if hollow.any():
                    ax.scatter(
                        part.loc[hollow, "effect"], part.loc[hollow, "neglog10_p"], s=22, marker=mk,
                        facecolors="none",
                        edgecolors=[c for c, keep in zip(colors, hollow) if keep],
                        linewidths=open_edge_lw, alpha=0.95, zorder=3.1,
                    )
        else:
            ax.scatter(
                part["effect"], part["neglog10_p"], s=16, marker="o", c=colors,
                alpha=0.95, edgecolor="white", linewidth=0.3, zorder=3,
            )
        # 类别标记：mark_col 命中 mark_values 的显著点叠加空心圈（不改方向配色）
        if mark_col is not None and mark_col in part.columns:
            mv = set(mark_values) if mark_values else None
            flag = part[mark_col].astype(str)
            mask = flag.isin(mv) if mv else (flag.str.len() > 0) & (flag.ne("nan"))
            if mask.any():
                ax.scatter(
                    part.loc[mask, "effect"], part.loc[mask, "neglog10_p"],
                    s=16 * mark_scale, marker="o", facecolors="none",
                    edgecolors=mark_edge_color, linewidths=mark_lw, zorder=4.2,
                )

    # --- 阈值线（置顶）---
    fdr_y = -np.log10(p_cutoff)
    ax.axhline(fdr_y, color=threshold_color, linewidth=threshold_lw,
               linestyle=(0, (4, 3)), zorder=threshold_zorder)
    for threshold in (-fc_cutoff, fc_cutoff):
        ax.axvline(threshold, color=threshold_color, linewidth=threshold_lw,
                   linestyle=(0, (4, 3)), zorder=threshold_zorder)

    data_xmax = max(float(plotted["abs_effect"].max()), fc_cutoff * 1.2)
    # Optional fixed rail geometry for multi-panel figures: all panels can place
    # their coloured chips/text columns at the same x coordinate even when their
    # observed effect ranges differ. Default None keeps every existing panel
    # geometry unchanged. The value must cover the actual data range.
    if rail_xmax is not None and float(rail_xmax) < data_xmax:
        raise ValueError(f"rail_xmax={rail_xmax} is smaller than panel data range {data_xmax}")
    x_max = float(rail_xmax) if rail_xmax is not None else data_xmax
    y_max = max(float(plotted["neglog10_p"].max()), -np.log10(p_cutoff) * 3)
    ax.set_xlim(-x_max * xlim_pad, x_max * xlim_pad)
    ax.set_ylim(0, y_max * height_pad)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or f"−log10({y})")

    # --- 阈值标注 ---
    fdr_label = ax.annotate(
        f"FDR = {p_cutoff:g}", xy=(0.0, fdr_y), xytext=(0, 11),
        textcoords="offset points", ha="center", va="bottom", zorder=9,
    )
    fdr_label.set_fontsize(plt.rcParams.get("font.size", 8))
    import matplotlib.patheffects as pe

    fdr_label.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
    fc_label = ax.annotate(
        f"|{x}| = {fc_cutoff:g}", xy=(fc_cutoff, y_max * 0.86), xytext=(3, 0),
        textcoords="offset points", ha="left", va="center", zorder=9,
    )
    fc_label.set_fontsize(plt.rcParams.get("font.size", 8))

    # --- 侧栏：正方色块 + 基因名 + 等长短横线接斜线 ---
    chip_side_px = float(np.sqrt(chip_size_pt2)) * fig.dpi / 72.0
    chip_half_px = chip_side_px / 2.0
    chip_base = x_max * 1.055
    gap = x_max * label_gap_frac
    y_top = y_max * 0.985
    y_bottom = max(fdr_y + y_max * rail_bottom_pad_frac, fdr_y * 1.02)

    texts: list = []
    chip_boxes: list = []
    for direction, side in (("up", 1), ("down", -1)):
        # rail 纵向顺序与选人规则保持一致（combined 时按 rank_score，否则按 |effect|）
        rows = plotted[plotted["labelled"] & plotted["direction"].eq(direction)]
        if chip_shape_col is not None and chip_shape_col in rows.columns:
            order = list(chip_group_order) if chip_group_order else []
            rows = rows.assign(
                _grp_order=rows[chip_shape_col].astype(str).map(
                    {v: i for i, v in enumerate(order)}).fillna(len(order))
            ).sort_values(["_grp_order", rank_col], ascending=[True, False])
        else:
            rows = rows.sort_values(rank_col, ascending=False)
        if rows.empty:
            continue
        if label_wrap:
            import textwrap
            n_lines = np.array([
                max(1, len(textwrap.wrap(str(f), width=label_wrap, break_long_words=True,
                                         break_on_hyphens=True)))
                for f in rows["feature"]
            ], dtype=float)
            weights = n_lines / n_lines.sum()
            mids = np.cumsum(weights) - weights / 2.0
            slots = y_top + mids * (y_bottom - y_top)
        else:
            slots = np.linspace(y_top, y_bottom, len(rows))
        xs = np.full(len(rows), chip_base * side)
        faces = [colour_for(direction, a)[1] for a in rows["abs_effect"].to_numpy()]
        if chip_shape_col is not None and chip_shape_markers and chip_shape_col in rows.columns:
            cats = rows[chip_shape_col].astype(str).to_numpy()
            for cat, mk in chip_shape_markers.items():
                m = cats == str(cat)
                if not m.any():
                    continue
                if fill_col is not None and fill_col in rows.columns:
                    oflag = rows[fill_col].astype(str).to_numpy()
                    ov = set(open_values) if open_values else None
                    opn = np.isin(oflag, list(ov)) if ov else np.array([len(str(x)) > 0 for x in oflag])
                else:
                    opn = np.zeros(len(rows), dtype=bool)
                solid_m = m & ~opn
                if solid_m.any():
                    ax.scatter(np.asarray(xs)[solid_m], np.asarray(slots)[solid_m], marker=mk,
                               s=chip_size_pt2, c=[f for f, keep in zip(faces, solid_m) if keep],
                               edgecolor="#333333", linewidth=0.35, zorder=6, clip_on=False)
                hollow_m = m & opn
                if hollow_m.any():
                    ax.scatter(np.asarray(xs)[hollow_m], np.asarray(slots)[hollow_m], marker=mk,
                               s=chip_size_pt2, facecolors="none",
                               edgecolors=[f for f, keep in zip(faces, hollow_m) if keep],
                               linewidths=open_edge_lw, zorder=6, clip_on=False)
        else:
            ax.scatter(xs, slots, marker="s", s=chip_size_pt2, c=faces,
                       edgecolor="#333333", linewidth=0.35, zorder=6, clip_on=False)
        for x_c, slot_y in zip(xs, slots):
            px, py = ax.transData.transform((float(x_c), float(slot_y)))
            chip_boxes.append(mtransforms.Bbox.from_extents(
                px - chip_half_px, py - chip_half_px, px + chip_half_px, py + chip_half_px))
        x_text = (chip_base + gap) * side
        for row, slot_y, face in zip(rows.itertuples(index=False), slots, faces):
            shown = row.feature
            if label_wrap:
                import textwrap
                shown = "\n".join(textwrap.wrap(str(row.feature), width=label_wrap,
                                                 break_long_words=True, break_on_hyphens=True)) or shown
            texts.append(ax.text(
                x_text, slot_y, shown,
                ha="left" if side > 0 else "right", va="center",
                fontsize=plt.rcParams.get("font.size", 8), clip_on=False, zorder=7,
            ))
            x_elbow = (chip_base - leader_stub_frac * x_max) * side
            ax.add_artist(PathPatch(
                _elbow(chip_base * side, slot_y, x_elbow, slot_y, row.effect, row.neglog10_p),
                facecolor="none", edgecolor=face,
                linewidth=leader_lw, linestyle=(0, (3.0, 2.0)), alpha=leader_alpha,
                zorder=1.5, clip_on=False, capstyle="round", joinstyle="round",
            ))

    # --- 图例 ---
    if legend:
        counts = plotted["direction"].value_counts()
        handles = [
            Line2D([0], [0], marker="o", linestyle="none", markersize=4.6,
                   markerfacecolor=cmaps["down"](0.65), markeredgecolor="white"),
            Line2D([0], [0], marker="o", linestyle="none", markersize=4.6,
                   markerfacecolor=cmaps["up"](0.65), markeredgecolor="white"),
            Line2D([0], [0], marker="o", linestyle="none", markersize=4.6,
                   markerfacecolor=weak_color, markeredgecolor="white"),
        ]
        handles.append(tuple(
            Line2D([0], [0], marker="s", linestyle="none", markersize=4.2,
                   markerfacecolor=cmaps["up"](s), markeredgecolor="#333333",
                   markeredgewidth=0.35)
            for s in (float(shades[0]), float(shades[len(shades) // 2]), float(shades[-1]))
        ))
        labels = [
            f"down (n={int(counts.get('down', 0))})",
            f"up (n={int(counts.get('up', 0))})",
            f"below threshold (n={int(counts.get('below', 0))})",
            f"chip colour = |{x}| (low to high)",
        ]
        if fill_col is not None and open_label:
            handles.append(Line2D([0], [0], marker="o", linestyle="none", markersize=6.4,
                                  markerfacecolor="none", markeredgecolor="#666666",
                                  markeredgewidth=open_edge_lw))
            labels.append(open_label)
        if shape_col is not None and shape_markers:
            for cat, mk in shape_markers.items():
                handles.append(Line2D([0], [0], marker=mk, linestyle="none", markersize=5.4,
                                      markerfacecolor="#BDBDBD", markeredgecolor="white"))
                labels.append(str(cat))
        if mark_col is not None and mark_label:
            handles.append(Line2D([0], [0], marker="o", linestyle="none", markersize=6.2,
                                  markerfacecolor="none", markeredgecolor=mark_edge_color,
                                  markeredgewidth=mark_lw * 1.6))
            labels.append(mark_label)
        ax.legend(handles=handles, labels=labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.115), ncol=legend_ncol, frameon=False,
                  handletextpad=0.4, columnspacing=1.1)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.45, alpha=0.9, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.070, right=0.992, top=0.992, bottom=0.190)

    # --- 机械审计 ---
    if audit:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [(t, t.get_window_extent(renderer=renderer)) for t in texts]
        overlaps = [
            (a.get_text(), b.get_text())
            for i, (a, ab) in enumerate(boxes)
            for b, bb in boxes[i + 1:]
            if ab.overlaps(bb)
        ]
        outside = sum(
            1 for _, bb in boxes
            if bb.x0 < fig.bbox.x0 or bb.y0 < fig.bbox.y0
            or bb.x1 > fig.bbox.x1 or bb.y1 > fig.bbox.y1
        )
        chip_overlaps = sum(
            1 for t in texts
            for cb in chip_boxes
            if t.get_window_extent(renderer=renderer).overlaps(cb)
        )
        print(f"[volcano_with_gene_rails] overlap={len(overlaps)} outside={outside} "
              f"chip_text={chip_overlaps} labels={len(texts)}")
        if overlaps or outside or chip_overlaps:
            raise RuntimeError(
                f"volcano_with_gene_rails layout audit failed: "
                f"overlap={overlaps[:5]} outside={outside} chip_text={chip_overlaps}"
            )

    return fig, ax, plotted
