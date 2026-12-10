"""Compartment / lineage UMAP 模板：虚线域轮廓 + 域内标签 + 右侧编号图例（带细胞数）。

对应视网膜报告的三联图第一张（Retina-choroid biological compartments）：
- 每个 compartment 用 gap-filled 虚线域圈住（`embedding_domain.draw_gapfilled_embedding_domains`）
- 域内侧放类名（位置由 `label_point_for_outline` 给出，必要时可用 `label_offsets` 微调）
- 右上/右侧竖排列出「1. Neuron (98,628)」，颜色与域同色
- 左下角 UMAP1/UMAP2 箭头键（`embedding.add_embedding_axes`），不显示刻度

2026-12-08 优化（用户令「优化模板 + 版面自动紧凑，参考点图模板」）：
1) **英寸预算版面**（照 dotplot 的 `_GRID_GAP_IN / _TEXT_PITCH_K` 思路）：
   图例带宽由**实测文字宽度**决定，标题/箭头键/边距按 8 pt 字高算，
   `figsize=None` 时各预算相加得最紧凑画布；给定 figsize 时按内容换算边距，
   不再用写死的 left/right/top/bottom 分数（旧版 right=0.70 固定留 30% 给图例，
   短标签时浪费、长标签时溢出）。
2) **`markers`**：每类别独立 marker，支持「同色系 + 形状区分亚型」。
3) **`label_numbers` / `number_stroke`**：质心编号标签 + 白描边，替代域内长类名
   （类别多、质心相近时长类名必然重叠）。
4) **`zorder_by_size`**：按细胞数从多到少绘制，稀有类压顶层不被大群盖住。
5) **`equal_aspect`**：按数据真实长宽比锁 axes，避免 UMAP 形状被拉扁。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from .embedding import add_embedding_axes
from .embedding_domain import draw_gapfilled_embedding_domains

DEFAULT_FONT_SIZE = 8

# 英寸预算（8 pt Arial）；与 dotplot 同一套思路：先算英寸再换 figure 分数
_TEXT_H_K = 1.30          # 单行文字含行距 ≈ font_pt * k / 72
_LEG_GAP_IN = 0.05        # 图例带与数据区之间的净间隙（0.10→0.05，实测同图省 0.05 in）
_LEG_ROW_K = 1.55         # 图例行距（含 marker 高度）× font/72
_PAD_IN = 0.06            # 画布四周最小净边距
_ARROW_IN = 0.42          # 左下箭头键占位（高度/宽度）
_MARK_MIN_IN = 0.10       # 图例 marker 占位宽
_LEG_COL_GAP_IN = 0.14    # 下方多列图例的列间净间隙


def _darken(color: str, f: float = 0.78) -> tuple[float, float, float]:
    r, g, b, _ = to_rgba(color)
    return (r * f, g * f, b * f)


def _text_w_in(text: str, font: int) -> float:
    """实测文字宽度（英寸）。用 TextPath 而非渲染器，可在建画布前调用。"""
    fp = FontProperties(family="Arial", size=font)
    try:
        return float(TextPath((0, 0), text, prop=fp).get_extents().width) / 72.0
    except Exception:
        return len(text) * font * 0.55 / 72.0


def _deoverlap_labels(fig, ax, texts, *, step_frac: float = 0.045, max_tries: int = 8) -> None:
    """标签重叠时沿 y 交替平移（数据坐标），直到 bbox 不再相交或达到上限。"""
    if len(texts) < 2:
        return
    y0, y1 = ax.get_ylim()
    step = (y1 - y0) * step_frac

    def _boxes():
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        return [t.get_window_extent(rend) for t in texts]

    for _ in range(max_tries):
        boxes = _boxes()
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if not boxes[i].overlaps(boxes[j]):
                    continue
                moved = True
                xj, yj = texts[j].get_position()
                nudge = step * (1 if j % 2 == 0 else -1)
                texts[j].set_position((xj, yj + nudge))
        if not moved:
            return


def compartment_umap(
    coords: np.ndarray,
    labels: Sequence[str],
    *,
    order: Sequence[str] | None = None,
    colors: Mapping[str, str] | None = None,
    ax=None,
    figsize: tuple[float, float] | None = None,
    point_size: float = 0.8,
    point_alpha: float = 0.75,
    label_offsets: Mapping[str, tuple[float, float]] | None = None,
    legend_title: str | None = None,
    counts: bool = True,
    label_counts: Mapping[str, int] | None = None,
    title: str | None = None,
    axis_labels: tuple[str, str] = ("UMAP 1", "UMAP 2"),
    corner_start: tuple[float, float] = (0.06, 0.05),
    max_label_inside: bool = True,
    draw_domains: bool = True,
    seed: int = 0,
    font: int = DEFAULT_FONT_SIZE,
    markers: Mapping[str, str] | None = None,
    label_numbers: bool = False,
    number_stroke: float = 2.6,
    number_cap_frac: float = 0.02,
    zorder_by_size: bool = False,
    equal_aspect: bool = False,
    plot_area_in: float | None = None,
    legend_pos: str = "right",
):
    """画 compartment/lineage 的 UMAP 域图。

    Parameters
    ----------
    coords : (n_cells, 2) 数组，UMAP/tSNE 坐标。
    labels : 每细胞所属 compartment（与 coords 同长）。
    order : 图例与配色顺序；缺省按出现频次降序。
    colors : compartment -> 十六进制颜色；缺省用 tab20。
    label_offsets : compartment -> (dx, dy) 数据坐标微调，用于避让。
    counts : 图例是否显示 ``(n=…)`` 细胞数。
    markers : compartment -> matplotlib marker；缺省全用圆点。
        用于「同色系深浅接近时靠形状区分亚型」。
    label_numbers : True 时域内/质心标 **1..N 编号**（与图例编号一致）而非长类名，
        配 ``number_stroke`` 白描边；类别多且质心相近时用它替代类名。
    number_cap_frac : 编号避让的最大位移（占数据跨度比例），防标签被推离真实位置。
    zorder_by_size : True 时按细胞数从多到少绘制，稀有类在最上层。
    equal_aspect : True 时按数据长宽比锁 axes，UMAP 形状不被拉扁。
    plot_area_in : 数据区目标边长（英寸）；``figsize=None`` 时用于定画布，缺省 3.4。
    legend_pos : 默认 ``"right"``（右侧单列，与视网膜/三物种亚型图一致）。
        可选 ``"bottom"`` / ``"bottom:N"`` 放下方 N 列，或 ``"auto"`` 按画布面积择优。
        **紧凑靠调 plot_area_in（面板边长），不靠搬图例**。

    返回 ``(fig, ax, info)``，``info`` 为 ``draw_gapfilled_embedding_domains`` 的返回字典；
    ``info["legend_layout"]`` 记录实际采用的排法与候选面积表，便于审计。
    """
    coords = np.asarray(coords, dtype=float)
    labels = np.asarray(labels).astype(str)
    if coords.shape[0] != labels.shape[0]:
        raise ValueError("coords 与 labels 长度不一致")

    if order is None:
        uniq, cnt = np.unique(labels, return_counts=True)
        order = [u for _, u in sorted(zip(cnt, uniq), reverse=True)]
    order = list(order)
    if colors is None:
        cmap = plt.get_cmap("tab20")
        colors = {lab: cmap(i % 20) for i, lab in enumerate(order)}

    n_of = {lab: (int(label_counts[lab]) if label_counts else int((labels == lab).sum()))
            for lab in order}
    leg_texts = [f"{i}. {lab}" + (f" ({n_of[lab]:,})" if counts else "")
                 for i, lab in enumerate(order, start=1)]

    # ---- 英寸预算：图例带宽 / 标题高 / 箭头键 / 边距 ----
    text_h = font / 72.0 * _TEXT_H_K
    # 图例带宽必须含 handle（默认 handlelength=2.0 em）与 handletextpad（0.6 em），
    # 否则预算宽度小于实际 legend 宽度 → 图例溢出画布、save 时 tight bbox 反把画布撑宽
    # （实测：只算文字宽时右边距 -0.165 in）。
    _HANDLE_IN = (2.0 + 0.6) * font / 72.0
    leg_w = max((_text_w_in(t, font) for t in leg_texts), default=0.8) \
        + _HANDLE_IN + 0.06
    if legend_title:
        leg_w = max(leg_w, _text_w_in(legend_title, font) + 0.06)
    leg_h = len(order) * font / 72.0 * _LEG_ROW_K
    title_h = text_h + 0.02 if title else 0.0
    side_in = plot_area_in or 3.4
    if equal_aspect and np.ptp(coords[:, 0]) > 0:
        ratio = float(np.ptp(coords[:, 1]) / np.ptp(coords[:, 0]))
        area_w, area_h = side_in, side_in * ratio
    else:
        area_w = area_h = side_in
    # 数据区只需装下箭头键。右侧单列图例的高度由 content_h 直接容纳（见 _budget），
    # 不再把面板高度撑到图例那么高——那会让方形面板变形、且制造无谓空白。
    area_h = max(area_h, _ARROW_IN + 0.3)

    left_in = _PAD_IN + 0.10
    bottom_in = _PAD_IN + _ARROW_IN * 0.55

    # ---- 自动紧凑版面：枚举图例排法，取画布面积最小者 ----
    # 右侧单列在类别少时会留下「图例下方整列空白」（实测 TMS 5 类占画布 21%）；
    # 下方多列在类别多时又会把画布撑宽。故按面积择优，不靠人工逐图调。
    def _budget(ncol: int, side: str):
        nrow = int(np.ceil(len(order) / ncol))
        col_w = max((_text_w_in(t, font) for t in leg_texts), default=0.8) \
            + _HANDLE_IN + 0.06
        if legend_title:
            col_w = max(col_w, _text_w_in(legend_title, font) + 0.06)
        lw = ncol * col_w + (ncol - 1) * _LEG_COL_GAP_IN
        lh = nrow * font / 72.0 * _LEG_ROW_K + (text_h if legend_title else 0.0)
        if side == "right":
            w = left_in + area_w + _LEG_GAP_IN + lw + _PAD_IN
            h = bottom_in + max(area_h, lh - title_h) + title_h + _PAD_IN
        else:
            w = left_in + max(area_w, lw) + _PAD_IN
            h = bottom_in + area_h + title_h + _LEG_GAP_IN + lh + _PAD_IN
        return w, h, lw, lh, ncol, nrow

    cands = []
    if legend_pos in ("auto", "right"):
        cands.append(("right", *_budget(1, "right")))
    if legend_pos.startswith("bottom") or legend_pos == "auto":
        forced = None
        if ":" in legend_pos:
            forced = int(legend_pos.split(":")[1])
        for nc in ([forced] if forced else range(1, min(len(order), 4) + 1)):
            cands.append((f"bottom:{nc}", *_budget(nc, "bottom")))
    if not cands:
        raise ValueError(f"legend_pos 无法识别: {legend_pos!r}")
    cands.sort(key=lambda c: c[1] * c[2])
    chosen, content_w, content_h, leg_w, leg_h, leg_ncol, leg_nrow = cands[0]
    leg_side = "right" if chosen == "right" else "bottom"
    layout_report = [{"pos": c[0], "area_in2": round(c[1] * c[2], 3)} for c in cands]
    # 下方图例必须占住 bottom 带，否则面板会压在图例上（实测 Developing_B 岛被图例盖住）
    if leg_side == "bottom":
        bottom_in = _PAD_IN + leg_h + _LEG_GAP_IN
        content_h = bottom_in + area_h + title_h + _PAD_IN

    created = ax is None
    if created:
        fw, fh = figsize if figsize else (content_w, content_h)
        # 给定 figsize 也不许缩到装不下内容
        fw, fh = max(fw, content_w), max(fh, content_h)
        fig, ax = plt.subplots(figsize=(fw, fh))
    else:
        fig = ax.figure
        fw, fh = fig.get_size_inches()
    ax.set_position([left_in / fw, bottom_in / fh, area_w / fw, area_h / fh])

    draw_seq = sorted(order, key=lambda s: -n_of[s]) if zorder_by_size else order
    for zi, lab in enumerate(draw_seq):
        m = labels == lab
        ax.scatter(coords[m, 0], coords[m, 1], s=point_size,
                   c=[to_rgba(colors[lab])], linewidths=0, alpha=point_alpha,
                   marker=(markers or {}).get(lab, "o"),
                   rasterized=True, zorder=2 + zi)

    # 数据填满面板：matplotlib 默认留 5% 边距，equal_aspect=False 时上下左右各浪费 ~9%
    # （实测 x/y 各 9.1% 死区）。这里改成数据范围 + 1.5% 留白，点不会被轴边裁掉半颗。
    _pad = 0.015
    for _d, _set in ((0, ax.set_xlim), (1, ax.set_ylim)):
        _lo, _hi = float(coords[:, _d].min()), float(coords[:, _d].max())
        _r = _hi - _lo
        if _r > 0:
            _set(_lo - _r * _pad, _hi + _r * _pad)

    info = (
        draw_gapfilled_embedding_domains(
            ax, coords, labels, order=order, colors=colors, seed=seed)
        if draw_domains else {}
    )

    offsets = label_offsets or {}
    if max_label_inside or label_numbers:
        anchors, texts = [], []
        for i, lab in enumerate(order, start=1):
            if lab in info:
                px, py = info[lab].label_point
            elif not draw_domains:
                m = labels == lab
                if not m.any():
                    continue
                px, py = coords[m, 0].mean(), coords[m, 1].mean()
            else:
                continue
            dx, dy = offsets.get(lab, (0.0, 0.0))
            anchors.append((px + dx, py + dy))
            if label_numbers:
                import matplotlib.patheffects as pe
                t = ax.text(px + dx, py + dy, str(i), fontsize=font, color="black",
                            ha="center", va="center", zorder=41,
                            path_effects=[pe.withStroke(linewidth=number_stroke,
                                                        foreground="white")])
            else:
                t = ax.annotate(
                    lab, xy=(px + dx, py + dy), ha="center", va="center",
                    fontsize=font, color=_darken(colors[lab]), zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.55),
                )
            texts.append(t)
        if label_numbers and len(texts) > 1:
            # 编号避让：先按 number_cap_frac 上限微调；若 bbox 仍相交则逐步放宽上限，
            # 直到实测无重叠（自动收紧/放宽，不写死单一上限）。
            pos = np.array(anchors, dtype=float)
            span = float(np.ptp(coords, axis=0).max())
            base_cap = number_cap_frac * span
            # need 必须按**实测文字像素尺寸**换算成数据单位，不能写死比例——
            # 写死 0.03*span 时 3/9/13 号实测仍重叠 4.5/5.9 px²（2026-12-08 实测）
            fig.canvas.draw()
            _rend = fig.canvas.get_renderer()
            _b = texts[0].get_window_extent(_rend)
            _inv = ax.transData.inverted()
            _p0 = _inv.transform((_b.x0, _b.y0))
            _p1 = _inv.transform((_b.x1, _b.y1))
            need = 1.45 * max(abs(_p1[0] - _p0[0]), abs(_p1[1] - _p0[1]))
            # cap 下限 = need：否则三个点挤在一起时"推开"与"夹回"互相打架，
            # 实测会残留 1.3 px² 重叠（2026-12-08）
            base_cap = max(base_cap, need)

            def _run(cap: float) -> None:
                for _ in range(200):
                    moved = False
                    for i in range(len(pos)):
                        for j in range(i + 1, len(pos)):
                            d = pos[j] - pos[i]
                            dist = float(np.hypot(*d))
                            if dist < need:
                                push = (need - dist) / 2 * d / (dist + 1e-9)
                                pos[i] -= push
                                pos[j] += push
                                moved = True
                    off = pos - np.array(anchors)
                    norm = np.hypot(off[:, 0], off[:, 1])
                    over = norm > cap
                    pos[over] = np.array(anchors)[over] + off[over] * (cap / norm[over])[:, None]
                    if not moved:
                        break

            def _n_overlaps() -> int:
                for t, (x, y) in zip(texts, pos):
                    t.set_position((x, y))
                fig.canvas.draw()
                rend = fig.canvas.get_renderer()
                boxes = [t.get_window_extent(rend) for t in texts]
                return sum(1 for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                           if boxes[i].overlaps(boxes[j]))

            for mult in (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0):
                _run(base_cap * mult)
                if _n_overlaps() == 0:
                    break
            for t, (x, y) in zip(texts, pos):
                t.set_position((x, y))
        elif len(texts) > 1:
            _deoverlap_labels(fig, ax, texts)

    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    add_embedding_axes(fig, axis_labels, start=corner_start, font=font)

    # 编号图例（数字 + 名称 + 细胞数）；位置由上面的面积择优决定，带宽含 handle
    handles = []
    for i, lab in enumerate(order, start=1):
        handles.append(ax.scatter([], [], s=30, c=[to_rgba(colors[lab])],
                                  marker=(markers or {}).get(lab, "o"),
                                  linewidths=0, label=leg_texts[i - 1]))
    if leg_side == "right":
        leg_x = (left_in + area_w + _LEG_GAP_IN) / fw
        leg_y = 1.0 - (title_h + _PAD_IN) / fh
        leg_loc = "upper left"
    else:
        # 下方：左缘与数据区对齐（多列时按实测总宽居中于数据区）
        leg_x = (left_in + max(0.0, (area_w - leg_w) / 2.0)) / fw
        leg_y = (bottom_in + _LEG_GAP_IN + leg_h) / fh
        leg_loc = "lower left"
    leg = fig.legend(handles=handles, loc=leg_loc, bbox_to_anchor=(leg_x, leg_y),
                     frameon=False, fontsize=font, labelspacing=0.45,
                     handletextpad=0.6, title=legend_title, borderaxespad=0.0,
                     ncol=leg_ncol, columnspacing=_LEG_COL_GAP_IN * 72.0 / font,
                     title_fontsize=font if legend_title else None)
    for t in leg.get_texts():
        t.set_color("black")

    if title:
        ax.set_title(title, fontsize=font, pad=2)
    info = dict(info) if isinstance(info, dict) else {}
    info["legend_layout"] = {"chosen": chosen, "ncol": leg_ncol, "nrow": leg_nrow,
                             "canvas_in": (round(fw, 3), round(fh, 3)),
                             "candidates": layout_report}
    return fig, ax, info