"""三段式关联图：全量色带枢纽 → 左侧 top-N 放大块 → 右侧富集棒棒糖。

构图来源：betaine Fig E/F 复刻（骨髄微环境项目 `metab_dpmp_pathway_link` 定型的写法）。

版面逻辑
--------
    [ρ 色标]  [top-N 名 + 色块]  ◀ 三段式 zoom 指示   [全量色带]  ► 渐变漏斗 →  [富集通路棒棒糖]

- 中间窄色带 = **全部**检测项按相关系数排序后分 `n_bin` 箱，色 = ρ（红正 / 蓝负）；
- 左侧 = 显著项里 ρ 最高 / 最低各 `n_top` 个的放大块（名称 + 色块），用三段式
  指示线 + 朝左三角喇叭连回色带对应行段；
- 右侧 = 富集通路棒棒糖：竖线束长度 = −log10(P)，末端空心圆封口；
- 渐变漏斗：色带的上调段 / 下调段各收聚到对应通路组的实际跨度。

用法
----
    import drawing_yh
    from drawing_yh import save_fig
    from drawing_yh.hybrid_chart.dpmp_pathway_link import render_dpmp_pathway_link

    fig, ax, info = render_dpmp_pathway_link(
        band=all_metabolites,            # 全量：需 rho 列
        significant=significant,         # 显著子集：需 name 列 + rho 列
        up_terms=[('Glycine and Serine Metabolism', 0.004), ...],
        dn_terms=[('ABC transporters', 0.011), ...],
        members={'ABC transporters': 'cystine; urea'},
    )
    save_fig(fig, 'pathway_link.pdf', also=('.png', '.svg'))

参数
----
rho_col / name_col : band / significant 里的列名。
up_terms / dn_terms : [(term, p_value)] 列表；顺序即右侧从上到下的绘制顺序。
members : {term: '成员A; 成员B'}，在图内通路名下方补一行括号成员说明；缺省不画。
n_top : 左侧放大块个数（上下各这么多个），默认 10。
n_bin : 色带分箱数，默认 60。
label_mode : 'overlay' 通路名居行中心、白描边压住竖线束（betaine 原味，默认）；
             'above' 通路名移到行上方，完全不压线（茎束密集时更清楚）。
figsize : (w, h) 英寸；缺省按内容自动算。高度默认 4.10 in。
"""
from __future__ import annotations

import math

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle

FS = 8                      # 与包 DEFAULT_FONT_SIZE 一致；本模块不 import 包，避免循环
COL_UP = '#C51B7D'
COL_DN = '#2C7BB6'
FIG_H_DEFAULT = 4.10


def _as_terms(terms) -> list[tuple[str, float]]:
    """接受 [(term, p)] / [(term, p, dir)] / DataFrame(Term, P-value)。"""
    if terms is None:
        return []
    if isinstance(terms, pd.DataFrame):
        cols = list(terms.columns)
        tcol = 'Term' if 'Term' in cols else cols[0]
        pcol = next(c for c in ('P-value', 'Pvalue', 'p', 'padj', 'P') if c in cols)
        return [(str(t), float(p)) for t, p in zip(terms[tcol], terms[pcol])]
    out = []
    for item in terms:
        t, p = item[0], item[1]
        out.append((str(t), float(p)))
    return out


def render_dpmp_pathway_link(
    band: pd.DataFrame,
    significant: pd.DataFrame,
    up_terms,
    dn_terms,
    *,
    rho_col: str = 'spearman_rho',
    name_col: str = 'name',
    members: dict | None = None,
    n_top: int = 10,
    n_bin: int = 60,
    figsize: tuple[float, float] | None = None,
    col_up: str = COL_UP,
    col_dn: str = COL_DN,
    cmap: str = 'RdBu_r',
    label_mode: str = 'overlay',
    font_size: int = FS,
    title_left: str = 'Metabolites',
    title_right: str = 'Enriched metabolic pathways',
    xlabel: str = '-log10 P',
    legend_label: str = r'$\rho$',
    rho_legend_fmt: str = '%+.1f',
):
    """画三段式关联图，返回 (fig, ax, info)。

    `info` 给出实测版面数据，便于下游写 caption 或复核：
    {'n_band', 'n_up_all', 'n_dn_all', 'n_sig', 'n_sig_up', 'n_sig_dn',
     'terms': [(term, p, 'up'|'dn')], 'figsize', 'label_mode'}
    """
    if label_mode not in ('overlay', 'above'):
        raise ValueError(f"label_mode 需为 'overlay' 或 'above'，收到 {label_mode!r}")

    # ——— 数据整理 ———
    band_df = band.sort_values(rho_col, ascending=False).reset_index(drop=True)
    n_all = len(band_df)
    if n_all == 0:
        raise ValueError('band 为空')
    n_up_all = int((band_df[rho_col] > 0).sum())
    n_dn_all = n_all - n_up_all

    sig = significant.sort_values(rho_col, ascending=False).reset_index(drop=True)
    n_sig = len(sig)
    n_sig_up = int((sig[rho_col] > 0).sum())
    n_sig_dn = n_sig - n_sig_up
    top_up = sig.head(n_top)
    top_dn = sig.tail(n_top)

    terms = [(t, p, 'up') for t, p in _as_terms(up_terms)]
    terms += [(t, p, 'dn') for t, p in _as_terms(dn_terms)]
    if not terms:
        raise ValueError('up_terms 与 dn_terms 都为空，右侧没有可画的内容')

    # ——— 版面尺寸：按最长的名称 / 通路名反推宽度 ———
    max_name_len = int(max(top_up[name_col].str.len().max() if len(top_up) else 0,
                           top_dn[name_col].str.len().max() if len(top_dn) else 0,
                           8))
    max_term_len = max(len(t) for t, _, _ in terms)
    lg_w = 0.30                      # 最左给 ρ 色标留一列，避免压到长代谢物名
    name_w = max_name_len * 0.060 + 0.28
    blk_w = band_w = 0.085
    zoom_w = 0.26
    funnel_w = 0.34
    plot_w = max_term_len * 0.058 + 0.06 + 0.17
    tail_w = 0.35
    fig_w, fig_h = figsize if figsize else (lg_w + name_w + blk_w + zoom_w + band_w + funnel_w + plot_w + tail_w,
                                            FIG_H_DEFAULT)
    fig_w, fig_h = float(fig_w), float(fig_h)

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis('off')

    # 水平分栏
    x_blk1 = lg_w + name_w
    x_band0 = x_blk1 + blk_w + zoom_w
    x_band1 = x_band0 + band_w
    x_plot0 = x_band1 + funnel_w
    x_plot1 = x_plot0 + plot_w

    band_ttl = 0.18
    head_y = fig_h - band_ttl - 0.16
    ax.text(x_blk1 - 0.02, head_y, title_left, ha='right', va='center', fontsize=font_size)
    ax.text(x_plot0, head_y, title_right, ha='left', va='center', fontsize=font_size)

    cmap_obj = plt.get_cmap(cmap)
    vmax = float(np.nanmax(np.abs(band_df[rho_col].to_numpy()))) or 1.0

    def _c(v):
        return cmap_obj((v + vmax) / (2 * vmax))

    # ——— 中间：全量窄色带 ———
    band_top = fig_h - band_ttl - 0.34
    band_bot = 0.62
    band_h = band_top - band_bot
    bin_h = band_h / n_bin
    bins = np.array_split(band_df[rho_col].to_numpy(), n_bin)
    for i, b in enumerate(bins):
        m = float(np.mean(b))
        y1 = band_top - i * bin_h
        ax.add_patch(Rectangle((x_band0, y1 - bin_h), band_w, bin_h - 0.004,
                               facecolor=_c(m), edgecolor='none', zorder=2))

    up_bin_end = n_bin * n_up_all / n_all
    rho0_y = band_top - up_bin_end * bin_h

    # ——— 左侧：top-N 放大块 ———
    row_h = band_h / (2 * n_top + 1)
    up_blk_top = band_top - row_h * 0.5
    dn_blk_top = band_top - (n_top + 1) * row_h - row_h * 0.5
    up_ys = [up_blk_top - i * row_h for i in range(len(top_up))]
    dn_ys = [dn_blk_top - i * row_h for i in range(len(top_dn))]
    for df, ys in ((top_up, up_ys), (top_dn, dn_ys)):
        for (nm, rho), y in zip(df[[name_col, rho_col]].itertuples(index=False), ys):
            ax.text(x_blk1 - 0.04, y, str(nm), ha='right', va='center',
                    fontsize=font_size, zorder=4)
            ax.add_patch(Rectangle((x_blk1, y - row_h * 0.42), blk_w, row_h * 0.84,
                                   facecolor=_c(float(rho)), edgecolor='none', zorder=3))

    # ——— ρ 色标（最左独立一列）———
    lg_x, lg_y0, lg_h = lg_w, fig_h - band_ttl - 0.12, 0.55
    for i, v in enumerate(np.linspace(vmax, -vmax, 24)):
        ax.add_patch(Rectangle((lg_x, lg_y0 - (i + 1) * lg_h / 24), 0.045, lg_h / 24,
                               facecolor=_c(v), edgecolor='none'))
    for v, yy in ((vmax, lg_y0), (0, lg_y0 - lg_h / 2), (-vmax, lg_y0 - lg_h)):
        ax.text(lg_x - 0.015, yy, rho_legend_fmt % v, ha='right', va='center',
                fontsize=font_size)
    ax.text(lg_x + 0.022, lg_y0 - lg_h - 0.11, legend_label, ha='center',
            fontsize=font_size)

    # ——— zoom 三段式指示 ———
    def _zoom_pointer(seg_y_center, blk_y_center):
        x_b = x_blk1 + blk_w + 0.015
        x_tip = x_b + 0.10
        h = 0.075
        xl0, xl1 = x_tip, x_tip + 0.07
        xr0, xr1 = x_band0 - 0.07, x_band0
        ax.plot([xl0, xl1], [blk_y_center] * 2, color='k', lw=0.6, zorder=6)
        ax.plot([xr0, xr1], [seg_y_center] * 2, color='k', lw=0.6, zorder=6)
        ax.plot([xl1, xr0], [blk_y_center, seg_y_center], color='k', lw=0.6, zorder=6)
        ax.add_patch(Polygon([(x_tip, blk_y_center), (x_b, blk_y_center + h),
                              (x_b, blk_y_center - h)],
                             closed=True, facecolor='white', edgecolor='k',
                             lw=0.8, zorder=7))

    if up_ys:
        _zoom_pointer(band_top - (n_sig_up / 2) / n_all * band_h, float(np.mean(up_ys)))
    if dn_ys:
        _zoom_pointer(band_bot + (n_sig_dn / 2) / n_all * band_h, float(np.mean(dn_ys)))

    # ——— 右侧：富集通路棒棒糖 ———
    # overlay 模式标签压在行中心，右列整体上移补偿横轴；above 模式标签向上堆叠，
    # 改向下移以免首行通路名顶到「Enriched metabolic pathways」标题。
    col_top = up_blk_top + (0.30 if label_mode == 'overlay' else -0.10)
    col_bot = dn_blk_top - (n_top - 1) * row_h if len(dn_ys) else col_top - 1.2
    pitch_all = (col_top - col_bot) / len(terms)
    term_ys = [col_top - (i + 0.5) * pitch_all for i in range(len(terms))]
    negl = [-math.log10(max(p, 1e-300)) for _, p, _ in terms]
    scale = plot_w * 0.78 / max(max(negl), 1e-9)
    HB = min(pitch_all * 0.56, 0.17)

    for (nm, _p, dirn), y, ng in zip(terms, term_ys, negl):
        col = col_up if dirn == 'up' else col_dn
        L = max(ng * scale, 0.05)
        NV = max(5, int(round(L / 0.045)))
        for k in range(NV):
            xk = x_plot0 + (k + 0.5) / NV * L
            hk = HB * (k + 1) / NV
            ax.plot([xk, xk], [y - hk / 2, y + hk / 2], color=col, lw=0.65,
                    solid_capstyle='butt', zorder=3)
        ax.plot([x_plot0 + L], [y], marker='o', ms=HB / 0.013, mfc='white',
                mec=col, mew=0.9, zorder=5)

        mem = (members or {}).get(nm)
        if label_mode == 'above':
            # 通路名与成员行都堆在茎束上方，行间不互相挤压
            ax.text(x_plot0 + 0.04, y + HB / 2 + (0.135 if mem else 0.02), nm,
                    ha='left', va='bottom', fontsize=font_size, zorder=6)
            if mem:
                ax.text(x_plot0 + 0.04, y + HB / 2 + 0.01, '(' + str(mem) + ')',
                        ha='left', va='bottom', fontsize=font_size, color='black',
                        zorder=6)
        else:
            ax.text(x_plot0 + 0.04, y, nm, ha='left', va='center',
                    fontsize=font_size, zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.0, foreground='white')])
            if mem:
                ax.text(x_plot0 + 0.04, y - pitch_all * 0.40, '(' + str(mem) + ')',
                        ha='left', va='center', fontsize=font_size, color='black',
                        zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground='white')])

    # ——— 渐变漏斗：色带上调/下调段 → 对应通路组实际跨度 ———
    def _funnel(seg_y0, seg_y1, group_ys, color, side, inset_l=0.08, inset_r=0.10):
        """左端贴色带段、右端贴通路组跨度；内侧各收 inset，两块衔接不重叠。"""
        if not group_ys:
            return
        pad_l, pad_r = 0.06, 0.06
        x0, x1 = x_band1 + pad_l, x_plot0 - pad_r
        y_l_top, y_l_bot = max(seg_y0, seg_y1), min(seg_y0, seg_y1)
        y_r_top = min(max(group_ys) + HB + 0.02, band_top)
        y_r_bot = max(min(group_ys) - HB - 0.02, band_bot)
        if side == 'up':
            y_l_bot += inset_l
            y_r_bot += inset_r
        else:
            y_l_top -= inset_l
            y_r_top -= inset_r
        y_t, y_b = max(y_l_top, y_r_top), min(y_l_bot, y_r_bot)
        base = mcolors.to_rgb(color)
        cmap_g = mcolors.LinearSegmentedColormap.from_list(
            'g', [(base[0], base[1], base[2], 0.15), (base[0], base[1], base[2], 0.55)])
        grad = np.linspace(0, 1, 64).reshape(1, -1)
        im = ax.imshow(grad, extent=[x0, x1, y_b, y_t], aspect='auto',
                       origin='lower', cmap=cmap_g, zorder=1)
        quad = Polygon([(x0, y_l_top), (x0, y_l_bot), (x1, y_r_bot), (x1, y_r_top)],
                       closed=True, transform=ax.transData,
                       facecolor='none', edgecolor='none')
        ax.add_patch(quad)
        im.set_clip_path(quad)

    _funnel(band_top, rho0_y,
            [t for (_, _, d), t in zip(terms, term_ys) if d == 'up'], col_up, 'up')
    _funnel(rho0_y, band_bot,
            [t for (_, _, d), t in zip(terms, term_ys) if d == 'dn'], col_dn, 'dn')

    # ——— 横轴 ———
    axis_y = band_bot - 0.075
    ax.plot([x_plot0, x_plot1], [axis_y] * 2, color='k', lw=0.7)
    ax.plot([x_plot0, x_plot0], [axis_y, max(term_ys)], color='k', lw=0.6)
    v = 0.0
    top_v = max(negl)
    while v <= top_v + 1e-9:
        xt = x_plot0 + v * scale
        if xt <= x_plot1 - 0.02:
            ax.plot([xt, xt], [axis_y, axis_y - 0.06], color='k', lw=0.6)
            ax.text(xt, axis_y - 0.10, '%g' % v, ha='center', va='top',
                    fontsize=font_size)
        v += 0.5
    ax.text(x_plot1, axis_y - 0.10, xlabel, ha='right', va='top', fontsize=font_size)

    info = {
        'n_band': n_all, 'n_up_all': n_up_all, 'n_dn_all': n_dn_all,
        'n_sig': n_sig, 'n_sig_up': n_sig_up, 'n_sig_dn': n_sig_dn,
        'terms': terms, 'figsize': (fig_w, fig_h), 'label_mode': label_mode,
        'n_bin': n_bin, 'n_top': n_top,
    }
    return fig, ax, info