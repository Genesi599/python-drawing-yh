# enrichment_combo.py
import os, gseapy as gp, numpy as np, matplotlib.pyplot as plt
from tenacity import retry, stop_after_attempt, wait_fixed
import pandas as pd
import re

# ---------- 重试 ----------
@retry(stop=stop_after_attempt(5), wait=wait_fixed(3))
def _enrich_with_retry(gene_list, gene_set):
    return gp.enrichr(gene_list=gene_list,
                      gene_sets=gene_set,
                      organism='Human',
                      outdir=None)

# ---------- 单幅富集图 ----------


import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'pdf.use14corefonts': False,
    'font.family': 'Arial',
    'font.size': 8,
})

FONT_SIZE = 8
BAR_HEIGHT = 0.5
ROW_HEIGHT_IN = 0.28
FIG_WIDTH_IN = 6.89

# 2026-10-13 杨航令(组图单页压缩): 行距/上下 pad 可从调用方覆盖 —— 默认值不变
def _dims(n_rows, row_h_in=None, pad_in=None):
    row_h_in = ROW_HEIGHT_IN if row_h_in is None else row_h_in
    pad_in = 0.6 if pad_in is None else pad_in
    return row_h_in, pad_in




def _single_enrich(analysis_type, gene_fontcolor, bar_color,
                   df=None, file=None, n_term=8, alpha=0.75, *,
                   ax=None, show_xaxis=True, xlim=None,
                   bar_hatch=None, bar_edgecolor=None, bar_linewidth=None):
    if file is not None:
        df = pd.read_csv(file, sep='\t') if str(file).endswith('.txt') else pd.read_csv(file)
    if df is None:
        raise ValueError("df 和 file 至少提供一个")
    if analysis_type not in ('GO', 'KEGG'):
        raise ValueError("analysis_type must be 'GO' or 'KEGG'")

    df = df.copy()
    df['neg_log10_p'] = -np.log10(df['P-value'])
    df = df.sort_values('neg_log10_p').tail(n_term)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, len(df) * ROW_HEIGHT_IN + 0.6))
    else:
        fig = ax.figure
        # Host axes are laid out tightly against their neighbours. Keep the
        # white figure background showing through the axes rectangle so a
        # later panel's transparent padding cannot paint over annotation ink
        # that belongs to the preceding panel.
        ax.patch.set_visible(False)
    bar_kwargs = dict(color=bar_color, height=BAR_HEIGHT, alpha=alpha)
    if bar_hatch:
        bar_kwargs['hatch'] = bar_hatch
    if bar_edgecolor:
        bar_kwargs['edgecolor'] = bar_edgecolor
    if bar_linewidth is not None:
        bar_kwargs['linewidth'] = bar_linewidth
    ax.barh(np.arange(len(df)), df['neg_log10_p'], **bar_kwargs)

    for idx, (term, genes) in enumerate(zip(df['Term'], df['Genes'])):
        display_term = re.sub(r'\s*\(GO:\d+\)', '', term)
        display_term = re.sub(r'\s+R-HSA-\d+$', '', display_term)
        ax.text(0.1, idx, display_term,
                va='center', ha='left', color='black', fontsize=FONT_SIZE, zorder=5)
        ax.text(0.1, idx - 0.28, f'({", ".join(genes.split(";")[:6])})',
                va='top', ha='left', fontsize=FONT_SIZE, color=gene_fontcolor, fontstyle='italic', zorder=5)

    if not standalone:
        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_yticks([])
        if show_xaxis:
            ax.set_xlabel('-Log10(p-value)', fontsize=FONT_SIZE)
            ax.tick_params(axis='x', labelsize=FONT_SIZE, pad=8)
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
            ax.spines['bottom'].set_position(('outward', 8))
        else:
            ax.spines['bottom'].set_visible(False)
            ax.xaxis.set_visible(False)
            ax.set_xticks([])
            ax.set_xlabel('')
        return fig, ax, df

    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel('-Log10(p-value)', fontsize=FONT_SIZE)
    ax.tick_params(axis='x', labelsize=FONT_SIZE, pad=8)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['bottom'].set_position(('outward', 8))
    ax.set_yticks([])

    fig.canvas.draw()
    fig.set_size_inches(
        max(t.get_window_extent(fig.canvas.get_renderer()).width for t in ax.texts) / fig.dpi + 0.5,
        len(df) * ROW_HEIGHT_IN + 0.6
    )
    fig.tight_layout()
    return fig, ax, df



def enrich_up_down(analysis_type,
                   up_file, down_file,
                   up_color='red', down_color='blue',
                   up_fontcolor='black', down_fontcolor='black',
                   n_term_up=8, n_term_down=8,
                   alpha=0.75,
                   up_title='', down_title='',
                   row_h_in=None, pad_in=None,
                   p_cutoff=None, only_significant=False, sig_cutoff=0.05,
                   gene_gap_pt=9.8):
    def _prep(file, n_term):
        df = pd.read_csv(file, sep='\t') if str(file).endswith('.txt') else pd.read_csv(file)
        df = df.copy()
        df['neg_log10_p'] = -np.log10(df['P-value'])
        if only_significant and sig_cutoff is not None:
            df = df[df['P-value'] < sig_cutoff]
        return df.sort_values('neg_log10_p').tail(n_term)

    df_up = _prep(up_file, n_term_up)
    df_down = _prep(down_file, n_term_down)

    row_h_in, pad_in = _dims(len(df_up) + len(df_down), row_h_in, pad_in)
    h_up = len(df_up) * row_h_in + pad_in
    h_down = len(df_down) * row_h_in + pad_in
    fig = plt.figure(figsize=(FIG_WIDTH_IN, h_up + h_down))
    gs = fig.add_gridspec(2, 1, height_ratios=[len(df_up), len(df_down)], hspace=0.4)
    ax_up = fig.add_subplot(gs[0])
    ax_down = fig.add_subplot(gs[1])

    # 基因行与 term 行基线间隔按 pt 反算（2026-11-11）: 原固定 0.28 行，
    # 在 row_h_in=0.264 时仅 ~5.3pt，而 8pt 文字需 >=9.6pt -> 必然贴字/叠压。
    _row_h_pt = (row_h_in or 0.3) * 72.0
    gene_off = max(0.28, float(gene_gap_pt) / _row_h_pt)
    _gene_texts = {}      # id(ax) -> [(text_handle, row_index)]，布局后按真实行距重定位

    def _draw(ax, df, bar_color, gene_fontcolor, title='', show_xlabel=True):
        ax.barh(np.arange(len(df)), df['neg_log10_p'], color=bar_color, height=BAR_HEIGHT, alpha=alpha)
        for idx, (term, genes) in enumerate(zip(df['Term'], df['Genes'])):
            ax.text(0.1, idx, re.sub(r'\s*\(GO:\d+\)', '', term),
                    va='center', ha='left', color='black', fontsize=FONT_SIZE, zorder=5)
            _gt = ax.text(0.1, idx - gene_off, f'({", ".join(genes.split(";")[:6])})',
                          va='top', ha='left', fontsize=FONT_SIZE, color=gene_fontcolor,
                          fontstyle='italic', zorder=5)
            _gene_texts.setdefault(id(ax), []).append((_gt, idx))
        if show_xlabel:
            ax.set_xlabel('-Log10(p-value)', fontsize=FONT_SIZE)
        else:
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
            ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x', labelsize=FONT_SIZE, pad=8)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['bottom'].set_position(('outward', 8))
        ax.set_yticks([])
        if p_cutoff is not None and p_cutoff < 1:
            ax.axvline(-np.log10(p_cutoff), color='#333333', linestyle=(0, (4, 3)),
                       linewidth=0.9, zorder=0.8)
        if title:
            ax.set_title(title, fontsize=FONT_SIZE, fontweight='normal', loc='left', pad=4)

    _draw(ax_up, df_up, up_color, up_fontcolor, title=up_title, show_xlabel=False)
    _draw(ax_down, df_down, down_color, down_fontcolor, title=down_title, show_xlabel=True)

    # 基因注释画在 idx-0.28(条下方), 首行会低于默认 ylim 下界 -> 显式留边,
    # 否则文本落在 axes 外(audit 判 stray / outside)
    ax_up.set_ylim(-0.75, max(len(df_up) - 0.35, 0.5))
    ax_down.set_ylim(-0.75, max(len(df_down) - 0.35, 0.5))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_w = max(t.get_window_extent(renderer).width for t in list(ax_up.texts) + list(ax_down.texts))
    H = h_up + h_down
    # 边距**加在画布上**而不是从行高里扣（2026-11-11）:
    # 原实现把 bottom/top 当 fraction 从 H 里切，实测把 0.32in/行 压成 15.7pt/行，
    # 而「term + 基因行」两行 8pt 文字需要 >=19-20pt 行距，必然叠压。
    bottom_in, top_in = 0.58, 0.32
    H_total = H + bottom_in + top_in
    fig.set_size_inches(max_w / fig.dpi + 0.6, H_total)
    fig.subplots_adjust(left=0.03, right=0.98,
                        bottom=bottom_in / H_total,
                        top=1 - top_in / H_total,
                        hspace=0.18)

    # 边距调整会把 axes 压矮 => 真实行距 < row_h_in，固定 gene_off 会失效(实测行距 15.7pt/需 9.6pt)。
    # 这里按**最终**行距重设基因行 y，保证 term 与基因行基线间隔恒为 gene_gap_pt。
    _fig_h_in = fig.get_size_inches()[1]
    for ax, df_ax in ((ax_up, df_up), (ax_down, df_down)):
        pitch_pt = ax.get_position().height * _fig_h_in * 72.0 / max(len(df_ax), 1)
        off_now = max(0.28, float(gene_gap_pt) / pitch_pt) if pitch_pt > 1 else gene_off
        for t, i0 in _gene_texts.get(id(ax), []):
            t.set_y(i0 - off_now)
    return fig, ax_up, ax_down, df_up, df_down



# ---------- 四合一主函数 ----------
def enrichment_combo(up_genes, down_genes,
                     gene_fontcolor_up='red',
                     gene_fontcolor_down='blue',
                     combo_path='enrich.png'):
    """
    输入 up/down 基因 list，直接保存 2×2 四宫格
    """
    color_map = {
        ('GO',  'up'): '#FFB38A',
        ('KEGG','up'): '#FF8E72',
        ('GO',  'dn'): '#81C7F4',
        ('KEGG','dn'): '#69d4d4',
    }
    jobs = [
        (up_genes,   'GO',  'up',  gene_fontcolor_up,  color_map[('GO',  'up')]),
        (up_genes,   'KEGG','up',  gene_fontcolor_up,  color_map[('KEGG','up')]),
        (down_genes, 'GO',  'dn',  gene_fontcolor_down,color_map[('GO',  'dn')]),
        (down_genes, 'KEGG','dn',  gene_fontcolor_down,color_map[('KEGG','dn')]),
    ]

    axes_data = []
    for genes, atype, ud, gfont, bcol in jobs:
        if not genes:
            genes = ['DUMMY']          # 空列表占位
        fig, ax, _ = _single_enrich(genes, atype, gfont, bcol)
        axes_data.append((ax, atype, ud))
        plt.close(fig)

    # 拼 2×2
    combo_fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    pos_map  = {('up', 'GO'): (0, 0), ('up', 'KEGG'): (0, 1),
                ('dn', 'GO'): (1, 0), ('dn', 'KEGG'): (1, 1)}
    title_map= {('up', 'GO'): 'Up-regulated GO',
                ('up', 'KEGG'): 'Up-regulated KEGG',
                ('dn', 'GO'): 'Down-regulated GO',
                ('dn', 'KEGG'): 'Down-regulated KEGG'}

    for (ax_src, atype, ud), (_, _, _, gfont, _) in zip(axes_data, jobs):
        row, col = pos_map[(ud, atype)]
        ax = axes[row, col]

        # bar
        for patch in ax_src.patches:
            ax.barh(patch.get_y() + patch.get_height()/2,
                    patch.get_width(), height=patch.get_height(),
                    color=patch.get_facecolor(), alpha=patch.get_alpha())
        # text 统一字号
        TERM_FS, GENE_FS = 12, 11
        for txt in ax_src.texts:
            t = txt.get_text()
            fs = GENE_FS if t.startswith('(') else TERM_FS
            ax.text(txt.get_position()[0], txt.get_position()[1], t,
                    fontsize=fs, color=txt.get_color(), fontweight='bold',
                    fontstyle='italic' if t.startswith('(') else 'normal',
                    va=txt.get_va(), ha=txt.get_ha())

        ax.set_xlabel('-Log10(p-value)', fontsize=13, fontweight='bold')
        ax.set_title(title_map[(ud, atype)], pad=10, loc='left',
                     fontsize=15, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(left=False, labelleft=False)

    combo_fig.tight_layout()
    combo_fig.savefig(combo_path, dpi=600, bbox_inches='tight')
    combo_fig.savefig(combo_path.replace('.png', '.pdf'),
                      dpi=600, bbox_inches='tight')
    plt.close(combo_fig)
