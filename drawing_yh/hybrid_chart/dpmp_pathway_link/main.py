"""三段式关联图示例 —— 全量色带枢纽 + 左侧 top-N 放大块 + 右侧富集棒棒糖。

模板：`drawing_yh.hybrid_chart.dpmp_pathway_link.render_dpmp_pathway_link`
来源：骨髓微环境项目代谢物 × 通路富集关联图定型的写法（betaine Fig E/F 构图）。

下面用的是**合成数据**（随机 ρ 与 p），只为演示接口；真实用法把 band / significant
换成自己的全量相关表与显著子集即可。
"""
import numpy as np
import pandas as pd

import drawing_yh  # noqa: F401  → Arial 8 pt
from drawing_yh import save_fig
from drawing_yh.hybrid_chart.dpmp_pathway_link import render_dpmp_pathway_link

TERMS_UP = [
    ('Nicotinate and nicotinamide metabolism', 0.0008),
    ('Steroid hormone biosynthesis', 0.0042),
    ('Spermidine and Spermine Biosynthesis', 0.0210),
    ('Metabolism of vitamins and cofactors', 0.0455),
]
TERMS_DN = [
    ('ABC transporters', 0.0113),
    ('Glycine and Serine Metabolism', 0.0320),
    ('SLC transporter disorders', 0.0601),
]
MEMBERS = {
    'Nicotinate and nicotinamide metabolism': 'N1-Me-2-pyridone-5-CA; N1-Me-4-pyridone-3-CA',
    'ABC transporters': 'cystine; urea',
    'Steroid hormone biosynthesis': 'DHEA-S; androsterone-G; etiocholanolone-G',
}

NAMES = ['picolinoylglycine', 'urea', 'S-carboxyethylcysteine', 'cystine',
         'N2,N2-dimethylguanosine', 'N-linoleoylglycine', 'methylurea',
         '7-methylguanine', 'N1-methylinosine', 'glycochenodeoxycholate 3-sulfate',
         '11-ketoetiocholanolone glucuronide', 'glucose 6-phosphate',
         'androsterone sulfate', 'isovalerate (i5:0)', 'epiandrosterone sulfate',
         'glycylleucine', '3-indoxyl sulfate', 'N-acetylhistidine']


if __name__ == '__main__':
    rng = np.random.default_rng(11)

    # 全量：~1034 个检测代谢物，ρ 近似正态、两端各留一批极值
    n_all = 1034
    rho_all = rng.normal(0, 0.30, n_all)
    rho_all[:12] = np.linspace(0.86, 0.55, 12)
    rho_all[-12:] = np.linspace(-0.55, -0.86, 12)
    band = pd.DataFrame({'name': ['m%d' % i for i in range(n_all)],
                         'spearman_rho': rho_all})

    # 显著子集：40 上调 + 26 下调；两端各 10 个挂上可读名字（左侧放大块显示它们）
    up_sig = pd.DataFrame({
        'name': NAMES[:10] + ['m%d' % i for i in range(30)],
        'spearman_rho': np.r_[np.linspace(0.86, 0.60, 10),
                              rng.uniform(0.05, 0.55, 30)],
    })
    dn_sig = pd.DataFrame({
        'name': NAMES[8:18] + ['m%d' % (100 + i) for i in range(16)],
        'spearman_rho': np.r_[np.linspace(-0.86, -0.60, 10),
                              rng.uniform(-0.55, -0.05, 16)],
    })
    significant = pd.concat([up_sig, dn_sig], ignore_index=True)

    fig, ax, info = render_dpmp_pathway_link(
        band=band,
        significant=significant.sort_values('spearman_rho', ascending=False),
        up_terms=TERMS_UP,
        dn_terms=TERMS_DN,
        members=MEMBERS,
        label_mode='overlay',
    )
    print('[info] band %d (up %d / down %d) | sig %d (up %d / down %d) | terms %d'
          % (info['n_band'], info['n_up_all'], info['n_dn_all'],
             info['n_sig'], info['n_sig_up'], info['n_sig_dn'], len(info['terms'])))
    save_fig(fig, 'dpmp_pathway_link.png', also=('.svg', '.pdf'))