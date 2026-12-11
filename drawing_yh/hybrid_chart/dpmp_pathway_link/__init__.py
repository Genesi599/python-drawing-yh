"""分段色带 → 放大块 / 富集棒棒糖的三段式关联图模板。

    from drawing_yh.hybrid_chart.dpmp_pathway_link import render_dpmp_pathway_link

构图来源：betaine Fig E/F 复刻。详见 `dpmp_pathway_link.py` 模块 docstring。
"""
from .dpmp_pathway_link import COL_DN, COL_UP, FS, render_dpmp_pathway_link

__all__ = ["render_dpmp_pathway_link", "FS", "COL_UP", "COL_DN"]