#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模板库 ↔ 示例网页 覆盖率检查（防遗漏）。

问题（2026-12-10）：`drawing_yh` 里加了模板函数，但忘了在
`example_gallery/build_gallery.py` 里登记 Example，网页上就永远看不到
（compartment_umap 实际漏了 5 天）。

做法：
  1) 真源 = `drawing_yh.__all__` 里可调用的绘图 API；
  2) 已覆盖 = `gallery_manifest.csv` 的 `source` 列命中的模块；
  3) 差集里排除 `NON_TEMPLATE`（工具函数 / 辅助类 / 常量 / 异常），
     剩下的就是**真遗漏**，非零退出。

用法：
  python example_gallery/check_coverage.py            # 人看
  python example_gallery/check_coverage.py --quiet     # 只返回退出码（给 hook / CI）

退出码：0 = 无遗漏；1 = 有遗漏（列出）；2 = 检查本身出错
"""
from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 明确不是「示例网页需要展示的模板」的名字：工具 / 辅助 / 类 / 常量
NON_TEMPLATE = {
    # 运行期工具
    "set_rc", "save_fig", "compute_figsize", "autoshrink_figsize",
    "audit_layout", "layout_audit", "critique_figure", "critique_figure_safe",
    "check_orphan_pages", "report",
    # 布局辅助
    "get_text_bboxes", "find_overlaps", "nudge_no_overlap_y", "TextBBox",
    # 图标 / 素材辅助
    "tint_items", "load_icon_vector", "icon", "IconPlacement",
    "copy_flat_cell_template", "default_anchor_map",
    "flat_cell_attribution_path", "flat_cell_preview_path",
    "flat_cell_template_path",
    # embedding 内部件（已通过 compartment_umap / feature_plot 间接覆盖）
    "GapfilledOutlineResult", "gapfilled_embedding_outline",
    "draw_gapfilled_embedding_domains", "embedding_knn_density_mask",
    "filter_main_embedding_components", "pick_enrich_terms",
    "label_point_for_outline", "trim_points_inside_reference_domain",
    "build_key_lines",
    # 调色板工具
    "to_grayscale", "grayscale_distinct", "preview_palette", "family_palette",
    # 异常 / 常量
    "FigureCritiqueError", "DA_CMAP", "__version__",
    "DEFAULT_FONT_SIZE", "SVG_DPI", "PNG_DPI",
    "SINGLE_COL_IN", "ONE_HALF_COL_IN", "DOUBLE_COL_IN", "RC_DEFAULTS",
}


def _public_api() -> list[str]:
    init = ROOT / "drawing_yh" / "__init__.py"
    tree = ast.parse(init.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "__all__" for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
    return []


def main() -> int:
    quiet = "--quiet" in sys.argv

    import drawing_yh

    names = [n for n in _public_api() if not n.startswith("_")]
    callables = []
    for n in names:
        obj = getattr(drawing_yh, n, None)
        if callable(obj) and not isinstance(obj, type):
            callables.append((n, getattr(obj, "__module__", "?")))

    man = ROOT / "example_gallery" / "gallery_manifest.csv"
    if not man.exists():
        print("[coverage] gallery_manifest.csv 不存在", file=sys.stderr)
        return 2
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    srcs = {r.get("source", "") for r in rows}
    slugs = {r.get("slug", "") for r in rows}

    def covered(name: str, mod: str) -> bool:
        parts = [p for p in mod.split(".") if p and p != "drawing_yh"]
        # 模块名可能出现在末段（drawing_yh.lollipop）或倒数第二段
        # （drawing_yh.heatmap.heatmap_clustered.clustermap_annot）；
        # tile_heatmap 这种「模块名==函数名」则末段即模块名。两段都试。
        cands = set(parts[-2:]) if len(parts) >= 2 else set(parts)
        if any(f"{c}.py" in s or f"/{c}/" in s for c in cands for s in srcs):
            return True
        # 兜底：slug 与函数名同义（lollipop_plot -> lollipop）
        key = name.replace("_plot", "").replace("_", "-")
        return key in slugs or name.replace("_", "-") in slugs

    missing = [(n, m) for n, m in callables
               if n not in NON_TEMPLATE and not covered(n, m)]

    if not quiet:
        print(f"[coverage] 公开 API {len(names)} | 可调用 {len(callables)} | "
              f"gallery 条目 {len(rows)}")
        print(f"[coverage] 豁免（工具/辅助） {len(NON_TEMPLATE)} 个")

    if missing:
        print(f"\n[coverage] ✗ 有 {len(missing)} 个模板未进示例网页：")
        for n, m in sorted(missing, key=lambda x: x[1]):
            print(f"    {n:36s} {m}")
        print("\n修法：在 example_gallery/build_gallery.py 里补 generate_<name>() "
              "与 Example(...)，或把该名字加进本脚本 NON_TEMPLATE（若确非模板）。")
        return 1

    if not quiet:
        print("\n[coverage] ✓ 所有模板都已登记进示例网页")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())