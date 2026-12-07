# -*- coding: utf-8 -*-
"""出图后的「判断层」机械检查 —— 补 audit_layout 缺的四轴可判定项。

规则出处：Icarus-Figures `references/figure-critique.md` 的四轴判断
（Depth / Elegance / Unimpeachable / Visible gap）中**能由机器判定**的子集，
经本项目筛选后落地（2026-12-07 用户令「要用上」）。

与 `audit_layout` 的分工：
  - `audit_layout`  = 几何合规（overlap / outside / stray / pitch / 字号 / marker），不达标**硬失败**
  - `critique_figure` = 判断层可判定项，默认**只报告不拦**（WARN）——
    因为很多告警是项目上有意的设计（如「热图 + 富集条」并排本就等权），
    要人看过再决定，不能让机械规则替人拍板。

覆盖项：
  C1 truncated_bar   —— 柱状图基线被截断（不是从 0 起），会放大差异
  C2 undefined_error —— 画了误差棒但图上没说明是 SD / SE / CI，也没给 N
  C3 log_unlabeled   —— 用了对数轴，但轴标签没写 log
  C4 equal_grid      —— ≥4 个等大面板且无主次（考虑 hero + witnesses）
  C5 legend_crowded  —— 图例条目 > 8（考虑直接标注到线端 / 分面）
  C6 color_only      —— 多条线只靠颜色区分（黑白打印会糊在一起）

用法::

    from drawing_yh import critique_figure
    rep = critique_figure(fig, label="umap_compartments")
    # 只报告：rep["warnings"] 逐条打印
    # 要当门禁用：critique_figure(fig, raise_on_warn=True)
"""
from __future__ import annotations

import re
from typing import Any

__all__ = ["critique_figure", "FigureCritiqueError"]

# 误差棒类型 / 样本量在图上出现的写法
_RE_ERRTYPE = re.compile(r"\b(SD|S\.D\.|SE|S\.E\.|SEM|CI|95%\s*CI|IQR|quantile)\b", re.I)
_RE_N = re.compile(r"\bn\s*[=＝]\s*\d+|\bN\s*[=＝]\s*\d+|n\s*=\s*\d+", re.I)
_RE_LOG = re.compile(r"\blog\b|\blog10\b|\blog2\b|\blog-?scale", re.I)

EQUAL_GRID_MIN = 4      # 少于 4 个面板不提示主次问题
LEGEND_MAX = 8          # 图例条目上限
BAR_ZERO_TOL_ABS = 1e-9  # 浮点容差（数据坐标）


class FigureCritiqueError(RuntimeError):
    """判断层检查报告了警告，且调用方要求当门禁。"""


def _fig_texts(fig) -> list[str]:
    """图上一律可见文字（含刻度/轴标题/图例/ax.text/fig.text）。"""
    out: list[str] = []
    for ax in fig.get_axes():
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            if t.get_visible() and t.get_text().strip():
                out.append(t.get_text())
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if t.get_text().strip():
                out.append(t.get_text())
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                if t.get_text().strip():
                    out.append(t.get_text())
        for t in getattr(ax, "texts", []):
            if t.get_visible() and t.get_text().strip():
                out.append(t.get_text())
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            out.append(t.get_text())
    return out


def _c1_truncated_bar(ax) -> str | None:
    """柱状图基线是否被截断（非 0 起）。

    堆叠图不算：若某柱的下界恰好等于另一柱的上界（同一 x 范围内），视为堆叠。
    """
    from matplotlib.patches import Rectangle

    bars = [p for p in getattr(ax, "patches", []) if isinstance(p, Rectangle)]
    if not bars:
        return None

    # 收集 (x0, x1, y0, y1)
    rects = []
    for p in bars:
        try:
            x0, y0 = p.get_xy()
            w, h = p.get_width(), p.get_height()
        except Exception:
            continue
        if w <= 0 or h == 0:
            continue
        rects.append((x0, x0 + w, y0, y0 + h))
    if not rects:
        return None

    def _is_stacked(r, others):
        """r 的底边是否落在同 x 区间内另一矩形顶边上。"""
        for o in others:
            if o is r:
                continue
            if abs(r[0] - o[0]) < 1e-9 and abs(r[2] - o[3]) < 1e-9:
                return True
        return False

    offenders = []
    for r in rects:
        y0 = min(r[2], r[3])
        if abs(y0) <= BAR_ZERO_TOL_ABS:
            continue
        if _is_stacked(r, rects):
            continue
        offenders.append(round(float(y0), 4))
    if not offenders:
        return None
    return "柱基线不在 0（截断基线会放大差异）: y0 样本 %s" % offenders[:4]


def _c2_undefined_error(ax, texts: list[str]) -> str | None:
    """画了误差棒却没说明类型 / 没给 N。"""
    has_err = False
    # errorbar 产生的 LineCollection / 容器
    for c in getattr(ax, "containers", []):
        try:
            if hasattr(c, "errorbar") or "Errorbar" in type(c).__name__:
                has_err = True
                break
        except Exception:
            continue
    if not has_err:
        for coll in getattr(ax, "collections", []):
            if "LineCollection" in type(coll).__name__:
                # 细密的短线段通常是误差棒；粗略判据，宁可少报
                try:
                    segs = coll.get_segments()
                    if segs and len(segs) > 0:
                        lens = [abs(s[1][1] - s[0][1]) for s in segs if len(s) >= 2]
                        if lens and max(lens) > 0:
                            has_err = True
                            break
                except Exception:
                    continue
    if not has_err:
        return None
    joined = " ".join(texts)
    if _RE_ERRTYPE.search(joined):
        return None if _RE_N.search(joined) else "误差棒有类型但没给 N（读者无法判断是 n=3 还是 n=30）"
    return "图画了误差棒但没说明是 SD / SE / 95%CI"


def _c3_log_unlabeled(fig) -> str | None:
    """对数轴没在标签里写 log。"""
    bad = []
    for i, ax in enumerate(fig.get_axes()):
        for axis, getter, labeler in (
            ("x", ax.get_xscale, ax.get_xlabel),
            ("y", ax.get_yscale, ax.get_ylabel),
        ):
            try:
                if getter() == "log" and not _RE_LOG.search(labeler() or ""):
                    bad.append("ax%d.%s" % (i, axis))
            except Exception:
                continue
    if not bad:
        return None
    return "对数轴未标注: %s（轴标签需写明 log / log10）" % bad[:4]


def _c4_equal_grid(fig) -> str | None:
    """≥4 个等大面板且无主次。"""
    axes = [a for a in fig.get_axes() if getattr(a, "axison", True)]
    if len(axes) < EQUAL_GRID_MIN:
        return None
    try:
        boxes = [a.get_position() for a in axes]
    except Exception:
        return None
    ws = [round(b.width, 4) for b in boxes]
    hs = [round(b.height, 4) for b in boxes]
    if len(set(ws)) == 1 and len(set(hs)) == 1:
        return ("%d 个面板完全等大，眼无落点 —— 若其中一个承载主结论，"
                "考虑放大成 hero（如 width_ratios=[2,1]），其余降为佐证" % len(axes))
    return None


def _c5_legend_crowded(fig) -> str | None:
    """图例条目过多。"""
    worst = 0
    where = ""
    for i, ax in enumerate(fig.get_axes()):
        leg = ax.get_legend()
        if leg is None:
            continue
        n = len([t for t in leg.get_texts() if t.get_text().strip()])
        if n > worst:
            worst, where = n, "ax%d" % i
    for leg in getattr(fig, "legends", []):
        n = len([t for t in leg.get_texts() if t.get_text().strip()])
        if n > worst:
            worst, where = n, "fig"
    if worst <= LEGEND_MAX:
        return None
    return ("%s 图例 %d 条（>%d）—— 考虑线端直接标注，或分面/高亮承载结论的两条、其余转灰"
            % (where, worst, LEGEND_MAX))


def _c6_color_only(fig) -> str | None:
    """多条线只靠颜色区分（黑白打印会糊）。"""
    for i, ax in enumerate(fig.get_axes()):
        lines = [ln for ln in ax.get_lines() if ln.get_visible()]
        if len(lines) < 3:
            continue
        styles = set()
        colors = set()
        for ln in lines:
            try:
                styles.add((str(ln.get_linestyle()), str(ln.get_marker())))
                colors.add(str(ln.get_color()))
            except Exception:
                continue
        if len(colors) >= 3 and len(styles) == 1:
            return ("ax%d 有 %d 条线，只靠颜色区分（linestyle/marker 全同）—— "
                    "黑白打印会糊在一起，加 marker 或 linestyle 冗余编码" % (i, len(lines)))
    return None


def critique_figure(
    fig,
    *,
    label: str = "",
    raise_on_warn: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """判断层机械检查（Icarus 四轴中可判定的子集）。

    返回 dict: label / warnings(list) / passed / checks(逐项结果)。
    与 audit_layout 一样会先 draw 一次，保证 artist 状态已定型。
    """
    try:
        fig.canvas.draw()
    except Exception:
        pass

    texts = _fig_texts(fig)
    checks: dict[str, str | None] = {}

    # 逐轴项
    c1, c2, c3, c6 = [], [], [], []
    for i, ax in enumerate(fig.get_axes()):
        if not getattr(ax, "axison", True):
            continue
        r = _c1_truncated_bar(ax)
        if r:
            c1.append("ax%d: %s" % (i, r))
        r = _c2_undefined_error(ax, texts)
        if r:
            c2.append("ax%d: %s" % (i, r))
        r = _c6_color_only(fig) if i == 0 else None   # 每图报一次即可
        if r:
            c6.append(r)
    r = _c3_log_unlabeled(fig)
    if r:
        c3.append(r)

    checks["C1_truncated_bar"] = "; ".join(c1) or None
    checks["C2_undefined_error"] = "; ".join(c2) or None
    checks["C3_log_unlabeled"] = "; ".join(c3) or None
    checks["C4_equal_grid"] = _c4_equal_grid(fig)
    checks["C5_legend_crowded"] = _c5_legend_crowded(fig)
    checks["C6_color_only"] = "; ".join(c6) or None

    warnings = [v for v in checks.values() if v]
    report = {
        "label": label or fig.get_label() or "figure",
        "checks": checks,
        "warnings": warnings,
        "passed": not warnings,
    }

    if verbose:
        head = "[critique_figure] %s:" % report["label"]
        if not warnings:
            print(head + " 6 项判断层检查全过")
        else:
            print(head + " %d 项提示" % len(warnings))
            for k, v in checks.items():
                if v:
                    print("[critique_figure]   %s  %s" % (k, v))
            print("[critique_figure]   四轴人工判断仍需回答："
                  "遮住 caption 还能读懂结论吗 / 删掉这个面板结论会变弱吗 / "
                  "黑白打印还分得清吗 / 半秒看去像论文还是像作业")

    if warnings and raise_on_warn:
        raise FigureCritiqueError(
            "%s 判断层检查有 %d 项提示 -> %s"
            % (report["label"], len(warnings), " | ".join(warnings))
        )
    return report