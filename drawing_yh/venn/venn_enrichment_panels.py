# -*- coding: utf-8 -*-
"""Direction-paired vertical Venn + region-matched enrichment bars.

This is the registered, data-driven version of the original two-band
enrichment figure used in the Retina Aging bulk transcriptome analysis.  The
upper band shows one warm direction (for example Old-up), the lower band one
cool direction (Old-down).  Each band contains a real, area-proportional
two-set Venn diagram: its circles are the tissue-wide regulated sets, while the
labels can show the prespecified subset count (for example tissue-specific
members after excluding opposite-direction genes).

Right of each band, horizontal bars are placed on ONE shared physical
-log10(nominal P) scale.  A bar block points back to the exact circle it
belongs to: the top circle only, the bottom circle only, or the true two-circle
intersection lens.  Rows are rendered by the existing registered
``enrichment_bar._single_enrich`` template; the Venn is the registered
``venn_diagram``; connectors use ``leader_line``.  Thus this module composes
existing templates rather than duplicating their drawing code.

The caller supplies curated rows and the full two sets.  Selection,
de-duplication, enrichment statistics and the choice of significant versus
nominal-only rows remain upstream analysis decisions.  The compact geometry is
calibrated to the original review figure: six top-only + one bottom-only row in
the warm band and one top-only + one gene-only + two bottom-only rows in the
cool band.  ``frames`` and ``venn_boxes`` are exposed for other row budgets.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import math

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D

from drawing_yh.venn.venn_plot import venn_diagram
from drawing_yh.bar.enrichment_bar.enrichment_bar import _single_enrich
from drawing_yh.illustrator.leader_line import leader_line

__all__ = ["venn_enrichment_panels"]

_BLACK = "#000000"
_WHITE = "#FFFFFF"
_PITCH = 0.30
_X_PAD = 1.008
_BAR_ALPHA = 0.55
_FONT = 8
_SCOPES = ("top_only", "bottom_only", "shared")

# Reference geometry in inches, inherited from the approved project figure.
# Upper band: crimson + ochre Venn placed at the top; lower: indigo + teal.
_REF_BOXES = (
    {"x": 0.180, "y": 2.45866, "w": 1.700, "h": 1.480},
    {"x": 0.4585, "y": 0.115, "w": 1.143, "h": 2.500},
)
_REF_FRAMES = (
    {"top_only": 2.7437, "bottom_only": 2.4347},
    {"top_only": 1.9279, "shared": 1.5805, "bottom_only": 1.0495},
)
_REF_SIGNATURE = ((("top_only", 6, False), ("bottom_only", 1, False)),
                  (("top_only", 1, False), ("shared", 0, True), ("bottom_only", 2, False)))


def _blend(a: str, b: str) -> str:
    ca, cb = to_rgb(a), to_rgb(b)
    return to_hex(tuple((x + y) / 2.0 for x, y in zip(ca, cb)))


def _genes(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [g.strip() for g in value.replace(",", ";").split(";") if g.strip()]
    return [str(g).strip() for g in value if str(g).strip()]


def _axes_height(n_rows: int, pitch: float) -> float:
    return (n_rows + 0.36) * pitch


def _normalise(groups: Sequence[Mapping[str, Any]], default_alpha: float) -> list[dict]:
    if len(groups) != 2:
        raise ValueError("venn_enrichment_panels expects exactly two directional bands (warm above, cool below)")
    palette = (("#B2182B", "#D48800"), ("#1D4E9A", "#009E73"))
    out = []
    for gi, raw in enumerate(groups):
        g = dict(raw)
        top_raw, bottom_raw = dict(g["top"]), dict(g["bottom"])
        top_ids = list(dict.fromkeys(top_raw["ids"]))
        bottom_ids = list(dict.fromkeys(bottom_raw["ids"]))
        if not top_ids or not bottom_ids:
            raise ValueError("each Venn circle needs a non-empty 'ids' sequence")
        top_set, bottom_set = set(top_ids), set(bottom_ids)
        colors_raw = g.get("colors") or {}
        ctop = colors_raw.get("top", palette[gi][0])
        cbottom = colors_raw.get("bottom", palette[gi][1])
        cshared = colors_raw.get("shared", _blend(ctop, cbottom))
        color_for = {"top_only": ctop, "bottom_only": cbottom, "shared": cshared}
        blocks = []
        for bi, braw in enumerate(g["blocks"]):
            b = dict(braw)
            scope = b.get("scope")
            if scope not in _SCOPES:
                raise ValueError(f"block scope must be one of {_SCOPES}, got {scope!r}")
            rows = [dict(r) for r in b.get("rows", [])]
            annotation_only = bool(b.get("genes_only")) or not rows
            if annotation_only and not _genes(b.get("genes")):
                raise ValueError("a gene-only block needs a non-empty 'genes' list")
            if not annotation_only:
                for r in rows:
                    if "term" not in r or "genes" not in r:
                        raise ValueError("every enrichment row needs 'term' and 'genes'")
                    if "neg_log10_p" not in r:
                        if "p_value" not in r or not (0 < float(r["p_value"]) <= 1):
                            raise ValueError("row needs 'neg_log10_p' or a p_value in (0, 1]")
                        r["neg_log10_p"] = -math.log10(float(r["p_value"]))
                    r["neg_log10_p"] = float(r["neg_log10_p"])
                    if r["neg_log10_p"] < 0:
                        raise ValueError("neg_log10_p must be non-negative")
            blocks.append({
                "scope": scope, "rows": rows, "annotation_only": annotation_only,
                "genes": _genes(b.get("genes")),
                "genes_shown": int(b.get("max_genes", 6)),
                "color": b.get("color", color_for[scope]),
                "opacity": float(b.get("opacity", default_alpha)),
                "analysis_type": str(b.get("analysis_type", "GO")).upper(),
                "hatch": b.get("hatch"), "edgecolor": b.get("edgecolor"),
                "tag": str(b.get("tag", f"block-{bi}")),
            })
        if not any(not b["annotation_only"] for b in blocks):
            raise ValueError("at least one enrichment-row block is required")
        out.append({
            "key": str(g.get("key", f"band-{gi}")), "label": str(g.get("label", f"Group {gi + 1}")),
            "top_ids": top_ids, "bottom_ids": bottom_ids, "top_set": top_set, "bottom_set": bottom_set,
            "top_label": str(top_raw.get("label", "Top")), "bottom_label": str(bottom_raw.get("label", "Bottom")),
            "top_display": int(top_raw.get("display_count", len(top_set - bottom_set))),
            "bottom_display": int(bottom_raw.get("display_count", len(bottom_set - top_set))),
            "shared_display": int(g.get("shared_display_count", len(top_set & bottom_set))),
            "top_color": ctop, "bottom_color": cbottom, "shared_color": cshared,
            "blocks": blocks, "alpha": float(g.get("circle_alpha", 0.5)),
        })
    return out


def _is_reference(norm: list[dict]) -> bool:
    got = tuple(tuple((b["scope"], len(b["rows"]), b["annotation_only"]) for b in g["blocks"]) for g in norm)
    return got == _REF_SIGNATURE


def _row_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        "Term": [str(r["term"]) for r in rows],
        "Genes": [";".join(_genes(r["genes"])) for r in rows],
        "P-value": [10.0 ** (-float(r["neg_log10_p"])) for r in rows],
        "neg_log10_p": [float(r["neg_log10_p"]) for r in rows],
    })


def _render_bars(fig, bottom, block, *, show_xaxis, xlim, pitch, rx, rw, rows):
    """Draw one block on a host axes through the registered enrichment-bar template."""
    fig_w, fig_h = fig.get_size_inches()
    n = len(rows)
    if show_xaxis:
        axes_bottom = bottom
        height = _axes_height(n, pitch)
        ylim = (-0.68, n - 0.32)
    else:
        bar_bottom = bottom + 0.43 * pitch
        axes_bottom = bar_bottom - 0.38 * pitch
        height = (n - 0.50) * pitch + 0.38 * pitch
        ylim = (-0.25 - 0.38, n - 0.75)
    ax = fig.add_axes([rx / fig_w, axes_bottom / fig_h, rw / fig_w, height / fig_h])
    kwargs = dict(gene_fontcolor=_BLACK, bar_color=block["color"], df=_row_frame(rows),
                  n_term=n, alpha=block["opacity"], ax=ax, show_xaxis=show_xaxis,
                  xlim=xlim, bar_linewidth=0.0)
    if block.get("hatch"):
        kwargs.update(bar_hatch=block["hatch"], bar_edgecolor=block.get("edgecolor", block["color"]),
                      bar_linewidth=0.45)
    _, _, out = _single_enrich(block["analysis_type"], **kwargs)
    ax.set_ylim(*ylim)
    top_bound, low_bound = n - 0.75, -0.25
    if show_xaxis:
        low_bound = -0.68 - (8.0 / 72.0) / pitch
    ax.spines["left"].set_bounds(low_bound, top_bound)
    return ax, out


def _render_gene_only(fig, bottom, block, *, pitch, rx):
    """Italic parenthesised member list in the ordinary gene-annotation slot."""
    slot_y = bottom + 0.68 * pitch
    half = 0.25 * pitch
    leader_line(fig, (rx, slot_y - half), (rx, slot_y + half), color=_BLACK,
                linewidth=0.8, alpha=1.0, rad=0.0, arrow=False,
                start_dot=0.0, end_dot=0.0, zorder=25)
    fig_w, fig_h = fig.get_size_inches()
    fig.text((rx + 0.115) / fig_w, slot_y / fig_h,
             f"({', '.join(block['genes'][:block['genes_shown']])})",
             ha="left", va="center", fontsize=_FONT, fontstyle="italic",
             fontweight="normal", color=_BLACK)


def _draw_leaders(fig, axv, norm, panel_centers, rx):
    """Upright hollow triangles attached to the spine, each ending on its own region."""
    fig.canvas.draw()
    geom = axv.venn_geometry
    (c0, c1), (r0, r1) = geom["centers"], geom["radii"]
    tri_len, tri_half, tri_lw = 0.114, 0.065, 0.95
    color_for = {"top_only": norm["top_color"], "shared": norm["shared_color"], "bottom_only": norm["bottom_color"]}

    def inch(pt):
        px, py = axv.transData.transform((float(pt[0]), float(pt[1])))
        return float(px) / fig.dpi, float(py) / fig.dpi

    def pointer(scope, boundary_end):
        leader_line(fig, (rx, panel_centers[scope]), boundary_end, color=color_for[scope],
                    linewidth=0.9, alpha=0.98, rad=0.0, arrow=False,
                    start_dot=0.0, start_arrow=True, start_arrow_length=tri_len,
                    start_arrow_halfheight=tri_half, start_arrow_linewidth=tri_lw,
                    start_arrow_angle=180.0, start_arrow_base=False, zorder=30)

    def circle_boundary(c, r, axis_y):
        centre = inch(c)
        right = inch((c[0] + r, c[1]))
        rad = math.hypot(right[0] - centre[0], right[1] - centre[1])
        dy = axis_y - centre[1]
        if abs(dy) < rad:
            return centre[0] + math.sqrt(rad * rad - dy * dy), axis_y
        ax_, ay_ = rx - tri_len, axis_y
        dx, dy = ax_ - centre[0], ay_ - centre[1]
        dist = math.hypot(dx, dy)
        return centre[0] + rad * dx / dist, centre[1] + rad * dy / dist

    for scope, axis_y in panel_centers.items():
        if scope == "top_only":
            pointer(scope, circle_boundary(c0, r0, axis_y))
        elif scope == "bottom_only":
            pointer(scope, circle_boundary(c1, r1, axis_y))
        else:
            d = abs(c0[1] - c1[1])
            a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
            h = math.sqrt(max(r0 * r0 - a * a, 0.0))
            tip_y = c0[1] - a if c1[1] < c0[1] else c0[1] + a
            pointer(scope, inch((h, tip_y)))


def venn_enrichment_panels(
    groups: Sequence[Mapping[str, Any]],
    *,
    figsize: tuple[float, float] = (4.80, 4.62),
    xlim: tuple[float, float] | None = None,
    xlabel: str = "-Log10(p-value)",
    bar_alpha: float = _BAR_ALPHA,
    row_pitch: float = _PITCH,
    x_pad: float = _X_PAD,
    rx: float = 1.78,
    rw: float = 2.74,
    frames: Sequence[Mapping[str, float]] | None = None,
    venn_boxes: Sequence[Mapping[str, float]] | None = None,
    separator_color: str = "#4D4D4D",
    separator_linewidth: float = 0.7,
    separator_x: tuple[float, float] = (0.440, 4.510),
) -> tuple:
    """Draw two stacked vertical Venn diagrams with region-matched enrichment bars.

    Parameters
    ----------
    groups : sequence of two dict
        Ordered warm/top band first and cool/bottom band second. Each mapping
        defines ``label`` (shown inside the circles), ``top`` and ``bottom``.
        Each tissue mapping needs ``label`` and ``ids``: the FULL member IDs of
        that tissue's regulated set; Venn areas and overlap come from these
        sets. ``display_count`` optionally overrides the integer written in
        the exclusive circle (e.g. tissue-specific count after excluding
        opposite-direction genes). ``colors`` maps ``top``, ``bottom`` and
        optionally ``shared`` to hex colours; ``circle_alpha`` defaults .5.

        ``blocks`` is an ordered list (top to bottom) of enrichment blocks.
        Each block has ``scope`` = ``"top_only"``, ``"bottom_only"`` or
        ``"shared"`` and either ``rows`` or (for an annotation-only block)
        ``genes`` with no rows. A row needs ``term``, ``genes`` (list or
        semicolon string) and ``neg_log10_p`` or ``p_value``. Optional row
        fields are retained in the returned plotted table; block options are
        ``opacity`` (default .55; use .40 for nominal-only rows), ``color``,
        ``analysis_type`` (``"GO"`` or ``"KEGG"``), ``tag``, ``max_genes``
        (default 6, matching the enrichment template).
    figsize : (float, float)
        Canvas inches. Default is the approved 4.80 x 4.62 in compact sheet;
        ``save_fig(..., bbox_inches='tight')`` trims unused outer whitespace.
    xlim : (float, float), optional
        Shared -log10(P) limits. Defaults to (0, max observed * ``x_pad``), so
        equal bar lengths always mean equal nominal P across both bands.
    frames, venn_boxes : optional
        Explicit inch-based layout overrides. Default geometry is the original
        two-direction reference: warm rows [6 top-only, 1 bottom-only]; cool
        rows [1 top-only, gene-only shared line, 2 bottom-only]. Supply
        ``frames=[{scope: bottom_in}, {scope: bottom_in}]`` and/or
        ``venn_boxes=[{x,y,w,h}, {x,y,w,h}]`` for other row budgets.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Unsaved figure; caller writes it with ``save_fig`` (which audits it).
    info : dict
        ``plotted`` (DataFrame of drawn bars and gene-only lines), ``xlim``,
        ``separator_y_in``, ``venn_axes``, and ``groups`` normalised metadata.
    """
    norm = _normalise(groups, bar_alpha)
    reference = _is_reference(norm)
    if frames is None:
        if not reference:
            raise ValueError("Default frames are calibrated to the reference row pattern; supply frames for other row budgets")
        frames = deepcopy(_REF_FRAMES)
    if venn_boxes is None:
        if not reference:
            raise ValueError("Default venn_boxes are calibrated to the reference layout; supply venn_boxes for other layouts")
        venn_boxes = deepcopy(_REF_BOXES)
    if len(frames) != 2 or len(venn_boxes) != 2:
        raise ValueError("frames and venn_boxes need exactly two entries")
    W, H = map(float, figsize)
    plt.rcParams.update({"font.family": "Arial", "font.size": _FONT, "text.color": _BLACK,
                         "axes.labelcolor": _BLACK, "xtick.color": _BLACK, "font.weight": "normal"})
    fig = plt.figure(figsize=(W, H), facecolor=_WHITE)
    # Shared scale: all drawn bars use exactly the same physical x-length.
    max_v = max(float(r["neg_log10_p"]) for g in norm for blk in g["blocks"] for r in blk["rows"])
    common_xlim = tuple(xlim) if xlim is not None else (0.0, max_v * x_pad)
    if len(common_xlim) != 2 or common_xlim[1] <= common_xlim[0]:
        raise ValueError("xlim must be an increasing finite (min, max) pair")

    last_scope = next(((gi, bi) for gi in range(1, -1, -1) for bi in range(len(norm[gi]["blocks"]) - 1, -1, -1)
                       if not norm[gi]["blocks"][bi]["annotation_only"]), None)
    bars_info, records, venn_axes = [], [], []
    for gi, g in enumerate(norm):
        box = venn_boxes[gi]
        axv = fig.add_axes([box["x"] / W, box["y"] / H, box["w"] / W, box["h"] / H])
        counts = {"top_only": len(g["top_set"] - g["bottom_set"]),
                  "bottom_only": len(g["bottom_set"] - g["top_set"]),
                  "shared": len(g["top_set"] & g["bottom_set"])}
        notes = {"10": f"{g['top_label']}\n{g['label']}\n{g['top_display']}",
                 "01": f"{g['bottom_label']}\n{g['label']}\n{g['bottom_display']}"}
        if counts["shared"]:
            notes["11"] = str(g["shared_display"])
        venn_diagram([g["top_set"], g["bottom_set"]], ["", ""], mode="proportional", orientation="vertical",
                     colors=(g["top_color"], g["bottom_color"]), alpha=g["alpha"], edgecolor=_WHITE,
                     linewidth=0.6, region_notes=notes, ax=axv, compact_disjoint=counts["shared"] == 0)
        venn_axes.append(axv)
        panel_centers = {}
        for bi, block in enumerate(g["blocks"]):
            scope = block["scope"]
            if scope not in frames[gi]:
                raise ValueError(f"frame for group {gi} is missing bottom position for scope {scope!r}")
            bottom = float(frames[gi][scope])
            rows = block["rows"]
            if block["annotation_only"]:
                panel_centers[scope] = bottom + _axes_height(1, row_pitch) / 2.0
                _render_gene_only(fig, bottom, block, pitch=row_pitch, rx=rx)
                records.append({"band": g["label"], "group": g["key"], "scope": scope, "element_type": "gene_only_line",
                                "term": "", "genes": ";".join(block["genes"][:block["genes_shown"]]),
                                "visible_genes": ";".join(block["genes"][:block["genes_shown"]]),
                                "neg_log10_p": float("nan"), "opacity": block["opacity"], "color": block["color"],
                                "bottom_in": bottom})
                continue
            panel_centers[scope] = bottom + _axes_height(len(rows), row_pitch) / 2.0
            show_xaxis = last_scope == (gi, bi)
            ax, out = _render_bars(fig, bottom, block, show_xaxis=show_xaxis, xlim=common_xlim,
                                   pitch=row_pitch, rx=rx, rw=rw, rows=rows)
            # Retain caller metadata by term; _single_enrich sorts rows by nominal P.
            by_term = {str(r["term"]): r for r in rows}
            for rank, (_, rr) in enumerate(out.iterrows()):
                term = str(rr["Term"])
                src = by_term.get(term, {})
                displayed = ";".join(str(rr["Genes"]).split(";")[:block["genes_shown"]])
                records.append({"band": g["label"], "group": g["key"], "scope": scope, "element_type": "enrichment_bar",
                                "term": term, "genes": ";".join(str(rr["Genes"]).split(";")),
                                "visible_genes": displayed, "neg_log10_p": float(rr["neg_log10_p"]),
                                "opacity": block["opacity"], "color": block["color"], "rank_from_bottom": rank,
                                "bottom_in": bottom,
                                **{k: v for k, v in src.items() if k not in {"term", "genes", "p_value", "neg_log10_p"}}})
            bars_info.append({"group": g["key"], "scope": scope, "ax": ax, "bottom": bottom, "tag": block["tag"]})
            if show_xaxis:
                ax.set_xlabel(xlabel, fontsize=_FONT, color=_BLACK)
        _draw_leaders(fig, axv, g, panel_centers, rx)

    # Neutral dashed separator centred in the whitespace between the two circle systems.
    fig.canvas.draw()
    extents = []
    for axv in venn_axes:
        one = []
        for centre, radius in zip(axv.venn_geometry["centers"], axv.venn_geometry["radii"]):
            px, py = axv.transData.transform((float(centre[0]), float(centre[1])))
            pr, _ = axv.transData.transform((float(centre[0] + radius), float(centre[1])))
            cy, rr = float(py) / fig.dpi, abs(float(pr) - float(px)) / fig.dpi
            one.append((cy - rr, cy + rr))
        extents.append(one)
    sep_y = 0.5 * (min(lo for lo, _ in extents[0]) + max(hi for _, hi in extents[1]))
    fig.add_artist(Line2D([separator_x[0] / W, separator_x[1] / W], [sep_y / H, sep_y / H],
                          transform=fig.transFigure, color=separator_color, linewidth=separator_linewidth,
                          linestyle=(0, (4, 3)), dash_capstyle="butt", alpha=0.9, zorder=1, clip_on=False))
    info = {"plotted": pd.DataFrame(records), "xlim": common_xlim, "separator_y_in": sep_y,
            "venn_axes": venn_axes, "groups": norm, "reference_geometry": reference}
    return fig, info
