"""pie_enrichment_network -- compact cell-type-resolved enrichment map.

The template draws two stacked functional-enrichment networks.  Each node is
one harmonised biological concept with a pie-glyph encoding the fractional
contribution of cell types to its leading-edge gene set.  Node area is
proportional to the number of unique genes; curved links join concepts that
share genes.  A highlighted functional lobe can carry a dashed representative
gene card.  Cell-type and gene-count keys are placed in a separate right lane.

The template is display-only.  Cluster positions, labels, highlights and
callout genes are editorial choices supplied by the caller; they are not
inferential statistics.  No P values are computed here.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
from matplotlib.lines import Line2D
from scipy.interpolate import splev, splprep
from scipy.spatial import ConvexHull

BLACK = "#000000"

# Defaults are the audited 4.80 x 5.75 in compact portrait preset.  Geometry is
# in inches; data-space limits are shared by both stacked panels.
DEFAULT_STYLE: dict[str, Any] = {
    "fig_w": 4.80, "fig_h": 5.75, "dpi": 300,
    "ax_left": 0.385, "ax_width": 3.625, "ax_h": 2.56114,
    "panel_bottoms": (2.81114, 0.205),
    "xlim": (-1.84, 1.84), "ylim": (-1.30, 1.30),
    "side_text_x": 0.153, "side_arrow_x": 0.316, "side_arrow_half": 0.270,
    "position_gain": 1.22, "node_gain": 0.61135, "node_area_k": 0.78,
    "layout_ref_scale": 1.88077, "center_ax": 1.00, "center_ay": 0.68,
    "spacing": 0.188, "golden_angle_deg": 137.507764,
    "edge_min": 0.16, "edge_sat": 0.78,
    "panel_lw": 0.80, "node_edge": "#4D4D4D", "node_edge_lw": 0.44,
    "wedge_lw": 0.29, "hull_pad_frac": 0.120, "hull_alpha": 0.68,
    "label_size": 8, "label_linespacing": 1.12, "label_pad": 0.72,
    "gene_row_pt": 10.2, "gene_pad_x": 0.022, "gene_pad_y": 0.026,
    "gene_round": 0.028, "gene_lw": 0.85, "gene_dash": (0, (3.2, 2.2)),
    "cell_x_dot": 4.0675, "cell_x_text": 4.140,
    "cell_title_y": 5.292, "cell_row0_y": 4.962, "cell_row_step": 0.149,
    "cell_marker_pt": 7.0,
    "key_title_y": 1.405,
    "key_row_y": (1.1400, 0.9137, 0.7358, 0.5878, 0.4398),
    "key_label_gap": 0.042, "key_widest_label": 0.1863,
    "key_left": 4.100, "key_bottom": 0.150, "key_width": 0.580, "key_height": 1.220,
}


def _merge_style(style: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_STYLE)
    if style:
        unknown = set(style) - set(out)
        if unknown:
            raise KeyError(f"unknown style keys: {sorted(unknown)}")
        out.update(style)
    return out


def _smooth_hull(points: np.ndarray, pad: float) -> np.ndarray:
    hull = ConvexHull(points)
    verts = points[hull.vertices].astype(float)
    center = verts.mean(axis=0)
    delta = verts - center
    radius = np.linalg.norm(delta, axis=1, keepdims=True)
    verts = center + delta * (1.0 + pad / np.maximum(radius, 1e-9))
    closed = np.vstack([verts, verts[0]])
    tck, _ = splprep([closed[:, 0], closed[:, 1]], s=0, per=True, k=3)
    u = np.linspace(0.0, 1.0, 400)
    x, y = splev(u, tck)
    return np.column_stack([x, y])


def _auto_layout(nodes: Sequence[Mapping[str, Any]], edges: Sequence[Mapping[str, Any]],
                 groups: Mapping[str, Mapping[str, Any]], style: Mapping[str, Any]) -> dict[int, np.ndarray]:
    """Deterministic lobular phyllotaxis: hubs inward, little spiral per group."""
    n = len(nodes)
    adjacency = [set() for _ in range(n)]
    index = {str(nd["id"]): i for i, nd in enumerate(nodes)}
    for e in edges:
        a, b = index[str(e["source"])], index[str(e["target"])]
        adjacency[a].add(b)
        adjacency[b].add(a)
    pos: dict[int, np.ndarray] = {}
    assigned: list[int] = []
    for gid, cfg in groups.items():
        members = [i for i, nd in enumerate(nodes) if str(nd["group"]) == str(gid)]
        if not members:
            continue
        assigned.extend(members)
        angle = float(cfg["angle"])
        a = np.deg2rad(angle)
        center = np.array([style["center_ax"] * np.cos(a), style["center_ay"] * np.sin(a)])
        ordered = sorted(members, key=lambda i: (-len(adjacency[i]), -float(nodes[i]["value"]), i))
        c = 0.606 * style["spacing"]
        phase = np.deg2rad((sum(ord(ch) for ch in str(gid)) % 360) * 0.37 + angle)
        for k, i in enumerate(ordered):
            rho = c * math.sqrt(k)
            phi = phase + k * math.radians(style["golden_angle_deg"])
            wobble = 1.0 + 0.055 * math.sin((k + 1) * 2.17 + len(members))
            pos[i] = center + np.array([rho * math.cos(phi) * wobble,
                                        rho * math.sin(phi) * wobble * 0.94])
    if sorted(assigned) != list(range(n)):
        missing = sorted(set(range(n)) - set(assigned))
        raise ValueError(f"nodes missing from layout groups: {[nodes[i]['id'] for i in missing]}")
    ref = float(style["layout_ref_scale"])
    radii = {i: style["node_area_k"] * math.sqrt(float(nd["value"])) / 72.0 / ref
             for i, nd in enumerate(nodes)}
    gap = 1.8 / 72.0 / ref
    for _ in range(450):
        moved = 0.0
        keys = sorted(pos)
        for ai, i in enumerate(keys):
            for j in keys[ai + 1:]:
                delta = pos[i] - pos[j]
                dist = float(np.linalg.norm(delta))
                need = radii[i] + radii[j] + gap
                if dist < need:
                    if dist < 1e-9:
                        delta = np.array([1.0, 0.0]); dist = 1.0
                    push = 0.51 * (need - dist) * delta / dist
                    pos[i] = pos[i] + push; pos[j] = pos[j] - push
                    moved = max(moved, float(np.max(np.abs(push))))
        for i in pos:
            pos[i][0] = np.clip(pos[i][0], -1.43 + radii[i], 1.36 - radii[i])
            pos[i][1] = np.clip(pos[i][1], -1.13 + radii[i], 1.13 - radii[i])
        if moved < 1e-5:
            break
    gain = float(style["position_gain"])
    return {i: np.asarray(xy, dtype=float) * gain for i, xy in pos.items()}


def _clearance(fig, axes, texts, panels, positions, radii) -> dict[str, int]:
    renderer = fig.canvas.get_renderer()
    result = {"label_node": 0, "label_label": 0, "label_frame": 0}
    for pi, panel in enumerate(panels):
        ax = axes[pi]
        centers = np.array([positions[pi][i] for i in range(len(panel["nodes"]))])
        disp = ax.transData.transform(centers)
        factor = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
        rpix = np.array([radii[pi][i] for i in range(len(panel["nodes"]))]) * factor
        boxes = []
        for t in texts[pi]:
            bb = t.get_window_extent(renderer)
            boxes.append(bb)
            dx = np.maximum(np.maximum(bb.x0 - disp[:, 0], 0), disp[:, 0] - bb.x1)
            dy = np.maximum(np.maximum(bb.y0 - disp[:, 1], 0), disp[:, 1] - bb.y1)
            result["label_node"] += int(np.sum(dx * dx + dy * dy < (rpix + 1.2) ** 2))
            if (bb.x0 < ax.bbox.x0 + 4 or bb.x1 > ax.bbox.x1 - 4 or
                    bb.y0 < ax.bbox.y0 + 4 or bb.y1 > ax.bbox.y1 - 4):
                result["label_frame"] += 1
        for a in range(len(boxes)):
            A = boxes[a]
            for b in range(a + 1, len(boxes)):
                B = boxes[b]
                if A.x0 < B.x1 and B.x0 < A.x1 and A.y0 < B.y1 and B.y0 < A.y1:
                    result["label_label"] += 1
    return result


def pie_enrichment_network(panels: Sequence[Mapping[str, Any]],
                           *,
                           palette: Mapping[str, str],
                           cell_type_order: Sequence[str],
                           style: Mapping[str, Any] | None = None,
                           size_levels: Sequence[float] = (300, 200, 100, 50, 20),
                           size_labels: Sequence[str] | None = None,
                           cell_type_title: str = "Cell type",
                           size_title: str = "Number of\ngenes") -> tuple[plt.Figure, dict[str, Any]]:
    """Draw a compact cell-type-resolved functional enrichment map.

    Parameters
    ----------
    panels : sequence of two mappings
        Each panel supplies ``key``, ``nodes``, ``edges``, ``groups``, colours
        (``accent``, ``background``), a rotated ``side_label`` and arrow
        direction (``"up"`` / ``"down"``).  A node is a mapping with ``id``,
        ``label``, ``group``, numeric ``value`` (unique genes) and
        ``composition`` mapping cell type to a non-negative wedge weight.
        An edge is a mapping with ``source``, ``target`` and ``weight``.
        Each group gives its ``angle`` (degrees), optional display ``label``
        and optional final data-space label anchor ``(x, y, ha)``.
        Optional ``highlight``: ``groups``, ``fill``, ``stroke``, ``label_bg``,
        ``card`` = {``genes``, ``xy``, ``facecolor``}.
    palette : mapping
        Cell-type name -> fill colour.
    cell_type_order : sequence of str
        Legend order and deterministic wedge order.
    style : mapping, optional
        Overrides for :data:`DEFAULT_STYLE`.  Geometry is physical inches.
    size_levels, size_labels : sequences
        Gene-count calibration values; labels default to their string forms.
        Radius follows the same law as nodes, so area encodes unique-gene count.

    Returns
    -------
    fig, info : matplotlib Figure and dict
        ``info`` holds node radii/positions, rendered text, legend radii and
        the mechanical layout audit.  The caller owns saving/exporting.
    """
    if len(panels) != 2:
        raise ValueError("pie_enrichment_network expects exactly two stacked panels")
    if len(size_levels) != len(size_labels or size_levels):
        raise ValueError("size_levels and size_labels must have equal length")
    st = _merge_style(style)
    ctypes = list(cell_type_order)
    if any(ct not in palette for ct in ctypes):
        raise KeyError("palette is missing one or more cell types")
    for pi, panel in enumerate(panels):
        ids = [str(nd["id"]) for nd in panel["nodes"]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"panel {pi}: duplicate node ids")
        known = set(ids)
        for e in panel["edges"]:
            if str(e["source"]) not in known or str(e["target"]) not in known:
                raise KeyError(f"panel {pi}: edge endpoint is not a node")
            if e["source"] == e["target"]:
                raise ValueError(f"panel {pi}: self edges are not allowed")
        for nd in panel["nodes"]:
            if nd["value"] <= 0:
                raise ValueError("node value must be positive")
            comp = nd.get("composition", {})
            if not comp or any(str(k) not in ctypes or v < 0 for k, v in comp.items()):
                raise ValueError(f"node {nd['id']}: invalid composition")
            if abs(sum(comp.values()) - float(nd["value"])) > 1e-6 * max(1.0, float(nd["value"])):
                raise ValueError(f"node {nd['id']}: wedge weights must sum to value")
    fig_w, fig_h, dpi = float(st["fig_w"]), float(st["fig_h"]), int(st["dpi"])
    ax_left, ax_w, ax_h = float(st["ax_left"]), float(st["ax_width"]), float(st["ax_h"])
    xlim, ylim = tuple(st["xlim"]), tuple(st["ylim"])
    scale = ax_h / (ylim[1] - ylim[0])
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=dpi)
    axes, texts, positions, radii, hulls = [], [], [], [], []
    for pi, panel in enumerate(panels):
        bottom = float(st["panel_bottoms"][pi])
        accent, bg = str(panel["accent"]), str(panel["background"])
        ax = fig.add_axes([ax_left / fig_w, bottom / fig_h, ax_w / fig_w, ax_h / fig_h])
        axes.append(ax)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(bg)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(accent); sp.set_linewidth(float(st["panel_lw"]))
        ax.set_xticks([]); ax.set_yticks([])
        side = panel.get("side_label")
        if side:
            ymid = (bottom + ax_h / 2.0) / fig_h
            fig.text(float(st["side_text_x"]) / fig_w, ymid, side, rotation=90, ha="center", va="center",
                     fontsize=8, family="Arial", color=BLACK, linespacing=1.15)
            half = float(st["side_arrow_half"]) / fig_h
            y1, y2 = (ymid - half, ymid + half) if str(panel.get("arrow", "up")).lower() == "up" else (ymid + half, ymid - half)
            fig.add_artist(FancyArrowPatch((float(st["side_arrow_x"]) / fig_w, y1),
                                           (float(st["side_arrow_x"]) / fig_w, y2), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=8, linewidth=1.15, color=accent, zorder=12))
        nodes = panel["nodes"]
        groups = panel["groups"]
        layout = panel.get("layout")
        if layout is None:
            pos = _auto_layout(nodes, panel["edges"], groups, st)
        else:
            expected = {str(nd["id"]) for nd in nodes}
            if set(layout) != expected:
                raise ValueError(f"panel {pi}: explicit layout keys must equal node ids")
            pos = {i: np.asarray(layout[str(nd["id"])], dtype=float) for i, nd in enumerate(nodes)}
        positions.append(pos)
        node_r = [float(st["node_area_k"]) * float(st["node_gain"]) * math.sqrt(float(nd["value"])) / 72.0 / scale
                  for nd in nodes]
        radii.append(node_r)
        index = {str(nd["id"]): i for i, nd in enumerate(nodes)}
        edge_pairs = sorted((index[str(e["source"])], index[str(e["target"])], float(e["weight"])) for e in panel["edges"])
        panel_texts: list[Any] = []
        texts.append(panel_texts)
        hi = panel.get("highlight") or {}
        hi_groups = [str(g) for g in hi.get("groups", [])]
        if hi_groups:
            hi_nodes = [i for i, nd in enumerate(nodes) if str(nd["group"]) in hi_groups]
            if len(hi_nodes) < 3:
                raise ValueError("highlight needs at least three supporting nodes")
            hull = _smooth_hull(np.array([pos[i] for i in hi_nodes]), pad=float(st["hull_pad_frac"]) * float(st["position_gain"]))
            ax.fill(hull[:, 0], hull[:, 1], color=str(hi["fill"]), alpha=float(st["hull_alpha"]), zorder=0.35, linewidth=0)
            ax.plot(np.r_[hull[:, 0], hull[0, 0]], np.r_[hull[:, 1], hull[0, 1]], color=str(hi["stroke"]),
                    linewidth=float(hi.get("linewidth", 0.9)), zorder=0.5)
            hulls.append(hull)
        else:
            hull = None; hulls.append(None)
        for i, j, w in edge_pairs:
            strength = float(np.clip((w - float(st["edge_min"])) / (float(st["edge_sat"]) - float(st["edge_min"])), 0, 1))
            rad = 0.085 * (1 if (i + j) % 2 else -1)
            same = str(nodes[i]["group"]) == str(nodes[j]["group"])
            if same:
                lw, alpha = 0.34 + 1.05 * strength ** 0.8, 0.28 + 0.34 * strength ** 0.65
            else:
                lw, alpha = 0.24 + 0.58 * strength ** 0.8, 0.105 + 0.15 * strength ** 0.7
            ax.add_patch(FancyArrowPatch(tuple(pos[i]), tuple(pos[j]), arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                         color=accent, linewidth=lw, alpha=alpha, zorder=1, shrinkA=0, shrinkB=0))
        for i in sorted(pos, key=lambda k: (-float(nodes[k]["value"]), k)):
            radius, center = node_r[i], pos[i]
            comp = {str(k): float(v) for k, v in nodes[i]["composition"].items() if v > 0}
            total, theta = sum(comp.values()), 90.0
            for ct in ctypes:
                v = comp.get(ct, 0.0)
                if v <= 0:
                    continue
                extent = 360.0 * v / total
                ax.add_patch(Wedge(center, radius, theta, theta + extent, facecolor=palette[ct], edgecolor="white",
                                   linewidth=float(st["wedge_lw"]), zorder=4))
                theta += extent
            ax.add_patch(Circle(center, radius, facecolor="none", edgecolor=str(st["node_edge"]),
                                linewidth=float(st["node_edge_lw"]), zorder=5))
        for gid, cfg in groups.items():
            label = cfg.get("label")
            if not label:
                continue
            members = [i for i, nd in enumerate(nodes) if str(nd["group"]) == str(gid)]
            if cfg.get("label_xy") is not None:
                x, y, ha = cfg["label_xy"]
            else:
                cen = np.mean([pos[i] for i in members], axis=0)
                norm = max(float(np.linalg.norm(cen)), 1e-6)
                xy = cen + float(cfg.get("label_push", 0.20)) * cen / norm
                x, y, ha = float(xy[0]), float(xy[1]), "center"
            bbox_bg = str(hi.get("label_bg", bg)) if str(gid) in hi_groups else bg
            t = ax.text(float(x), float(y), str(label), ha=str(ha), va="center", fontsize=int(st["label_size"]),
                        family="Arial", color=BLACK, linespacing=float(st["label_linespacing"]), zorder=12,
                        bbox=dict(facecolor=bbox_bg, edgecolor="none", pad=float(st["label_pad"]), alpha=0.95))
            panel_texts.append(t)
        card = hi.get("card") if hi else None
        if card and card.get("genes"):
            fig.canvas.draw()
            genes = [str(g) for g in card["genes"]]
            probe = ax.text(0, 0, max(genes, key=len), fontsize=8, family="Arial", style="italic", color=BLACK)
            bb = probe.get_window_extent(fig.canvas.get_renderer())
            inv = ax.transData.inverted()
            w_one = abs(inv.transform((bb.width, 0))[0] - inv.transform((0, 0))[0])
            h_one = abs(inv.transform((0, bb.height))[1] - inv.transform((0, 0))[1])
            probe.remove()
            spacing = float(st["gene_row_pt"]) / 72.0 / scale
            n = len(genes)
            padx, pady = float(st["gene_pad_x"]), float(st["gene_pad_y"])
            bw, bh = w_one + 2 * padx, (n - 1) * spacing + h_one + 2 * pady
            cx, cy = map(float, card["xy"])
            left, bot = cx - bw / 2, cy - bh / 2
            if left <= xlim[0] or left + bw >= xlim[1] or bot <= ylim[0] or bot + bh >= ylim[1]:
                raise ValueError(f"panel {pi}: gene card exceeds its panel")
            ax.add_patch(FancyBboxPatch((left, bot), bw, bh,
                                        boxstyle=f"round,pad=0,rounding_size={float(st['gene_round'])}",
                                        facecolor=str(card.get("facecolor", "white")), edgecolor=accent,
                                        linewidth=float(st["gene_lw"]), linestyle=tuple(st["gene_dash"]),
                                        alpha=0.98, zorder=15))
            for k, gene in enumerate(genes):
                ax.text(cx, cy + ((n - 1) / 2 - k) * spacing, gene, ha="center", va="center", fontsize=8,
                        family="Arial", style="italic", color=BLACK, zorder=16)
            if hull is not None:
                rightmost = hull[int(np.argmax(hull[:, 0]))]
                end = np.array([left, np.clip(rightmost[1], bot + 0.08, cy)])
                ax.add_line(Line2D([rightmost[0], end[0]], [rightmost[1], end[1]], linestyle=tuple(st["gene_dash"]),
                                   linewidth=0.9, color=accent, alpha=0.95, zorder=3))
    # ---- right lane: cell-type dots and an explicitly keyed size legend ----
    fig.canvas.draw()
    xdot, xtext = float(st["cell_x_dot"]) / fig_w, float(st["cell_x_text"]) / fig_w
    fig.text(xdot, float(st["cell_title_y"]) / fig_h, str(cell_type_title), ha="left", va="center",
             fontsize=8, family="Arial", color=BLACK)
    for i, ct in enumerate(ctypes):
        yy = (float(st["cell_row0_y"]) - i * float(st["cell_row_step"])) / fig_h
        fig.add_artist(Line2D([xdot], [yy], marker="o", linestyle="none", markersize=float(st["cell_marker_pt"]),
                              markerfacecolor=palette[ct], markeredgecolor="#555555", markeredgewidth=0.35,
                              transform=fig.transFigure, zorder=20))
        fig.text(xtext, yy, str(ct), ha="left", va="center", fontsize=8, family="Arial", color=BLACK)
    if len(size_levels) > len(st["key_row_y"]):
        raise ValueError("default compact key supports at most five size levels")
    frame_right = ax_left + ax_w
    lane_center = (frame_right + fig_w) / 2.0
    fig.text(lane_center / fig_w, float(st["key_title_y"]) / fig_h, str(size_title), ha="center", va="center",
             fontsize=8, family="Arial", color=BLACK, linespacing=1.05)
    lax = fig.add_axes([float(st["key_left"]) / fig_w, float(st["key_bottom"]) / fig_h,
                        float(st["key_width"]) / fig_w, float(st["key_height"]) / fig_h])
    lax.set_xlim(0, float(st["key_width"])); lax.set_ylim(0, float(st["key_height"]))
    lax.set_aspect("equal", adjustable="box"); lax.axis("off")
    lab = [str(x) for x in size_labels] if size_labels is not None else [str(x) for x in size_levels]
    widest = float(st["key_widest_label"])
    centre_x = lane_center - (float(st["key_label_gap"]) + widest) / 2.0
    key_radii = []
    for genes, label, y_abs in zip(size_levels, lab, st["key_row_y"]):
        r_in = float(st["node_area_k"]) * math.sqrt(float(genes)) * float(st["node_gain"]) / 72.0
        key_radii.append(float(r_in))
        cy = float(y_abs) - float(st["key_bottom"])
        lax.add_patch(Circle((centre_x - float(st["key_left"]), cy), r_in, facecolor="none", edgecolor="#4D4D4D", linewidth=0.62))
        lax.text(centre_x + r_in + float(st["key_label_gap"]) - float(st["key_left"]), cy, label,
                 ha="left", va="center", fontsize=8, family="Arial", color=BLACK)
    fig.canvas.draw()
    clearance = _clearance(fig, axes, texts, panels, positions, radii)
    from ..layout_audit import audit_layout
    audit = audit_layout(fig, label="pie_enrichment_network", raise_on_fail=False, verbose=False)
    info = {
        "axes": axes, "positions": positions, "radii": radii, "hulls": hulls,
        "texts": texts, "clearance": clearance, "audit": audit,
        "size_key_radii_in": key_radii, "style": st,
    }
    return fig, info
