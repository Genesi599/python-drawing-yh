"""Compact directional chord diagrams with rim gene annotations.

This template promotes the approved retina CellChat panel to the reusable
library.  It combines three coordinated annotation tiers:

* inner coloured arcs and selected directed gradient ribbons (the canonical
  ``drawing_yh.chord`` renderer);
* ligand / receptor symbols on the outer side of the same cell-type arcs;
* cell-type names outside a segmented circular ring, where each coloured ring
  segment inherits the angular span and exact colour of its inner arc.

The approved configuration is deliberately tight: fixed 7 pt labels are the
limiting footprint.  Use :func:`audit_rim_annotated_chord` on the returned
figure before export; it measures rotated text rectangles in actual display
pixels and reports text-to-text and ring-to-text clearances in points.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.text import Text

from ._mpl_chord.chord_diagram import chord_diagram as _base_chord


# Approved retina paper-panel settings.  The nominal canvas is smaller than
# the exported footprint because the outer annotations extend beyond it.
DEFAULT_FIGSIZE = (1.98, 1.98)
DEFAULT_DPI = 300
DEFAULT_FONT_SIZE = 7.0
DEFAULT_RIM_RADIUS = 1.010
DEFAULT_CELL_RADIUS = 1.9995
DEFAULT_RING_RADIUS = 1.974
DEFAULT_RING_LINEWIDTH = 1.5


def _oriented_rect(t, renderer):
    """Return the four display-pixel corners of a rotated Text in order."""
    rot = float(t.get_rotation())
    t.set_rotation(0.0)
    bb = t.get_window_extent(renderer)
    t.set_rotation(rot)
    anchor = t.get_transform().transform(t.get_position())
    th = math.radians(rot)
    c, s = math.cos(th), math.sin(th)
    dx0, dx1 = bb.x0 - anchor[0], bb.x1 - anchor[0]
    dy0, dy1 = bb.y0 - anchor[1], bb.y1 - anchor[1]
    return [
        np.array([
            anchor[0] + dx * c - dy * s,
            anchor[1] + dx * s + dy * c,
        ])
        for dx, dy in ((dx0, dy0), (dx1, dy0), (dx1, dy1), (dx0, dy1))
    ]


def _sat_overlap(poly1, poly2, tol=0.35):
    """Minimum penetration depth for two convex polygons, or None if separate."""
    min_pen = float("inf")
    for poly in (poly1, poly2):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(axis)
            if norm < 1e-12:
                continue
            axis = axis / norm
            p1 = [float(np.dot(q, axis)) for q in poly1]
            p2 = [float(np.dot(q, axis)) for q in poly2]
            overlap = min(max(p1), max(p2)) - max(min(p1), min(p2))
            if overlap <= tol:
                return None
            min_pen = min(min_pen, overlap)
    return float(min_pen)


def _point_segment_distance(p, a, b):
    v = b - a
    if v.dot(v) == 0:
        return float(np.linalg.norm(p - a))
    tt = np.clip((p - a).dot(v) / v.dot(v), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + tt * v)))


def _polygon_distance(a, b):
    return float(min(
        min(_point_segment_distance(p, b[k], b[(k + 1) % len(b)]) for p in a for k in range(len(b))),
        min(_point_segment_distance(p, a[k], a[(k + 1) % len(a)]) for p in b for k in range(len(a))),
    ))


def rim_annotated_directional_chord(
    matrix,
    names=None,
    colors=None,
    *,
    edge_direction_colors=None,
    rim_labels=None,
    figsize=DEFAULT_FIGSIZE,
    dpi=DEFAULT_DPI,
    font_size=DEFAULT_FONT_SIZE,
    rim_radius=DEFAULT_RIM_RADIUS,
    cell_radius=DEFAULT_CELL_RADIUS,
    ring_radius=DEFAULT_RING_RADIUS,
    ring_linewidth=DEFAULT_RING_LINEWIDTH,
    ring=True,
    width=0.10,
    chordwidth=0.55,
    pad=3.0,
    gap=0.0,
    intra_gap=0.5,
    sort="distance",
    alpha=1.0,
    plot_audit=True,
    **kwargs,
):
    """Draw selected directional links with radial cell-type and gene labels.

    Parameters
    ----------
    matrix : square DataFrame or array
        Directed source (rows) -> target (columns) weights.  Ribbon width is
        proportional to these values; for per-LR ribbons the caller should sum
        only the selected ligand-receptor events, not the parent cell-pair
        total.
    names : sequence of str, optional
        Node order.  Required for ndarray input and recommended for DataFrames.
    colors : mapping or sequence of hex colours
        Cell-type categorical colours, shared by inner arcs, their matching
        outer ring segments, and optional source-coloured fallback ribbons.
    edge_direction_colors : mapping, optional
        ``{(source, target): hex}`` per-edge ribbon colours (``(i, j)`` integer
        keys are also accepted).  The saturated colour fades toward its light
        receiver end, and the receiver stripe follows the same colour.
    rim_labels : sequence of mappings, optional
        Each item requires ``node`` and ``text`` and may include ``angle``
        (standard polar degrees), ``role``, ``events`` and other metadata.
        Omitted angles are spread evenly over that node's own template arc.
        Symbols can be placed on any node; ligand/receptor semantics are kept
        as metadata and can be exported beside the figure.
    figsize, dpi : tuple, int
        Figure size in inches and rasterisation/export resolution.  Audit
        geometry uses this dpi, so the displayed clearances match export.
    font_size : float
        One size for all gene and cell-type labels; pure black Arial regular
        via drawing_yh's package settings.  Default 7 pt for a manuscript panel.
    rim_radius, cell_radius, ring_radius : float
        Radii in template data units.  Keep the ring between the farthest rim
        gene box and nearest cell-type box; use the audit to verify clearance.
    ring_linewidth : float
        Stroke width in points for the coloured outer ring segments.
    ring : bool
        Draw one solid outer arc per cell type at ``ring_radius``.  Its
        start/end angles and RGB colour are taken exactly from the inner arc.
    width, chordwidth, pad, gap, intra_gap, sort, alpha
        Forwarded to the canonical gradient chord renderer.
    plot_audit : bool
        Run :func:`audit_rim_annotated_chord` immediately (default True).

    Returns
    -------
    dict
        ``fig``, ``ax``, ``geometry`` (exact sector and link angles),
        ``gene_labels`` and ``ring_segments`` (each with its matplotlib artist
        and plotted metadata), plus the final audit report when enabled.
    """
    if isinstance(matrix, pd.DataFrame):
        df = matrix.copy()
        if names is None:
            names = list(df.index)
        df = df.reindex(index=list(names), columns=list(names))
        values = df.to_numpy(dtype=float)
        source_label, target_label = list(names), list(names)
    else:
        values = np.asarray(matrix, dtype=float)
        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ValueError("matrix must be square")
        if names is None:
            names = [f"N{i + 1}" for i in range(values.shape[0])]
        source_label = target_label = list(names)
    names = [str(n) for n in names]
    source_label = [str(n) for n in source_label]
    target_label = [str(n) for n in target_label]
    if len(set(names)) != len(names):
        raise ValueError("node names must be unique; keep repeated gene symbols in rim_labels")
    if values.shape != (len(names), len(names)):
        raise ValueError("names must match both matrix axes")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("matrix values must be finite and non-negative")
    if np.diag(values).any():
        # Directed self-links use a special donor shape and cannot carry the
        # same source->receiver gradient geometry as inter-cell links.
        raise ValueError("self-links are not supported by this outer-annotation template")

    if colors is None:
        raise ValueError("colors is required: use one categorical colour per node")
    if isinstance(colors, Mapping):
        color_list = [to_hex(colors[n]) for n in names]
    else:
        color_list = [to_hex(c) for c in colors]
        if len(color_list) != len(names):
            raise ValueError("one colour per node is required")
    if len(set(c.lower() for c in color_list)) != len(color_list):
        # Not a mathematical requirement, but matching the outer ring by
        # colour only makes sense for a categorical palette.
        raise ValueError("cell-type colours must be unique to map the ring unambiguously")

    idx = {n: i for i, n in enumerate(names)}
    edge_idx = {}
    if edge_direction_colors:
        for key, colour in edge_direction_colors.items():
            if key in idx and key in target_label:
                i, j = names.index(key), names.index(key)
            elif isinstance(key, tuple) and len(key) == 2:
                a, b = key
                if isinstance(a, str):
                    if a not in idx:
                        raise ValueError(f"unknown edge source {a!r}")
                    i = idx[a]
                else:
                    i = int(a)
                if isinstance(b, str):
                    if b not in target_label:
                        raise ValueError(f"unknown edge target {b!r}")
                    j = target_label.index(b)
                else:
                    j = int(b)
            else:
                raise ValueError(f"edge key must be (source, target), got {key!r}")
            if not (0 <= i < len(names) and 0 <= j < len(names)):
                raise ValueError(f"edge index out of range: {(i, j)}")
            edge_idx[(i, j)] = to_hex(colour)

    if rim_labels is None:
        rim_labels = []
    grouped = defaultdict(list)
    for position, spec in enumerate(rim_labels):
        if not isinstance(spec, Mapping) or "node" not in spec or "text" not in spec:
            raise ValueError("each rim label needs a mapping with 'node' and 'text'")
        if str(spec["node"]) not in idx:
            raise ValueError(f"rim label {spec['text']!r} refers to unknown node {spec['node']!r}")
        if not str(spec["text"]).strip():
            raise ValueError("rim label text must be non-empty")
        item = dict(spec)
        item["node"] = str(item["node"])
        item["text"] = str(item["text"])
        if item.get("angle") is not None:
            item["angle"] = float(item["angle"])
        grouped[item["node"]].append((position, item))

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    # Axes-position convention used by the approved compact panel.  The final
    # footprint is computed from rendered artists at export, not from figsize.
    plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    geom = {}
    _base_chord(
        values, names=names, colors=color_list, ax=ax,
        use_gradient=True, directed=True, sort=sort,
        pad=pad, chordwidth=chordwidth, width=width, gap=gap,
        intra_gap=intra_gap, rotate_names=True, show=False,
        fontsize=font_size, alpha=alpha,
        edge_direction_colors=edge_idx or None, geometry_out=geom, **kwargs,
    )
    fig.canvas.draw()

    native = list(ax.texts)
    if len(native) != len(names):
        raise RuntimeError("template did not create the expected native labels")
    for t in native:
        t.set_visible(False)
    cell_artists = []
    for i, node in enumerate(names):
        angle = 0.5 * (float(geom["arc"][i][0]) + float(geom["arc"][i][1]))
        rot, ha, va = native[i].get_rotation(), native[i].get_ha(), native[i].get_va()
        cell_artists.append(ax.text(
            cell_radius * math.cos(math.radians(angle)),
            cell_radius * math.sin(math.radians(angle)), node,
            rotation=rot, ha=ha, va=va, rotation_mode="anchor",
            fontsize=font_size, color="black", clip_on=False, zorder=20,
        ))

    gene_records = []
    for node in names:
        sector = idx[node]
        a0, a1 = map(float, geom["arc"][sector])
        items = sorted(grouped.get(node, []), key=lambda pair: pair[0])
        missing = [k for k, (_, spec) in enumerate(items) if spec.get("angle") is None]
        auto_angles = dict(zip(missing, np.linspace(a0 + 0.12 * (a1 - a0), a1 - 0.12 * (a1 - a0), len(missing)))) if missing else {}
        for k, (_, spec) in enumerate(items):
            angle = float(spec.get("angle", auto_angles.get(k)))
            if not (a0 - 1e-9 <= angle <= a1 + 1e-9):
                raise ValueError(f"rim label {spec['text']!r} on {node!r} at {angle:g} degrees is outside its own arc [{a0:.2f}, {a1:.2f}]")
            right = math.cos(math.radians(angle)) >= 0
            rot = angle if right else angle - 180.0
            ha = "left" if right else "right"
            t = ax.text(
                rim_radius * math.cos(math.radians(angle)),
                rim_radius * math.sin(math.radians(angle)), spec["text"],
                rotation=rot, ha=ha, va="center", rotation_mode="anchor",
                fontsize=font_size, color="black", clip_on=False, zorder=25,
            )
            rec = {k: v for k, v in spec.items() if k not in ("angle", "node")}
            rec.update({
                "node": node, "angle": angle, "rotation_deg": rot, "ha": ha,
                "radius_units": rim_radius, "font_pt": font_size, "text_artist": t,
            })
            gene_records.append(rec)
    gene_records.sort(key=lambda r: (idx[r["node"]], r["angle"], r["text"]))

    ring_records = []
    if ring:
        for i, node in enumerate(names):
            a0, a1 = map(float, geom["arc"][i])
            ang = np.deg2rad(np.linspace(a0, a1, max(24, int(round((a1 - a0) * 3)) + 1)))
            line, = ax.plot(
                ring_radius * np.cos(ang), ring_radius * np.sin(ang), color=color_list[i],
                linewidth=ring_linewidth, solid_capstyle="round", alpha=1.0,
                clip_on=False, zorder=18,
            )
            line.set_gid(f"celltype_ring_segment_{i}_{node}")
            ring_records.append({
                "cell_type": node, "start_deg": a0, "end_deg": a1,
                "span_deg": a1 - a0, "radius_units": ring_radius,
                "hex_color": color_list[i], "linewidth_pt": ring_linewidth,
                "line_artist": line,
            })

    fig.canvas.draw()
    result = {
        "fig": fig, "ax": ax, "geometry": geom, "names": names,
        "colors": color_list, "edge_direction_colors": edge_idx,
        "gene_labels": gene_records, "ring_segments": ring_records,
        "cell_labels": [{"cell_type": n, "text_artist": t, "radius_units": cell_radius} for n, t in zip(names, cell_artists)],
        "font_size_pt": font_size, "rim_radius": rim_radius,
        "cell_radius": cell_radius, "ring_radius": ring_radius, "ring_linewidth": ring_linewidth,
    }
    if plot_audit:
        result["audit"] = audit_rim_annotated_chord(result)
    return result


def audit_rim_annotated_chord(result, *, tolerance_px=0.35, raise_on_failure=True):
    """Audit the rendered text system, ring correspondence and free gaps.

    Overlap uses separating axes on the rotated text rectangles at the actual
    figure dpi.  The clearance report additionally measures the smallest
    positive rectangle-to-rectangle distance in points.  ``outside`` compares
    text rectangles against the figure's tight bounding box; export with
    ``bbox_inches='tight'`` and a positive pad.
    """
    fig, ax = result["fig"], result["ax"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    tx0, ty0, tx1, ty1 = tight.x0 * fig.dpi, tight.y0 * fig.dpi, tight.x1 * fig.dpi, tight.y1 * fig.dpi
    visible = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes, outside = {}, []
    for i, t in enumerate(visible):
        poly = np.asarray(_oriented_rect(t, renderer), dtype=float)
        boxes[i] = (poly, t)
        if (poly[:, 0].min() < tx0 - 0.5 or poly[:, 1].min() < ty0 - 0.5
                or poly[:, 0].max() > tx1 + 0.5 or poly[:, 1].max() > ty1 + 0.5):
            outside.append(t.get_text())
    overlaps, separations = [], []
    for i in boxes:
        for j in boxes:
            if j <= i:
                continue
            pen = _sat_overlap(boxes[i][0], boxes[j][0], tol=tolerance_px)
            if pen is not None:
                overlaps.append((boxes[i][1].get_text(), boxes[j][1].get_text(), round(float(pen), 2)))
            d = _polygon_distance(boxes[i][0], boxes[j][0]) * 72.0 / float(fig.dpi)
            separations.append((d, boxes[i][1].get_text(), boxes[j][1].get_text()))
    separations.sort()

    inv = ax.transData.inverted()
    def radial_span(t):
        poly_data = inv.transform(np.asarray(_oriented_rect(t, renderer), dtype=float))
        rr = np.hypot(poly_data[:, 0], poly_data[:, 1])
        return float(rr.min()), float(rr.max())
    gene_span = {f'{g["node"]}:{g["text"]}@{g["angle"]:.2f}': radial_span(g["text_artist"]) for g in result["gene_labels"]}
    cell_span = {c["cell_type"]: radial_span(c["text_artist"]) for c in result["cell_labels"]}
    ring_check = {"enabled": bool(result["ring_segments"])}
    if result["ring_segments"]:
        gene_peak = max(v[1] for v in gene_span.values()) if gene_span else float("-inf")
        cell_floor = min(v[0] for v in cell_span.values())
        ring_r = float(result["ring_radius"])
        ax_width_in = float(ax.get_position().width * fig.get_figwidth())
        units_per_point = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax_width_in * 72.0)
        halfstroke = 0.5 * float(result["ring_linewidth"]) * units_per_point
        colors_match = all(to_hex(s["line_artist"].get_color()).lower() == s["hex_color"].lower() for s in result["ring_segments"])
        angles_match = []
        for s in result["ring_segments"]:
            xd = np.asarray(s["line_artist"].get_xdata(), dtype=float)
            yd = np.asarray(s["line_artist"].get_ydata(), dtype=float)
            ang = np.deg2rad(np.linspace(s["start_deg"], s["end_deg"], len(xd)))
            angles_match.append(bool(np.allclose(xd, ring_r * np.cos(ang), rtol=0, atol=1e-3)
                                     and np.allclose(yd, ring_r * np.sin(ang), rtol=0, atol=1e-3)))
        ring_check.update({
            "radius_units": ring_r, "linewidth_pt": result["ring_linewidth"], "n_segments": len(result["ring_segments"]),
            "one_segment_per_cell_type": [s["cell_type"] for s in result["ring_segments"]] == result["names"],
            "colors_match_inner_arc_exactly": bool(colors_match),
            "start_end_match_inner_arc_exactly": bool(all(angles_match)),
            "gene_text_max_radius_units": round(float(gene_peak), 4),
            "cell_text_min_radius_units": round(float(cell_floor), 4),
            "gap_gene_to_ring_units": round(ring_r - float(gene_peak), 4),
            "gap_ring_to_cell_units": round(float(cell_floor) - ring_r, 4),
            "inside_text_gap": bool(gene_peak < ring_r < cell_floor),
            "gene_to_ring_stroke_clearance_pt": round(float((ring_r - gene_peak - halfstroke) / units_per_point), 3),
            "ring_stroke_to_cell_clearance_pt": round(float((cell_floor - ring_r - halfstroke) / units_per_point), 3),
        })
    arcs_ok = all(
        float(result["geometry"]["arc"][result["names"].index(g["node"])][0]) - 1e-9 <= g["angle"]
        <= float(result["geometry"]["arc"][result["names"].index(g["node"])][1]) + 1e-9
        for g in result["gene_labels"]
    )
    report = {
        "figsize_nominal_in": tuple(float(x) for x in fig.get_size_inches()),
        "audit_dpi": float(fig.dpi),
        "tight_output_size_in": (round(float(tight.width), 3), round(float(tight.height), 3)),
        "tight_pixels_300dpi_before_export_pad": (int(round(float(tight.width) * 300)), int(round(float(tight.height) * 300))),
        "font_pt": float(result["font_size_pt"]), "font_family": "Arial", "font_weight": "regular", "text_color": "#000000",
        "n_visible_text_items": len(visible), "n_rim_genes": len(result["gene_labels"]), "n_cell_labels": len(result["cell_labels"]),
        "overlap": len(overlaps), "outside": len(outside), "overlap_detail": overlaps, "outside_detail": outside,
        "min_text_bbox_gap_pt": round(float(separations[0][0]), 3) if separations else None,
        "closest_text_pair": list(separations[0][1:]) if separations else [],
        "all_gene_angles_inside_own_sector_arc": bool(arcs_ok),
        "pitch_ratio": "N/A (radial circumferential label system, no linear row/column tick grid)",
        "marker_ratio": "N/A (no scatter markers; ribbon width encodes matrix weight)",
        "celltype_ring": ring_check,
    }
    failed = bool(overlaps or outside or not arcs_ok or (separations and separations[0][0] <= 0))
    if ring_check.get("enabled"):
        failed = failed or not (
            ring_check["one_segment_per_cell_type"] and ring_check["colors_match_inner_arc_exactly"]
            and ring_check["start_end_match_inner_arc_exactly"] and ring_check["inside_text_gap"]
            and ring_check["gene_to_ring_stroke_clearance_pt"] > 0 and ring_check["ring_stroke_to_cell_clearance_pt"] > 0
        )
    if failed and raise_on_failure:
        raise ValueError(f"rim-annotated chord layout failed audit: {report}")
    return report


__all__ = ["rim_annotated_directional_chord", "audit_rim_annotated_chord"]
