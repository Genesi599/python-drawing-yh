# -*- coding: utf-8 -*-
"""embedding_regulatory_network -- Nature-style embedding + directed network overlay.

The figure is a 2-row x N-column facet grid built on an atlas embedding:

* every facet shows the same muted grey point cloud of all cells;
* each column is one source *state*: its cells are tinted as a soft coloured cloud;
* numbered nodes are fixed cell-type landmarks (caller supplies their xy positions,
  typically medians computed upstream);
* upper row: activation edges drawn as curved arrows (``-|>``);
* lower row: repression edges drawn as curved T-bars (``-|``), restricted to
  cross-state pairs;
* edge colour follows the source node, line width / head size encode the supplied
  display weight, and a per-column key at the bottom maps node numbers to labels.

The template is display-only.  It draws caller-supplied weights; it does not infer
regulatory activity, test significance or choose thresholds.  Filtering TAP / TRS
candidates and computing landmark coordinates belong to the analysis layer.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import FancyArrowPatch

FONT = "Arial"
BLACK = "#000000"

DEFAULT_STATE_PALETTE = (
    "#1E8DAB", "#6BA843", "#D45A56", "#7B5AC8",
    "#D08C34", "#5E8E9E", "#B56A9A", "#77823F",
)

# Defaults are tuned for a wide 2 x 4 page figure at the package-wide 8 pt font.
DEFAULT_STYLE: dict[str, Any] = {
    "fig_w": 13.8, "fig_h": 8.2, "dpi": 300,
    "left": 0.022, "right": 0.994, "top": 0.925, "bottom": 0.150,
    "wspace": 0.035, "hspace": 0.075,
    "pad_frac": 0.055,
    "font_size": 8.0,
    # grey atlas basemap + source-state cloud
    "bg_color": "#D7D7D7", "bg_size": 0.32, "bg_alpha": 0.50,
    "cloud_size": 0.40, "cloud_alpha": 0.16,
    # directed edges
    "edge_alpha": 0.88,
    "act_lw_min": 0.85, "act_lw_max": 3.75,
    "act_head_min": 9.0, "act_head_max": 15.0,
    "arrow_head_length": 0.50, "arrow_head_width": 0.30,
    "rep_lw_min": 0.85, "rep_lw_max": 3.55,
    "rep_head_min": 10.5, "rep_head_max": 14.0, "tbar_width": 0.38,
    "act_shrink": (8.5, 9.0), "rep_shrink": (8.5, 10.0),
    "rad_both": 0.26, "rad_default": 0.20,
    # nodes
    "node_size": 130.0, "source_node_size": 185.0,
    "node_edge_width": 0.6, "source_node_edge_width": 1.3,
    "source_ring_darken": 0.60, "node_number_color": "white",
    # text: all 8 pt, regular weight, pure black (node numbers are white on fills)
    "top_title_y": 0.962, "bottom_title_y": 0.5375,
    "legend_header_y": 0.108, "legend_first_line_y": 0.070,
    "legend_line_step": 0.029, "legend_max_lines": 3,
    "legend_side_pad_in": 0.08,
    # optional fixed (low, high) weight scale shared across calls; None = min/max
    "weight_range": None,
}


def _merge_style(style: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_STYLE)
    if style:
        unknown = set(style) - set(out)
        if unknown:
            raise KeyError(f"unknown style keys: {sorted(unknown)}")
        out.update(style)
    return out


def _mix(c1: Any, c2: Any, t: float) -> tuple[float, float, float]:
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(float(v) for v in a * (1.0 - t) + b * t)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _prepare_nodes(nodes: Sequence[Mapping[str, Any]], states: list[str], node_order: Sequence[str] | None,
                   state_colors: Mapping[str, str] | None, node_colors: Mapping[str, str] | None
                   ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str], list[str]]:
    if isinstance(nodes, (str, bytes)) or len(nodes) == 0:
        raise ValueError("nodes must be a non-empty sequence of mappings")
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for nd in nodes:
        try:
            nid = str(nd["id"])
            state = str(nd["state"])
            x = float(nd["x"])
            y = float(nd["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("each node needs id, state, numeric x and y") from exc
        _require(bool(nid), "node id cannot be empty")
        _require(nid not in seen, f"duplicate node id: {nid!r}")
        _require(state in states, f"node {nid!r}: state {state!r} is not in state_order")
        _require(np.isfinite(x) and np.isfinite(y), f"node {nid!r}: x/y must be finite")
        seen.add(nid)
        parsed.append({"id": nid, "label": str(nd.get("label", nid)), "state": state,
                       "x": x, "y": y, "color": nd.get("color")})
    for state in states:
        _require(any(nd["state"] == state for nd in parsed), f"state {state!r} has no nodes")

    if state_colors is None:
        resolved_state_colors = {s: DEFAULT_STATE_PALETTE[i % len(DEFAULT_STATE_PALETTE)]
                                 for i, s in enumerate(states)}
    else:
        missing = [s for s in states if s not in state_colors]
        if missing:
            raise KeyError(f"state_colors is missing states: {missing}")
        resolved_state_colors = {s: str(state_colors[s]) for s in states}
    for s, c in resolved_state_colors.items():
        try:
            to_rgb(c)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid state colour for {s!r}: {c!r}") from exc

    # per-node fill: explicit node colour > node_colors mapping > tint of state colour
    group_index: dict[str, int] = {}
    group_total: dict[str, int] = {s: sum(1 for nd in parsed if nd["state"] == s) for s in states}
    resolved_node_colors: dict[str, str] = {}
    for nd in parsed:
        nid, state = nd["id"], nd["state"]
        explicit = nd.get("color") or (node_colors or {}).get(nid)
        if explicit is not None:
            col = str(explicit)
        else:
            k = group_index.get(state, 0)
            n = group_total[state]
            tint = 0.30 * (k / (n - 1)) if n > 1 else 0.0
            col = to_hex(_mix(resolved_state_colors[state], "#FFFFFF", tint))
        try:
            to_rgb(col)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid node colour for {nid!r}: {col!r}") from exc
        resolved_node_colors[nid] = col
        group_index[state] = group_index.get(state, 0) + 1

    if node_order is None:
        order = [nd["id"] for nd in parsed]
    else:
        if isinstance(node_order, (str, bytes)):
            raise ValueError("node_order must be a sequence of node ids")
        order = [str(v) for v in node_order]
        _require(len(order) == len(set(order)), "node_order contains duplicate ids")
        _require(set(order) == seen, "node_order must contain every node id exactly once")
    return parsed, resolved_state_colors, resolved_node_colors, order


def _prepare_edges(edges: Sequence[Mapping[str, Any]] | None, kind: str, state_of: Mapping[str, str]) -> list[dict[str, Any]]:
    label = "activation" if kind == "activation" else "repression"
    if edges is None:
        return []
    parsed: list[dict[str, Any]] = []
    for raw in edges:
        try:
            source = str(raw["source"])
            target = str(raw["target"])
            weight = float(raw["weight"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} edge needs source, target and numeric weight") from exc
        if source not in state_of or target not in state_of:
            raise KeyError(f"{label} edge endpoint is not a node: {source!r} -> {target!r}")
        _require(source != target, f"{label} self edges are not supported: {source!r}")
        _require(np.isfinite(weight) and weight > 0, f"{label} edge {source!r}->{target!r}: weight must be positive and finite")
        if kind == "repression":
            _require(state_of[source] != state_of[target],
                     f"repression edge {source!r}->{target!r} must connect different states")
        parsed.append({"source": source, "target": target, "weight": weight})
    return parsed


def _measure_text(fig, renderer, text: str, fontsize: float) -> float:
    """Return rendered text width in inches (temporary artist is removed)."""
    probe = fig.text(0.0, 0.0, text, fontsize=fontsize, family=FONT, color=BLACK)
    bbox = probe.get_window_extent(renderer)
    probe.remove()
    return bbox.width / fig.dpi


def _wrap_legend(fig, renderer, items: Sequence[str], avail_in: float, fontsize: float) -> list[str]:
    """Greedy width-measured wrap of numbered node labels into legend lines."""
    sep = "   "
    sep_w = _measure_text(fig, renderer, sep, fontsize)
    lines: list[str] = []
    current, current_w = "", 0.0
    for item in items:
        item_w = _measure_text(fig, renderer, item, fontsize)
        if item_w > avail_in:
            raise ValueError(f"legend label is wider than its column: {item!r}")
        if not current:
            current, current_w = item, item_w
        elif current_w + sep_w + item_w <= avail_in:
            current += sep + item
            current_w += sep_w + item_w
        else:
            lines.append(current)
            current, current_w = item, item_w
    if current:
        lines.append(current)
    return lines


def embedding_regulatory_network(coords: Any, labels: Any, *,
                                 nodes: Sequence[Mapping[str, Any]],
                                 activation_edges: Sequence[Mapping[str, Any]] | None = None,
                                 repression_edges: Sequence[Mapping[str, Any]] | None = None,
                                 state_order: Sequence[str] | None = None,
                                 state_colors: Mapping[str, str] | None = None,
                                 node_colors: Mapping[str, str] | None = None,
                                 node_order: Sequence[str] | None = None,
                                 activation_title: str = "Activation arrows",
                                 repression_title: str = "Repression T-bars (cross-state only)",
                                 style: Mapping[str, Any] | None = None) -> tuple[plt.Figure, dict[str, Any]]:
    """Draw an embedding with a two-row directed regulatory-network overlay.

    Parameters
    ----------
    coords : array-like, shape (N, 2)
        Embedding coordinates (UMAP / t-SNE / any 2-D layout) for all cells.
    labels : sequence of length N
        State label per cell; cells whose label equals a column state form that
        column's tinted source cloud.  Other labels remain in the grey basemap.
    nodes : sequence of mappings
        Fixed landmarks with keys ``id``, ``state``, ``x``, ``y``; optional
        ``label`` (display name, default ``id``) and ``color``.  Coordinates are
        supplied by the caller, e.g. medians of fine cell types computed upstream.
        States appear as columns in ``state_order`` (or first-seen node order).
    activation_edges, repression_edges : sequences of mappings or None
        Directed edges with keys ``source``, ``target``, ``weight`` (positive).
        ``source`` must belong to the column's source state; activation edges may
        be within or across states and are drawn as curved ``-|>`` arrows.
        Repression edges must connect different states and are drawn as curved
        ``-|`` T-bars.  Both rows show the same fixed nodes and basemap.
    state_order : sequence of str, optional
        Column order, left to right.  Every state must have at least one node.
    state_colors : mapping, optional
        State name -> base colour (cloud tint and default node/edge family).
        Defaults to :data:`DEFAULT_STATE_PALETTE`.
    node_colors : mapping, optional
        Node id -> fill colour.  A colour supplied on the node itself wins;
        otherwise the state colour is used with a light per-state tint gradient.
    node_order : sequence of str, optional
        Node numbering order (1-based in the legend).  Defaults to ``nodes`` order.
    activation_title, repression_title : str
        Row titles centred above each row.
    style : mapping, optional
        Overrides for :data:`DEFAULT_STYLE` (geometry, sizes, widths, alpha).

    Returns
    -------
    fig, info : tuple
        ``info`` contains ``axes`` (2 x n_columns), ``positions``, ``node_numbers``,
        ``state_order``, ``node_order``, ``edge_counts``, ``edge_artists``,
        ``legend_texts``, ``audit`` and the resolved ``style``.

    Notes
    -----
    Edge weights are display values.  Without ``style["weight_range"]`` they are
    min-max normalised across all activation and repression edges supplied, so
    the thinnest line maps to the minimum width and the thickest to the maximum.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError("coords must be a non-empty (N, 2) array")
    if not np.isfinite(arr).all():
        raise ValueError("coords must be finite")
    if isinstance(labels, (str, bytes)):
        raise ValueError("labels must be a sequence of state names, one per cell")
    lab = np.asarray(list(labels))
    _require(lab.ndim == 1 and len(lab) == arr.shape[0], "labels must have one entry per cell")

    st = _merge_style(style)
    fontsize = float(st["font_size"])
    states = [str(s) for s in (state_order if state_order is not None else dict.fromkeys(str(nd["state"]) for nd in nodes))]
    _require(len(states) > 0, "state_order cannot be empty")
    _require(len(states) == len(set(states)), "state_order contains duplicate states")
    parsed_nodes, scolors, ncolors, order = _prepare_nodes(nodes, states, node_order, state_colors, node_colors)
    for nd in parsed_nodes:
        # label strings may be used in the key whether or not a node is highlighted
        _require(bool(nd["label"].strip()), f"node {nd['id']!r}: label cannot be empty")

    by_id = {nd["id"]: nd for nd in parsed_nodes}
    state_of = {nd["id"]: nd["state"] for nd in parsed_nodes}
    activation = _prepare_edges(activation_edges, "activation", state_of)
    repression = _prepare_edges(repression_edges, "repression", state_of)
    _require(bool(activation) or bool(repression), "provide at least one activation or repression edge")

    # --- shared grey/orange weight scale across the two rows ---
    all_weights = np.array([e["weight"] for e in activation + repression], dtype=float)
    weight_range = st.get("weight_range")
    if weight_range is None:
        lo, hi = float(all_weights.min()), float(all_weights.max())
    else:
        lo, hi = float(weight_range[0]), float(weight_range[1])
        _require(hi > lo, "style['weight_range'] must satisfy high > low")

    def wnorm(w: float) -> float:
        if hi - lo <= 1e-12:
            return 0.5
        return float(np.clip((w - lo) / (hi - lo), 0.0, 1.0))

    # --- limits include the node landmarks so no glyph is clipped ---
    xs, ys = arr[:, 0], arr[:, 1]
    nx = np.array([nd["x"] for nd in parsed_nodes]); ny = np.array([nd["y"] for nd in parsed_nodes])
    xmin, xmax = float(min(xs.min(), nx.min())), float(max(xs.max(), nx.max()))
    ymin, ymax = float(min(ys.min(), ny.min())), float(max(ys.max(), ny.max()))
    xspan, yspan = xmax - xmin, ymax - ymin
    _require(xspan > 0 and yspan > 0, "coords must span a non-zero area in both dimensions")
    px, py = float(st["pad_frac"]) * xspan, float(st["pad_frac"]) * yspan
    xlim, ylim = (xmin - px, xmax + px), (ymin - py, ymax + py)
    center = np.array([(xlim[0] + xlim[1]) / 2.0, (ylim[0] + ylim[1]) / 2.0])

    fig_w, fig_h, dpi = float(st["fig_w"]), float(st["fig_h"]), int(st["dpi"])
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="white")
    grid = fig.add_gridspec(2, len(states), left=float(st["left"]), right=float(st["right"]),
                            top=float(st["top"]), bottom=float(st["bottom"]),
                            wspace=float(st["wspace"]), hspace=float(st["hspace"]))
    axes = np.empty((2, len(states)), dtype=object)
    col_boxes = []
    for r in range(2):
        for c in range(len(states)):
            ax = fig.add_subplot(grid[r, c])
            axes[r, c] = ax
            ax.set_facecolor("white")
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                col_boxes.append(ax.get_position())

    # pair set per row decides whether an edge gets the 'both directions' arc
    pair_sets = {
        "activation": {(e["source"], e["target"]) for e in activation},
        "repression": {(e["source"], e["target"]) for e in repression},
    }
    edge_by_row = {"activation": activation, "repression": repression}
    mode_by_row = {0: "activation", 1: "repression"}
    edge_counts: dict[str, dict[str, int]] = {"activation": {}, "repression": {}}
    edge_artists: dict[tuple[str, str], list[FancyArrowPatch]] = {}
    node_numbers = {nid: i + 1 for i, nid in enumerate(order)}

    for r in range(2):
        mode = mode_by_row[r]
        for c, state in enumerate(states):
            ax = axes[r, c]
            # 1) shared muted basemap
            ax.scatter(xs, ys, s=float(st["bg_size"]), c=str(st["bg_color"]), alpha=float(st["bg_alpha"]),
                       linewidths=0, rasterized=True, zorder=1)
            # 2) tinted source-state cloud
            mask = lab == state
            if np.any(mask):
                ax.scatter(xs[mask], ys[mask], s=float(st["cloud_size"]), c=scolors[state],
                           alpha=float(st["cloud_alpha"]), linewidths=0, rasterized=True, zorder=2)
            # 3) edges whose source belongs to this column's state
            incoming_all = edge_by_row[mode]
            edges = [e for e in incoming_all if state_of[e["source"]] == state]
            counts = []
            pair_set = pair_sets[mode]
            for e in sorted(edges, key=lambda d: d["weight"]):
                s, t, val = e["source"], e["target"], e["weight"]
                p1 = np.array([by_id[s]["x"], by_id[s]["y"]]); p2 = np.array([by_id[t]["x"], by_id[t]["y"]])
                vec = p2 - p1
                mid = (p1 + p2) / 2.0
                cross = vec[0] * (center[1] - mid[1]) - vec[1] * (center[0] - mid[0])
                if (t, s) in pair_set:
                    rad = float(st["rad_both"])
                else:
                    rad = float(st["rad_default"]) if cross >= 0 else -float(st["rad_default"])
                wn = wnorm(val)
                color = ncolors[s]
                if mode == "activation":
                    lw = float(st["act_lw_min"]) + (float(st["act_lw_max"]) - float(st["act_lw_min"])) * wn
                    ms = float(st["act_head_min"]) + (float(st["act_head_max"]) - float(st["act_head_min"])) * wn
                    sa, sb = (float(v) for v in st["act_shrink"])
                    patch = FancyArrowPatch(
                        tuple(p1), tuple(p2), connectionstyle=f"arc3,rad={rad:.4f}",
                        arrowstyle=f"-|>,head_length={float(st['arrow_head_length']):.3f},head_width={float(st['arrow_head_width']):.3f}",
                        mutation_scale=ms, linewidth=lw, color=color, alpha=float(st["edge_alpha"]),
                        shrinkA=sa, shrinkB=sb, zorder=4,
                    )
                else:
                    lw = float(st["rep_lw_min"]) + (float(st["rep_lw_max"]) - float(st["rep_lw_min"])) * wn
                    ms = float(st["rep_head_min"]) + (float(st["rep_head_max"]) - float(st["rep_head_min"])) * wn
                    sa, sb = (float(v) for v in st["rep_shrink"])
                    patch = FancyArrowPatch(
                        tuple(p1), tuple(p2), connectionstyle=f"arc3,rad={rad:.4f}",
                        arrowstyle=f"|-|,widthA=0.0,widthB={float(st['tbar_width']):.3f}",
                        mutation_scale=ms, linewidth=lw, color=color, alpha=float(st["edge_alpha"]),
                        shrinkA=sa, shrinkB=sb, zorder=4,
                    )
                ax.add_patch(patch)
                counts.append({"source": s, "target": t, "weight": float(val), "w_norm": wn})
            edge_counts[mode][state] = len(edges)
            edge_artists[(mode, state)] = list(ax.patches)
            # 4) fixed numbered nodes; source-state nodes are enlarged with a dark ring
            for nd in parsed_nodes:
                nid = nd["id"]
                src = nd["state"] == state
                ax.scatter([nd["x"]], [nd["y"]], s=float(st["source_node_size"] if src else st["node_size"]),
                           color=ncolors[nid], edgecolors=to_hex(_mix(scolors[nd["state"]], "#000000", 1.0 - float(st["source_ring_darken"])))
                           if src else "white",
                           linewidths=float(st["source_node_edge_width"] if src else st["node_edge_width"]),
                           zorder=7 if src else 6)
                ax.text(nd["x"], nd["y"], str(node_numbers[nid]), color=str(st["node_number_color"]),
                        fontsize=fontsize, family=FONT, fontweight="normal", ha="center", va="center", zorder=8)

    # --- titles and bottom key: 8 pt, regular, pure black ---
    fig.text(0.5, float(st["top_title_y"]), str(activation_title), fontsize=fontsize, family=FONT,
             fontweight="normal", color=BLACK, ha="center", va="center")
    fig.text(0.5, float(st["bottom_title_y"]), str(repression_title), fontsize=fontsize, family=FONT,
             fontweight="normal", color=BLACK, ha="center", va="center")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_texts = []
    legend_lines: dict[str, list[str]] = {}
    pad_in = float(st["legend_side_pad_in"])
    max_lines = int(st["legend_max_lines"])
    for c, state in enumerate(states):
        box = col_boxes[c]
        cx = box.x0 + box.width / 2.0
        header = fig.text(cx, float(st["legend_header_y"]), state, fontsize=fontsize, family=FONT,
                          fontweight="normal", color=BLACK, ha="center", va="center")
        legend_texts.append(header)
        if _measure_text(fig, renderer, state, fontsize) > box.width * fig_w - 2 * pad_in:
            raise ValueError(f"state name is wider than its legend column: {state!r}")
        items = [f"{node_numbers[nd['id']]} {nd['label']}" for nd in sorted(
            (n for n in parsed_nodes if n["state"] == state), key=lambda n: node_numbers[n["id"]])]
        lines = _wrap_legend(fig, renderer, items, box.width * fig_w - 2 * pad_in, fontsize)
        if len(lines) > max_lines:
            raise ValueError(f"legend for state {state!r} needs {len(lines)} lines; maximum is {max_lines}")
        legend_lines[state] = lines
        for k, line in enumerate(lines):
            y = float(st["legend_first_line_y"]) - k * float(st["legend_line_step"])
            legend_texts.append(fig.text(cx, y, line, fontsize=fontsize, family=FONT, fontweight="normal",
                                         color=BLACK, ha="center", va="center"))

    from ..layout_audit import audit_layout
    audit = audit_layout(fig, label="embedding_regulatory_network", raise_on_fail=False, verbose=False)
    info: dict[str, Any] = {
        "axes": axes,
        "positions": {nd["id"]: np.array([nd["x"], nd["y"]], dtype=float) for nd in parsed_nodes},
        "node_numbers": node_numbers,
        "state_order": states,
        "node_order": order,
        "edge_counts": edge_counts,
        "edge_artists": edge_artists,
        "edge_records": {"activation": activation, "repression": repression},
        "legend_lines": legend_lines,
        "legend_texts": legend_texts,
        "audit": audit,
        "style": st,
    }
    return fig, info
