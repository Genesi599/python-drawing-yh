# SOURCE: original
"""Compact direction-aware running-enrichment gallery for GSEA themes.

The renderer takes already-computed running enrichment vectors, hit indices and
native GSEA statistics. It does not run GSEA, pool FDR across libraries or
choose biological terms; those steps stay in the analysis workflow.

Design contract (approved Retina Aging three-database theme figure, 2026-12-24)
-----------------------------------------------------------------------------
* Two or more named groups (for example tissues) are placed side by side; each
  group has one heading and a two-column grid of miniature running-ES panels.
* Rows encode direction: positive NES (Old-up) above, negative NES (Old-down)
  below. A group may have a single panel in a row by using a half-integer
  column (``col=0.5``), which centres it over the two-column grid.
* Each group owns an up colour and a down colour. Traces and the endpoint
  colours of the rank-metric strip use those exact colours; title ribbons use
  a lighter tint so regular-weight black 8 pt text remains legible.
* Every panel shows the fine-dotted running-ES trace, black member-hit ticks,
  a diverging rank-gradient strip and a compact grey NES / FDR q plaque.
* A neutral dashed divider runs through the whitespace between groups without
  crossing text or data. The only external legend is the colour/direction key.
* Geometry is in inches. Default mini panels are 1.95 x 1.05 in; all visible
  text remains 8 pt Arial regular black. Callers perform project-specific
  plotting-table export and final ``audit_layout`` on the returned figure.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter

__all__ = ["gsea_running_es_gallery"]

_BLACK = "#000000"
_GREY_BOX = "#EDEEF0"


def _mix(color: str, white_fraction: float) -> str:
    c = np.asarray(to_rgb(color), dtype=float)
    out = c * (1.0 - white_fraction) + white_fraction
    return "#%02X%02X%02X" % tuple(int(round(v * 255)) for v in out)


def _signed(v: float, nd: int = 2) -> str:
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    sign = "+" if v > 0 else ("\u2212" if v < 0 else "")
    return sign + f"{abs(v):.{nd}f}"


def _fmt_q(q: float) -> str:
    if q <= 0:
        return "<0.001"
    if q < 0.001:
        return f"{q:.6f}"
    if q < 0.01:
        return f"{q:.5f}"
    if q < 0.1:
        return f"{q:.4f}"
    return f"{q:.3f}"


def _tick_nd(ticks: Sequence[float]) -> int:
    for nd in range(0, 7):
        if all(abs(round(float(t), nd) - float(t)) < 1e-9 for t in ticks):
            return nd
    return 7


def _fmt_tick(v: float, nd: int) -> str:
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    return ("\u2212" if v < 0 else "") + f"{abs(v):.{nd}f}"


def gsea_running_es_gallery(
    panels: Sequence[dict],
    groups: Sequence[dict],
    *,
    n_cols: int = 2,
    rows: Optional[int] = None,
    figsize: Optional[tuple] = None,
    axes_width: float = 1.95,
    axes_height: float = 1.05,
    margin_left: float = 0.45,
    gap_within: float = 0.51,
    gap_between_groups: float = 0.59,
    margin_right: float = 0.03,
    bottom: float = 0.39,
    gap_y: float = 0.335,
    xlabel: str = "Rank in ordered dataset",
    ylabel: str = "Enrichment score",
    up_label: str = "Old-up",
    down_label: str = "Old-down",
    title_fontsize: float = 8,
    plaque_width: float = 0.85,
    plaque_height: float = 0.26,
    plaque_top_inset: float = 0.018,
    plaque_right_inset: float = 0.010,
    divider: bool = True,
    divider_color: str = "#555555",
    divider_linewidth: float = 0.72,
    divider_dashes: tuple = (4.0, 3.2),
    curve_linewidth: float = 1.30,
    hit_linewidth: float = 0.48,
    legend_bottom: float = 0.0526,
    gene_label_gap_in: float = 0.065,
    gene_label_gap_max_in: float = 0.16,
    gene_label_hpad_in: float = 0.055,
    gene_label_arm_in: float = 0.052,
) -> tuple:
    """Draw a compact multi-group GSEA running-enrichment theme gallery.

    Parameters
    ----------
    panels : sequence of dict
        One dict per miniature panel. Required keys:

        ``group`` : str
            Name of the owning group; must match a ``groups`` entry.
        ``title`` : str
            Short display title (usually a curated, de-duplicated theme).
        ``row, col`` : int, float
            Zero-based row and column inside this group's grid. ``col`` may be
            fractional (for example ``0.5`` centres one panel over two columns).
        ``running_es`` : 1-D array
            Running enrichment score along the entire ordered gene list.
        ``hits`` : 1-D integer array
            Zero-based positions of gene-set members in that ranking.
        ``rank_metric`` : 1-D array
            Ranking statistic aligned with ``running_es``; its sign gives the
            warm-left / cool-right strip. Normally shared by panels of a group.
        ``nes, fdr_q`` : float
            Native GSEA normalized enrichment score and FDR q-value for this
            gene set. NES sign must agree with the peak of ``running_es``.
        ``ylim`` : (float, float)
            Explicit y limits. The lower part (bottom 16.4%) is reserved for
            hit ticks and the gradient strip, so the curve must stay above it.
        ``yticks`` : sequence of float
            Explicit readable ticks (round values chosen by the caller).

        Optional keys: ``es`` (peak ES; otherwise inferred), ``header_tint``
        (override the automatic light tint), ``title_fontsize``,
        ``title_ribbon_width_in`` (widen only this panel's coloured title
        ribbon symmetrically, without moving its axes or data, for a longer
        official term name; default equals ``axes_width``), and
        ``gene_labels`` (a sequence of ``{"symbol": "ID3", "hit_index": 1}``
        records). A label is attached by a thin program-coloured three-segment
        leader: a vertical drop from its own black member-hit tick, an angled
        bridge, then a second vertical drop to the top of the gene name.
        Gene names are 8 pt regular black, rotated 90 degrees (reading upward)
        and arranged left-to-right in hit-rank order below the panel. The
        vertical orientation keeps each name only one text-height wide, so
        many more members can be labelled across the same compact axes.
        Positive panels align the row left and negative panels right.
        Supplying labels reserves extra bottom space automatically and moves
        the x-axis title below the labelled row. The caller's ``bottom`` is
        the unlabelled axes-bottom baseline; external footnotes placed below
        the original xlabel remain below the expanded label band.
    gene_label_gap_in, gene_label_gap_max_in, gene_label_hpad_in : float
        Optional hit-gene annotation geometry. Text widths are measured from
        the rendered Arial 8 pt labels; gaps expand up to the maximum when
        space allows, and an explicit error is raised if the selected labels
        cannot fit without crowding.
    gene_label_arm_in : float
        Preferred physical length of the first and last vertical segments of
        each three-segment leader (the middle segment is the diagonal).
    groups : sequence of dict
        Ordered group definitions with ``name``, ``up`` and ``down`` hex
        colours (e.g. ``{"name": "Tissue A", "up": "#B2182B",
        "down": "#1D4E9A"}``). Heading text is the group name.
    n_cols, rows : int
        Grid capacity per group and total rows. ``rows`` defaults to the
        maximum row index + 1.
    figsize : (float, float) or None
        Optional canvas override in inches. By default the canvas is derived
        from physical panel sizes and gaps so no manual whitespace is added.
    axes_width, axes_height, margin_left, gap_within, gap_between_groups, ...
        Physical layout in inches. Defaults are the approved extreme-compact
        seven-panel layout: panels 1.95 x 1.05 in, canvas 9.89 x 3.14 in,
        group headings above each block, neutral dashed divider between
        groups, external colour key below.
    up_label, down_label
        Direction wording used only in the external colour legend.

    Returns
    -------
    (fig, axes, plotted) : (Figure, list[Axes], DataFrame)
        ``axes`` follows panel input order. ``plotted`` records exactly what
        each miniature panel draws: group/theme/title, direction, peak ES,
        NES, FDR q, hit count, ranking length, curve extrema and colours.
    """
    if not panels:
        raise ValueError("panels must be a non-empty sequence")
    if not groups:
        raise ValueError("groups must be a non-empty sequence")
    if n_cols < 1:
        raise ValueError("n_cols must be >= 1")
    group_names = [str(g["name"]) for g in groups]
    if len(set(group_names)) != len(group_names):
        raise ValueError("group names must be unique")
    group_by_name = {str(g["name"]): g for g in groups}
    titles = [str(p["title"]) for p in panels]
    if len(set(titles)) != len(titles):
        raise ValueError("panel titles must be unique")
    # Optional hit-gene callouts: normalise early so the figure reserves their band.
    label_specs = {}
    for pi, p in enumerate(panels):
        raw_labels = p.get("gene_labels") or []
        labels = []
        seen_symbols, seen_indices = set(), set()
        for raw in raw_labels:
            if not isinstance(raw, dict) or "symbol" not in raw or "hit_index" not in raw:
                raise ValueError(f"panel {pi}: each gene_labels item needs 'symbol' and 'hit_index'")
            symbol, hit_index = str(raw["symbol"]).strip(), int(raw["hit_index"])
            if not symbol or symbol in seen_symbols or hit_index in seen_indices:
                raise ValueError(f"panel {pi}: gene label symbols/indices must be non-empty and unique")
            labels.append({"symbol": symbol, "hit_index": hit_index})
            seen_symbols.add(symbol)
            seen_indices.add(hit_index)
        if labels:
            label_specs[pi] = labels
    has_gene_labels = bool(label_specs)
    # Rotated labels extend downward by the unrotated gene-name width. Reserve
    # room for the connector drops, vertical names (up to ~10 characters at
    # 8 pt), and the lowered shared x-axis title. Unlabelled geometry is
    # bit-for-bit unchanged.
    label_reserve_in = 0.62 if has_gene_labels else 0.0
    for g in groups:
        for key in ("up", "down"):
            if key not in g:
                raise KeyError(f"group {g.get('name')!r} missing colour {key!r}")
            to_rgb(g[key])  # validate early

    max_row = max(int(p["row"]) for p in panels)
    n_rows = max_row + 1 if rows is None else int(rows)
    if n_rows < 1 or max_row >= n_rows:
        raise ValueError("rows must exceed every panel row index")

    g_count = len(groups)
    block_width = n_cols * axes_width + (n_cols - 1) * gap_within
    auto_w = (
        margin_left + g_count * block_width
        + (g_count - 1) * gap_between_groups + margin_right
    )
    layout_bottom = bottom + label_reserve_in
    section_y = (
        layout_bottom + (n_rows - 1) * (axes_height + gap_y)
        + axes_height + 0.161 * axes_height + 0.07
    )
    auto_h = section_y + 0.076
    if figsize is None:
        fig_w, fig_h = auto_w, auto_h
    else:
        fig_w, fig_h = map(float, figsize)
        if fig_w < auto_w - 1e-9 or fig_h < auto_h - 1e-9:
            raise ValueError(
                f"figsize {figsize} is too small for this physical layout; "
                f"need at least ({auto_w:.4f}, {auto_h:.4f}) inches"
            )

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")
    group_x = {}
    for gi, name in enumerate(group_names):
        group_x[name] = margin_left + gi * (block_width + gap_between_groups)
    group_render_axes = {name: [] for name in group_names}
    cmaps = {}
    for name, g in group_by_name.items():
        up = _mix(g["up"], 0.0)
        down = _mix(g["down"], 0.0)
        cmaps[name] = LinearSegmentedColormap.from_list(
            f"gsea_rank_{name}", [down, _mix(down, 0.55), "#FAFAF7", _mix(up, 0.55), up]
        )

    axes = []
    records = []
    pending_gene_labels = []
    for pi, p in enumerate(panels):
        missing = [k for k in (
            "group", "title", "row", "col", "running_es", "hits", "rank_metric",
            "nes", "fdr_q", "ylim", "yticks",
        ) if k not in p]
        if missing:
            raise ValueError(f"panel {pi} missing keys: {missing}")
        name = str(p["group"])
        if name not in group_by_name:
            raise ValueError(f"panel {pi}: group {name!r} not defined in groups")
        g = group_by_name[name]
        row, col = int(p["row"]), float(p["col"])
        if not (0 <= row < n_rows):
            raise ValueError(f"panel {pi}: row {row} outside 0..{n_rows - 1}")
        if not (-1e-9 <= col <= n_cols - 1 + 1e-9):
            raise ValueError(f"panel {pi}: col {col} outside 0..{n_cols - 1}")
        running = np.asarray(p["running_es"], dtype=float).ravel()
        metric = np.asarray(p["rank_metric"], dtype=float).ravel()
        hits = np.asarray(p["hits"], dtype=int).ravel()
        if running.size < 2 or running.size != metric.size:
            raise ValueError(f"panel {pi}: running_es and rank_metric must share length >= 2")
        if not np.isfinite(running).all() or not np.isfinite(metric).all():
            raise ValueError(f"panel {pi}: non-finite running_es or rank_metric")
        if len(hits) == 0 or hits.min() < 0 or hits.max() >= running.size:
            raise ValueError(f"panel {pi}: hit indices must lie in [0, running_es.size)")
        labels = label_specs.get(pi, [])
        if labels and any(item["hit_index"] not in set(map(int, hits)) for item in labels):
            raise ValueError(f"panel {pi}: every gene_labels hit_index must be one of this panel's hit positions")
        vmax = float(np.max(np.abs(metric)))
        if vmax <= 0:
            raise ValueError(f"panel {pi}: rank_metric cannot be all zero")
        nes, q = float(p["nes"]), float(p["fdr_q"])
        if not np.isfinite(nes) or nes == 0 or not np.isfinite(q):
            raise ValueError(f"panel {pi}: nes must be finite non-zero and fdr_q finite")
        peak_idx = int(np.argmax(np.abs(running)))
        peak_es = float(running[peak_idx])
        if np.sign(peak_es) != np.sign(nes):
            raise ValueError(
                f"panel {pi} ({p['title']}): NES sign {nes:+.3f} disagrees with "
                f"running-ES peak {peak_es:+.3f}"
            )
        lo, hi = map(float, p["ylim"])
        if not hi > lo:
            raise ValueError(f"panel {pi}: ylim must have hi > lo")
        ticks = [float(t) for t in p["yticks"]]
        if any(t < lo or t > hi for t in ticks):
            raise ValueError(f"panel {pi}: yticks outside ylim")
        span = hi - lo
        track_top = lo + 0.164 * span
        if float(np.min(running)) <= track_top:
            raise ValueError(
                f"panel {pi}: running-ES minimum {np.min(running):.4g} enters the "
                f"reserved hit/gradient band <= {track_top:.4g}; widen ylim"
            )
        positive = nes > 0
        up, down = _mix(g["up"], 0.0), _mix(g["down"], 0.0)
        color = up if positive else down
        header = p.get("header_tint") or _mix(color, 0.38)
        x_in = group_x[name] + col * (axes_width + gap_within)
        y_in = layout_bottom + (n_rows - 1 - row) * (axes_height + gap_y)
        ax = fig.add_axes([x_in / fig_w, y_in / fig_h, axes_width / fig_w, axes_height / fig_h])
        group_render_axes[name].append(ax)
        axes.append(ax)
        x = np.arange(running.size)
        yfrac = lambda f: lo + f * span

        # Rank-gradient strip and member-hit ticks sit in the reserved bottom band.
        ax.imshow(
            metric[np.newaxis, :], cmap=cmaps[name],
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
            aspect="auto", interpolation="bilinear",
            extent=(x[0], x[-1], yfrac(0.004), yfrac(0.060)), zorder=1, clip_on=True,
        )
        ax.vlines(hits, yfrac(0.073), yfrac(0.164), color="#151515",
                  lw=hit_linewidth, alpha=1, zorder=3, clip_on=True)
        ax.axhline(0, color="#8C969E", lw=0.52, zorder=2)
        ax.plot(
            x, running, color=color, lw=curve_linewidth,
            linestyle=(0, (0.70, 1.08)), dash_capstyle="round",
            solid_capstyle="round", zorder=4, clip_on=True,
        )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(lo, hi)
        ax.set_yticks(ticks)
        ax.set_xticks([])
        nd = _tick_nd(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos, _nd=nd: _fmt_tick(v, _nd)))
        ax.tick_params(axis="y", length=2.5, width=0.52, pad=2.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.62)
            ax.spines[side].set_color("#303030")
            ax.spines[side].set_zorder(8)
        ax.set_ylabel(ylabel, labelpad=3.2)
        ax.set_xlabel(xlabel, labelpad=3.2)
        if labels:
            # Rotated gene names occupy the band below the shifted spine. The
            # shared x-axis title is lowered after all names have been measured.
            pending_gene_labels.append({
                "panel_index": pi, "ax": ax, "labels": labels, "color": color,
                "x_in": x_in, "y_in": y_in, "positive": bool(positive),
                "tick_bottom_y": yfrac(0.073),
            })
        title_ribbon_w = float(p.get("title_ribbon_width_in", axes_width))
        if title_ribbon_w < axes_width - 1e-9:
            raise ValueError(f"panel {pi}: title_ribbon_width_in cannot be narrower than axes_width")
        ribbon_x = 0.5 - 0.5 * title_ribbon_w / axes_width
        ax.add_patch(Rectangle(
            (ribbon_x, 1.027), title_ribbon_w / axes_width, 0.134, transform=ax.transAxes, facecolor=header,
            edgecolor="none", lw=0, zorder=5, clip_on=False,
        ))
        ax.set_title(
            str(p["title"]), x=0.5, y=1.094, ha="center", va="center",
            fontsize=float(p.get("title_fontsize", title_fontsize)),
            fontweight="normal", color=_BLACK, pad=0, zorder=6,
        )

        # Physical-size grey plaque: width/height are fixed in inches so it
        # remains readable while the surrounding axes shrink.
        bw = plaque_width / axes_width
        bx = 1.0 - (plaque_width + plaque_right_inset) / axes_width
        bh = plaque_height / axes_height
        by = 1.0 - plaque_top_inset / axes_height - bh
        ax.add_patch(FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.025",
            mutation_aspect=0.72, transform=ax.transAxes, facecolor=_GREY_BOX,
            edgecolor="none", lw=0, zorder=6, clip_on=False,
        ))
        # Column centres at 22.16% and 73.34% of the plaque width; row centres
        # lie 0.067 and 0.193 in below its top edge.
        xc1 = bx + bw * 0.2216
        xc2 = bx + bw * 0.7334
        box_top_from_axes_bottom = by + bh
        yh = box_top_from_axes_bottom - 0.067 / axes_height
        yv = box_top_from_axes_bottom - 0.193 / axes_height
        for txt, xpos, ypos in (
            ("NES", xc1, yh), ("FDR q", xc2, yh),
            (_signed(nes), xc1, yv), (_fmt_q(q), xc2, yv),
        ):
            ax.text(
                xpos, ypos, txt, transform=ax.transAxes, ha="center", va="center",
                fontsize=8, fontweight="normal", color=_BLACK, zorder=7,
            )
        records.append({
            "group": name, "theme": str(p["title"]), "panel_title": str(p["title"]),
            "row": row, "col": col, "direction": up_label if positive else down_label,
            "ES": peak_es, "NES": nes, "FDR_q": q, "n_hits": int(len(hits)),
            "n_ranked_genes": int(running.size),
            "running_min": float(np.min(running)), "running_max": float(np.max(running)),
            "trace_color_hex": color, "header_color_hex": header,
            "gene_labels": ";".join(item["symbol"] for item in sorted(labels, key=lambda x: x["hit_index"])),
        })

    # Materialize optional gene callouts rotated 90 degrees (reading upward).
    # Horizontal thickness and vertical name length both come from the actual
    # rendered Arial 8 pt text, not a character-count estimate; leader
    # endpoints use each hit's true ranked-list coordinate.
    label_texts = []
    if pending_gene_labels:
        for item in pending_gene_labels:
            ordered = sorted(item["labels"], key=lambda x: x["hit_index"])
            texts = []
            for lab in ordered:
                txt = fig.text(
                    0, 0, lab["symbol"], ha="center", va="center", rotation=90, rotation_mode="anchor",
                    fontsize=8, fontfamily="Arial", fontweight="normal", color=_BLACK, zorder=21,
                )
                texts.append((lab, txt))
            label_texts.append((item, texts))
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        max_name_length_in = 0.0
        for _item, texts in label_texts:
            for _lab, txt in texts:
                max_name_length_in = max(
                    max_name_length_in, txt.get_window_extent(renderer=rend).height / fig.dpi
                )
        for item, texts in label_texts:
            # Rotated bbox: width is the compact column footprint, height is name length.
            widths = [t.get_window_extent(renderer=rend).width / fig.dpi for _, t in texts]
            lengths = [t.get_window_extent(renderer=rend).height / fig.dpi for _, t in texts]
            avail = axes_width - 2 * gene_label_hpad_in
            n_labels = len(texts)
            total = float(sum(widths))
            if total + max(0, n_labels - 1) * gene_label_gap_in > avail:
                raise ValueError(
                    f"panel {item['panel_index']}: selected gene labels {[lab['symbol'] for lab, _ in texts]} "
                    f"need {total + max(0, n_labels - 1) * gene_label_gap_in:.3f} in but only {avail:.3f} in is available"
                )
            gap = (min(gene_label_gap_max_in, max(gene_label_gap_in, (avail - total) / max(1, n_labels - 1)))
                   if n_labels > 1 else 0.0)
            occupied = total + gap * max(0, n_labels - 1)
            cursor = (item["x_in"] + gene_label_hpad_in if item["positive"]
                      else item["x_in"] + axes_width - gene_label_hpad_in - occupied)
            # Top of every vertical gene name starts at the same height below
            # the spine; each name reads bottom-to-top and extends downward.
            label_top_y = item["y_in"] - 0.07
            for (lab, txt), width, length in zip(texts, widths, lengths):
                center_x = cursor + width / 2.0
                txt.set_position((center_x / fig_w, (label_top_y - length / 2.0) / fig_h))
                # Bottom of the black hit tick -> top edge of this gene's label.
                start_x, start_y = item["ax"].transData.transform((float(lab["hit_index"]), item["tick_bottom_y"]))
                start_x, start_y = float(start_x) / fig.dpi, float(start_y) / fig.dpi
                end_y = label_top_y + 0.008
                vertical_span = start_y - end_y
                if vertical_span <= 0:
                    raise ValueError(f"panel {item['panel_index']}: gene label band overlaps the hit ticks")
                # Three segments: vertical down from tick -> diagonal bridge -> vertical down to label.
                arm = min(float(gene_label_arm_in), 0.32 * vertical_span)
                y_upper = start_y - arm
                y_lower = end_y + arm
                fig.add_artist(Line2D(
                    [start_x / fig_w, start_x / fig_w, center_x / fig_w, center_x / fig_w],
                    [start_y / fig_h, y_upper / fig_h, y_lower / fig_h, end_y / fig_h],
                    transform=fig.transFigure, color=item["color"], lw=0.55, alpha=0.82,
                    solid_capstyle="round", solid_joinstyle="round", zorder=5, clip_on=False,
                ))
                cursor += width + gap
        # One shared baseline for all x titles, below the longest rotated name.
        xlabel_center_offset_in = 0.07 + max_name_length_in + 0.10
        for item, _texts in label_texts:
            item["ax"].xaxis.set_label_coords(0.5, -xlabel_center_offset_in / axes_height)

    # One heading per group, vertically above its coloured title ribbons.
    for name in group_names:
        fig.text(
            (group_x[name] + block_width / 2) / fig_w, section_y / fig_h,
            name, ha="center", va="center", fontsize=8, fontweight="normal", color=_BLACK,
        )

    # Divider(s) centred in the visible whitespace between adjacent groups.
    dividers = []
    if divider and g_count > 1:
        for gi in range(g_count - 1):
            line = Line2D(
                [0.5, 0.5], [0.262 / fig_h, (section_y + 0.031) / fig_h],
                transform=fig.transFigure, color=divider_color, lw=divider_linewidth,
                linestyle=(0, divider_dashes), solid_capstyle="butt",
                dash_capstyle="butt", zorder=20,
            )
            fig.add_artist(line)
            dividers.append(line)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        for gi, line in enumerate(dividers):
            left_name, right_name = group_names[gi], group_names[gi + 1]
            right_edge = group_x[left_name] + block_width
            visible_lefts = [
                ax.yaxis.label.get_window_extent(rend).x0 / fig.dpi
                for ax in group_render_axes[right_name]
            ]
            next_label_left = min(visible_lefts)
            if next_label_left <= right_edge:
                raise ValueError(
                    f"groups {left_name!r} and {right_name!r} are too close for a divider"
                )
            xmid = 0.5 * (right_edge + next_label_left)
            line.set_xdata([xmid / fig_w, xmid / fig_w])
        fig.canvas.draw()

    handles = []
    present = {str(p["group"]) for p in panels}
    has_up = {str(p["group"]): False for p in panels}
    has_down = {str(p["group"]): False for p in panels}
    for p in panels:
        if float(p["nes"]) > 0:
            has_up[str(p["group"])] = True
        else:
            has_down[str(p["group"])] = True
    for name in group_names:
        if name not in present:
            continue
        g = group_by_name[name]
        if has_up[name]:
            handles.append(Line2D([0], [0], color=_mix(g["up"], 0.0), lw=1.45, label=f"{name} {up_label}"))
        if has_down[name]:
            handles.append(Line2D([0], [0], color=_mix(g["down"], 0.0), lw=1.45, label=f"{name} {down_label}"))
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, legend_bottom / fig_h),
        ncol=len(handles), frameon=False, handlelength=1.55, handletextpad=0.48,
        columnspacing=1.85, borderaxespad=0, fontsize=8,
    )
    return fig, axes, pd.DataFrame(records)
