"""Compact annotated diverging dot matrix for signed effects with optional p-value size.

Approved as the reusable form of the Retina Aging TF-activity figure (2026-12-24).
Rows are categories (for example cell types), columns are features (for example TFs).

Design contract
---------------
* **Colour** encodes the signed supplied effect only, with a diverging colormap
  centred at zero and symmetric limits. By default the limit is the 95th
  percentile of |effect| across the displayed matrix; pass ``vlim`` to hold a
  shared colour scale across several figures.
* **Dot size** is identical for every point unless ``p_col`` is given. In that
  case point *area* (not diameter) is linear in ``-log10(p)`` between the
  supplied score anchors. The p-values are used for display only: this template
  performs no test and makes no multiplicity-correction claim.
* Optional categorical **row chips** sit between pure-black row labels and the
  y-axis. Their inner fill colours come from the caller's palette (for example
  the same palette as an accompanying UMAP); a thin neutral underlay keeps pale
  colours legible. Chips are annotations, not data points.
* The axes have no grid, no colour on text and no title inside the data area.
  Rotated italic column names sit above the grid below an optional horizontal
  rule and title. The legend lane at right uses horizontal, left-aligned
  headings: colour-bar meaning above the bar, optional dot-size key below it.
* Geometry is expressed in inches from the 8-pt labels and the number of rows /
  columns. The default 0.150 in row and column pitch is the compact approved
  preset; it is not a fixed screenshot canvas. Dot diameters are bounded below
  0.90 of row pitch.

The function returns ``(fig, ax, plotted)``. ``plotted`` is the exact long-form
table rendered, including computed p scores, marker areas and colour hexes;
callers may merge project metadata and pass it to ``save_fig(save_data=...)``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, Normalize, TwoSlopeNorm, to_hex

from .dotplot import add_row_color_dots, pad_axes
from .layout_audit import audit_layout

__all__ = ["diverging_dot_matrix"]

BLACK = "#000000"
DEFAULT_STYLE: dict[str, Any] = {
    "font_size": 8,
    "col_pitch_in": 0.150,
    "row_pitch_in": 0.150,
    "dot_area_pt2": 90.0,
    "left_in": 0.80,
    "right_in": 0.90,
    "right_pvalue_in": 1.02,
    "bottom_in": 0.075,
    "top_in": 0.620,
    "header_gap_in": 0.45,
    "header_text_gap_in": 0.024,
    "col_tick_pad_pt": 2.0,
    "row_tick_pad_pt": 10.0,
    "dot_edge_color": "#7F7F7F",
    "dot_edge_lw": 0.16,
    "divider_color": "#555555",
    "divider_lw": 0.55,
    "row_chip_area_pt2": 30.0,
    "row_chip_ring_area_pt2": 42.0,
    "row_chip_ring_color": "#5A5A5A",
    "row_chip_center_from_axis_in": 0.078,
    "cbar_gap_in": 0.125,
    "cbar_width_in": 0.102,
    "cbar_height_in": 0.68,
    "cbar_top_offset_in": 0.34,
    "cbar_tick_pad_pt": 1.8,
    "heading_gap_in": 0.040,
    "size_legend_width_in": 0.90,
    "size_legend_height_in": 0.82,
    "size_legend_gap_below_cbar_in": 0.240,
    "size_legend_axis_top_above_title_in": 0.028,
}


def _merge_style(style: Mapping[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_STYLE)
    if style:
        unknown = set(style) - set(out)
        if unknown:
            raise KeyError(f"unknown style keys: {sorted(unknown)}")
        out.update(style)
    return out


def _colormap(cmap) -> Colormap:
    if isinstance(cmap, Colormap):
        return cmap
    return plt.get_cmap(cmap)


def diverging_dot_matrix(
    data: pd.DataFrame,
    *,
    row_col: str = "row",
    col_col: str = "column",
    value_col: str = "effect",
    row_order: Sequence[str] | None = None,
    col_order: Sequence[str] | None = None,
    p_col: str | None = None,
    title: str | None = None,
    colorbar_title: str = "Signed effect",
    vlim: float | None = None,
    percentile_clip: float = 95.0,
    cmap="RdBu_r",
    colorbar_ticks: Sequence[float] | None = None,
    dot_area_pt2: float | None = None,
    size_score_limits: tuple[float, float] = (0.0, 4.0),
    size_area_limits: tuple[float, float] = (12.0, 97.0),
    size_legend_title: str | None = None,
    size_legend_scores: Sequence[float] | None = None,
    size_legend_labels: Sequence[str] | None = None,
    size_legend_facecolor: str = "#9A9A9A",
    row_colors: Mapping[str, str] | Sequence[str] | None = None,
    divider_after: int | Sequence[int] | None = None,
    col_italic: bool = True,
    style: Mapping[str, Any] | None = None,
    audit: bool = True,
) -> tuple[plt.Figure, plt.Axes, pd.DataFrame]:
    """Draw a compact diverging dot matrix.

    Parameters
    ----------
    data : long DataFrame with one row per row x column cell.
    row_col, col_col, value_col : column names for row category, feature name,
        and signed effect plotted as colour.
    row_order, col_order : explicit display orders. Defaults to first appearance.
        In the Retina figure the caller orders rows by composite |effect| and
        columns by its separately approved TF rule; this template never decides
        biological inclusion or order for the caller.
    p_col : optional p-value column in (0, 1]. When supplied, dot AREA is linear
        in -log10(p) between ``size_score_limits`` and ``size_area_limits`` and a
        dot-size key is drawn below the colour bar. When omitted dots are uniform.
    title : optional short heading; drawn above a horizontal rule over the grid.
    colorbar_title : horizontal title above the continuous colour bar; may be
        two lines such as ``"Δ ULM activity\\n(Old − Young)"``.
    vlim : symmetric colour limit (positive). If None, uses
        ``percentile_clip`` of |effect| over the displayed matrix.
    cmap : diverging matplotlib colormap name or object, centred at zero.
    colorbar_ticks : explicit inner ticks; if None derives five symmetric ticks.
    dot_area_pt2 : uniform dot area (also the fallback when p_col is None).
    size_score_limits / size_area_limits : anchors for the linear area encoding.
    size_legend_title / size_legend_scores / size_legend_labels : optional key
        heading, reference -log10(p) scores and labels. Defaults reproduce the
        approved 0 / 1.30 / 2.00 / 3.00 key when a p column is supplied.
    row_colors : optional mapping row -> fill hex, or sequence aligned to rows.
        Drawn as small ringed categorical chips beside the black row labels.
        Choose these independently of the signed red/blue data palette.
    divider_after : optional column position(s) after which to draw a thin
        vertical guide (for example after the last positive-direction TF).
    col_italic : italicise rotated top column labels (default True for gene/TF
        symbols); row labels always upright, black and regular weight.
    style : optional overrides for the inch/point geometry in ``DEFAULT_STYLE``.
    audit : run ``drawing_yh.layout_audit.audit_layout`` before returning.

    Returns
    -------
    (fig, ax, plotted) where plotted has x_index, y_index, row, column, effect,
    optional pvalue / neglog10_p, marker_area_pt2 and color_hex.
    """
    st = _merge_style(style)
    required = {row_col, col_col, value_col}
    missing = required.difference(data.columns)
    if missing:
        raise KeyError(f"data missing required columns: {sorted(missing)}")
    if p_col is not None and p_col not in data.columns:
        raise KeyError(f"p_col {p_col!r} not in data")
    if data.duplicated([row_col, col_col]).any():
        raise ValueError("data has duplicate row x column cells")

    rows = list(row_order) if row_order is not None else list(dict.fromkeys(data[row_col]))
    cols = list(col_order) if col_order is not None else list(dict.fromkeys(data[col_col]))
    if len(rows) == 0 or len(cols) == 0 or len(set(rows)) != len(rows) or len(set(cols)) != len(cols):
        raise ValueError("row_order/col_order must be non-empty and unique")
    sub = data.loc[data[row_col].isin(rows) & data[col_col].isin(cols)].copy()
    if len(sub) != len(rows) * len(cols):
        raise ValueError("incomplete row x column grid for the supplied orders")
    grid = sub.pivot(index=row_col, columns=col_col, values=value_col).reindex(index=rows, columns=cols)
    vals = grid.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("effect matrix contains non-finite values")
    finite_abs = np.abs(vals)

    if vlim is None:
        vmax = float(np.percentile(finite_abs, percentile_clip))
        if vmax <= 0:
            vmax = float(finite_abs.max()) or 1.0
    else:
        vmax = abs(float(vlim))
        if vmax <= 0:
            raise ValueError("vlim must be positive")
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cm = _colormap(cmap)

    use_p = p_col is not None
    if use_p:
        pmat = sub.pivot(index=row_col, columns=col_col, values=p_col).reindex(index=rows, columns=cols)
        pv = pmat.to_numpy(dtype=float)
        if not (np.isfinite(pv).all() and (pv > 0).all() and (pv <= 1).all()):
            raise ValueError("p_col values must be finite and lie in (0, 1]")
        score = -np.log10(pv)
        lo, hi = map(float, size_score_limits)
        amin, amax = map(float, size_area_limits)
        if not (hi > lo and amin > 0 and amax >= amin):
            raise ValueError("invalid size anchors")
        frac = np.clip((score - lo) / (hi - lo), 0.0, 1.0)
        areas = amin + frac * (amax - amin)
        max_area = float(areas.max())
        min_area = float(areas.min())
    else:
        area = float(dot_area_pt2 if dot_area_pt2 is not None else st["dot_area_pt2"])
        if area <= 0:
            raise ValueError("dot_area_pt2 must be positive")
        areas = np.full((len(rows), len(cols)), area, dtype=float)
        max_area = min_area = area

    row_pitch = float(st["row_pitch_in"])
    col_pitch = float(st["col_pitch_in"])
    if row_pitch <= 0 or col_pitch <= 0:
        raise ValueError("row/col pitch must be positive")
    marker_diam_in = math.sqrt(max_area) / 72.0
    if marker_diam_in > 0.90 * row_pitch:
        raise ValueError(
            f"largest dot diameter {marker_diam_in:.4f} in exceeds 0.90 x row pitch "
            f"({0.90 * row_pitch:.4f} in); reduce size_area_limits/dot_area_pt2 or enlarge pitch"
        )

    font = int(st["font_size"])
    n_rows, n_cols = len(rows), len(cols)
    ax_w_in = n_cols * col_pitch
    ax_h_in = n_rows * row_pitch
    right_in = float(st["right_pvalue_in"] if use_p else st["right_in"])
    left_in, bottom_in, top_in = float(st["left_in"]), float(st["bottom_in"]), float(st["top_in"])
    fig_w = left_in + ax_w_in + right_in
    fig_h = bottom_in + ax_h_in + top_in

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes([left_in / fig_w, bottom_in / fig_h, ax_w_in / fig_w, ax_h_in / fig_h])
    xx, yy = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    order = (yy * n_cols + xx).ravel()
    flat_vals = vals.ravel()
    flat_areas = areas.ravel()
    sc = ax.scatter(
        xx.ravel(), yy.ravel(), s=flat_areas, c=flat_vals, cmap=cm, norm=norm,
        edgecolors=st["dot_edge_color"], linewidths=float(st["dot_edge_lw"]), zorder=3,
    )
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(cols, rotation=90, ha="left", va="center", rotation_mode="anchor", fontsize=font)
    ax.xaxis.tick_top()
    for lab in ax.get_xticklabels():
        lab.set_fontstyle("italic" if col_italic else "normal")
        lab.set_fontweight("normal")
        lab.set_color(BLACK)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(rows, fontsize=font)
    for lab in ax.get_yticklabels():
        lab.set_fontstyle("normal")
        lab.set_fontweight("normal")
        lab.set_color(BLACK)
    ax.tick_params(
        axis="x", which="both", length=0, pad=float(st["col_tick_pad_pt"]), labelsize=font,
        top=False, bottom=False, labeltop=True, labelbottom=False,
    )
    row_pad = float(st["row_tick_pad_pt"]) if row_colors is not None else 3.0
    ax.tick_params(axis="y", which="both", length=0, pad=row_pad, labelsize=font)
    if row_colors is not None:
        if isinstance(row_colors, Mapping):
            chip_missing = sorted(set(rows).difference(row_colors))
            if chip_missing:
                raise KeyError(f"row_colors missing rows: {chip_missing}")
            seq = [row_colors[r] for r in rows]
        else:
            seq = list(row_colors)
            if len(seq) != n_rows:
                raise ValueError("row_colors sequence length must equal row count")
        chip_x = -float(st["row_chip_center_from_axis_in"]) / ax_w_in
        ring_area = st.get("row_chip_ring_area_pt2")
        if ring_area is not None:
            if float(ring_area) <= float(st["row_chip_area_pt2"]):
                raise ValueError("row chip ring area must exceed inner fill area")
            add_row_color_dots(ax, [st["row_chip_ring_color"]] * n_rows, x=chip_x, size=float(ring_area))
        add_row_color_dots(ax, seq, x=chip_x, size=float(st["row_chip_area_pt2"]))
    pad_axes(ax, n_cols, n_rows, pad=0.5)

    if divider_after is not None:
        cuts = [divider_after] if isinstance(divider_after, (int, np.integer)) else list(divider_after)
        for cut in cuts:
            if not isinstance(cut, (int, np.integer)) or isinstance(cut, bool) or not (0 < cut < n_cols):
                raise ValueError(f"divider_after positions must be column counts in 1..{n_cols - 1}")
            ax.axvline(int(cut) - 0.5, color=st["divider_color"], linewidth=float(st["divider_lw"]), zorder=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#444444")
        ax.spines[side].set_linewidth(0.55)

    if title:
        line_y = (bottom_in + ax_h_in + float(st["header_gap_in"])) / fig_h
        from matplotlib.lines import Line2D
        fig.add_artist(Line2D(
            [(left_in + 0.015) / fig_w, (left_in + ax_w_in - 0.015) / fig_w], [line_y, line_y],
            transform=fig.transFigure, color="#333333", linewidth=0.6, solid_capstyle="butt", zorder=2,
        ))
        fig.text(
            (left_in + ax_w_in / 2.0) / fig_w,
            line_y + float(st["header_text_gap_in"]) / fig_h,
            title, ha="center", va="bottom", fontsize=font, fontweight="normal", color=BLACK,
        )

    # Right-hand legend lane: always horizontal headings; no rotated colour-bar label.
    cbar_left = left_in + ax_w_in + float(st["cbar_gap_in"])
    cbar_top = bottom_in + ax_h_in - float(st["cbar_top_offset_in"])
    cbar_bottom = cbar_top - float(st["cbar_height_in"])
    cax = fig.add_axes([
        cbar_left / fig_w, cbar_bottom / fig_h,
        float(st["cbar_width_in"]) / fig_w, float(st["cbar_height_in"]) / fig_h,
    ])
    if colorbar_ticks is None:
        mag = abs(vmax)
        if 0.1 <= mag <= 10:
            outer = math.floor(mag * 10.0) / 10.0
            ticks = np.linspace(-outer, outer, 5)
        else:
            ticks = np.linspace(-0.8 * mag, 0.8 * mag, 5)
    else:
        ticks = np.asarray([float(t) for t in colorbar_ticks], dtype=float)
    if len(ticks) < 2 or not np.all(np.diff(ticks) > 0) or ticks[0] < -vmax or ticks[-1] > vmax:
        raise ValueError("colorbar_ticks must be increasing and inside [-vlim, +vlim]")
    cb = fig.colorbar(sc, cax=cax, orientation="vertical", ticks=ticks)
    cb.ax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=font)
    cb.ax.tick_params(
        axis="y", which="both", labelsize=font, length=2.0, width=0.4, color="#444444",
        pad=float(st["cbar_tick_pad_pt"]), labelcolor=BLACK,
    )
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("normal"); t.set_color(BLACK); t.set_family("Arial")
    cb.outline.set_linewidth(0.4); cb.outline.set_edgecolor("#555555")
    fig.text(
        cbar_left / fig_w, (cbar_top + float(st["heading_gap_in"])) / fig_h,
        colorbar_title, ha="left", va="bottom", fontsize=font, fontweight="normal",
        color=BLACK, linespacing=1.12,
    )

    if use_p:
        stitle = size_legend_title or "−log10 nominal p"
        title_top = cbar_bottom - float(st["size_legend_gap_below_cbar_in"])
        fig.text(
            cbar_left / fig_w, title_top / fig_h, stitle,
            ha="left", va="top", fontsize=font, fontweight="normal", color=BLACK,
        )
        sleg_w, sleg_h = float(st["size_legend_width_in"]), float(st["size_legend_height_in"])
        sleg_top = title_top + float(st["size_legend_axis_top_above_title_in"])
        sleg_bottom = sleg_top - sleg_h
        if sleg_bottom <= 0:
            raise ValueError("figure too short for the p-value size legend; increase row count/pitch/top")
        sleg = fig.add_axes([cbar_left / fig_w, sleg_bottom / fig_h, sleg_w / fig_w, sleg_h / fig_h])
        sleg.set_xlim(0.0, 1.0); sleg.set_ylim(0.0, 1.0)
        sleg.set_xticks([]); sleg.set_yticks([])
        for spine in sleg.spines.values():
            spine.set_visible(False)
        sleg.patch.set_alpha(0.0)
        scores = [float(s) for s in (size_legend_scores if size_legend_scores is not None
                                     else [0.0, -math.log10(0.05), 2.0, 3.0])]
        labels = (list(size_legend_labels) if size_legend_labels is not None
                  else [("0" if abs(s) < 1e-12 else f"{s:.2f}") for s in scores])
        if len(labels) != len(scores) or len(scores) < 1:
            raise ValueError("size_legend_scores and size_legend_labels must have equal, non-zero length")
        ys = np.linspace(0.765, 0.085, len(scores))
        lo, hi = map(float, size_score_limits)
        amin, amax = map(float, size_area_limits)
        for score_i, label_i, y_i in zip(scores, labels, ys):
            f_i = float(np.clip((score_i - lo) / (hi - lo), 0.0, 1.0))
            a_i = amin + f_i * (amax - amin)
            sleg.scatter([0.105], [y_i], s=[a_i], marker="o", facecolor=size_legend_facecolor,
                         edgecolor=st["dot_edge_color"], linewidth=st["dot_edge_lw"], zorder=3)
            sleg.text(0.31, y_i, str(label_i), ha="left", va="center", fontsize=font,
                      fontweight="normal", color=BLACK)

    plotted = pd.DataFrame({
        "x_index": order % n_cols,
        "y_index": order // n_cols,
        "row": np.repeat(np.asarray(rows, dtype=object), n_cols),
        "column": np.tile(np.asarray(cols, dtype=object), n_rows),
        "effect": flat_vals,
        "marker_area_pt2": flat_areas,
        "color_hex": [to_hex(cm(norm(v))) for v in flat_vals],
    })
    if use_p:
        plotted.insert(4, "pvalue", pv.ravel())
        plotted.insert(5, "neglog10_p", score.ravel())

    if audit:
        audit_layout(
            fig, label="diverging_dot_matrix", row_pitch_in=row_pitch,
            marker_diam_in=marker_diam_in, raise_on_fail=True, verbose=True,
        )
    return fig, ax, plotted


__all__ = ["diverging_dot_matrix", "DEFAULT_STYLE"]
