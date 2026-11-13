# -*- coding: utf-8 -*-
"""PCA helpers for drawing_yh.

Public helpers:
- pca_score_plot: composable PCA score plot (per-sample scatter + optional
  within-group confidence ellipse + optional centroid guides). Returns
  ``(fig, ax)`` so callers keep their own sidecars / annotations.
- parallel_centroid_guides: draw N parallel guide lines through group centroids
  on a PCA scatter (or any 2D coord), sharing a single direction that
  maximises the spread of those centroids (= top eigenvector of the centroid
  covariance, i.e. 1D PCA on centroids). Lines are perpendicular to that
  direction, so group separation along the optimal axis is most visible.

The legacy ``drawing_yh.pca.PCA.plot_pca_with_ellipses`` script (writes its own
PNG with hard-coded 12–16 pt fonts) is kept for backwards compatibility only;
new figures must use ``pca_score_plot`` + ``drawing_yh.save_fig``.
"""
from __future__ import annotations

from typing import Mapping, Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib.axes
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

from drawing_yh.palettes import OKABE_ITO


def parallel_centroid_guides(
    ax: matplotlib.axes.Axes,
    coords: pd.DataFrame,
    *,
    group_col: str = "Group",
    x_col: str = "PC1",
    y_col: str = "PC2",
    color_map: Mapping[str, str],
    group_order: Sequence[str] | None = None,
    linestyle: str = "--",
    linewidth: float = 0.8,
    alpha: float = 0.6,
    zorder: float = 1,
) -> dict:
    """Draw parallel guide lines through each group's centroid.

    The shared direction maximises spread of group centroids (top eigenvector
    of centroid covariance). Each guide line is perpendicular to that axis
    and passes through one centroid; lines are coloured per group.

    Parameters
    ----------
    ax : matplotlib axes
    coords : DataFrame with at least `x_col`, `y_col`, `group_col`
    color_map : group_name -> color hex/name
    group_order : iterable of group names to include (default = unique in coords)
    linestyle, linewidth, alpha, zorder : passed to ax.axline

    Returns
    -------
    dict with keys:
      'direction' : (dx, dy) unit vector of max-spread axis (None if N<2)
      'centroids' : DataFrame with `group_col`, `x_col`, `y_col`
      'n_lines' : int — number of guide lines actually drawn
    """
    groups = list(group_order) if group_order is not None \
        else list(coords[group_col].dropna().unique())

    cents = []
    for grp in groups:
        sub = coords[coords[group_col] == grp]
        if len(sub) == 0:
            continue
        cents.append({group_col: grp,
                      x_col: float(sub[x_col].mean()),
                      y_col: float(sub[y_col].mean())})
    cents_df = pd.DataFrame(cents)

    if len(cents_df) < 2:
        return {"direction": None, "centroids": cents_df, "n_lines": 0}

    arr = cents_df[[x_col, y_col]].to_numpy()
    centered = arr - arr.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eig(cov)
    top = eigvecs[:, np.argmax(eigvals.real)].real
    # Normalise to unit (numerical safety)
    norm = np.linalg.norm(top)
    if norm > 0:
        top = top / norm
    perp = np.array([-top[1], top[0]])  # line direction = perpendicular to top

    n_lines = 0
    for _, row in cents_df.iterrows():
        cx, cy = float(row[x_col]), float(row[y_col])
        col = color_map.get(row[group_col], "#888888")
        ax.axline((cx, cy), (cx + perp[0], cy + perp[1]),
                  color=col, ls=linestyle, lw=linewidth, alpha=alpha,
                  zorder=zorder)
        n_lines += 1

    return {"direction": (float(top[0]), float(top[1])),
            "centroids": cents_df, "n_lines": n_lines}


def _confidence_ellipse(points: np.ndarray, confidence: float,
                        scale: float | None = None) -> tuple:
    """Within-group confidence ellipse geometry from the sample covariance.

    Returns ``(mean_xy, width, height, angle_deg)`` where width/height are the
    full axis lengths (``2 * sqrt(eigenvalue) * sqrt(chi2.ppf(confidence, 2))``),
    i.e. the ellipse that contains ``confidence`` of a bivariate normal sample
    drawn from the same covariance. Using the chi-square quantile (instead of a
    fixed 1.96 x SD) keeps the "95% ellipse" label honest. ``scale`` overrides
    the chi-square quantile factor.
    """
    from scipy.stats import chi2

    pts = np.asarray(points, dtype=float)
    mean = pts.mean(axis=0)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    k = float(scale) if scale is not None else float(np.sqrt(chi2.ppf(confidence, 2)))
    width = 2.0 * k * float(np.sqrt(max(vals[0], 0.0)))
    height = 2.0 * k * float(np.sqrt(max(vals[1], 0.0)))
    return mean, width, height, angle


def pca_score_plot(
    coords: pd.DataFrame,
    *,
    x_col: str = "PC1",
    y_col: str = "PC2",
    group_col: str = "Group",
    colors: Mapping[str, str] | None = None,
    group_order: Sequence[str] | None = None,
    x_var: float | None = None,
    y_var: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    point_size: float = 16.0,
    point_alpha: float = 0.85,
    point_edgecolor: str = "white",
    point_linewidth: float = 0.4,
    ellipse: bool = True,
    confidence: float = 0.95,
    ellipse_scale: float | None = None,
    ellipse_ls: str = "--",
    ellipse_lw: float = 0.8,
    ellipse_alpha: float = 0.8,
    guides: bool = False,
    guide_kwargs: Mapping | None = None,
    zero_lines: bool = True,
    legend: bool = True,
    legend_kwargs: Mapping | None = None,
    figsize: tuple[float, float] | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> tuple:
    """Composable PCA score plot (scatter + optional ellipse / centroid guides).

    Parameters
    ----------
    coords : DataFrame
        One row per sample with at least ``x_col``, ``y_col`` and ``group_col``.
    x_col, y_col, group_col : str
        Column names for the two score axes and the grouping variable.
    colors : mapping group -> colour, optional
        Defaults to ``OKABE_ITO`` in order of ``group_order``.
    group_order : sequence, optional
        Group order for drawing / legend (default: order of appearance).
    x_var, y_var : float, optional
        Percent variance explained, appended to the axis labels as ``(xx.x%)``.
    xlabel, ylabel, title : str, optional
        Axis labels / title; when omitted the axis label falls back to the
        column name (+ variance if given).
    point_size, point_alpha, point_edgecolor, point_linewidth :
        Scatter styling (marker area in pt^2).
    ellipse : bool
        Draw a within-group confidence ellipse (sample covariance) per group.
    confidence : float
        Coverage of the ellipse (default 0.95). Only groups with >= 3 samples
        get an ellipse.
    ellipse_scale : float, optional
        Override the chi-square scale factor (``sqrt(chi2.ppf(confidence, 2))``).
    guides : bool
        Draw ``parallel_centroid_guides`` on top (see that helper).
    zero_lines : bool
        Draw thin zero reference lines on both axes.
    legend : bool
        Horizontal legend below the axes (``frameon=False``).
    figsize : (w, h), optional
        Defaults to ``(3.6, 3.8)`` (single-column score plot with bottom legend).
    ax : matplotlib Axes, optional
        Draw into an existing axes (multi-panel figures); the figure is then
        taken from ``ax.figure``.

    Returns
    -------
    fig : Figure
    ax : Axes
    """
    groups = list(group_order) if group_order is not None \
        else list(pd.unique(coords[group_col].dropna()))

    if colors is None:
        colors = {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(groups)}

    if figsize is None:
        figsize = (3.6, 3.8)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        # reserve physical space for the external bottom legend / title so that
        # nothing (legend, tick labels) leaves the canvas before tight-bbox crop.
        fig.subplots_adjust(left=0.19, right=0.97, top=0.90 if title else 0.94,
                            bottom=0.26 if legend else 0.14)
    else:
        fig = ax.figure

    for g in groups:
        sub = coords[coords[group_col] == g]
        if len(sub) == 0:
            continue
        ax.scatter(sub[x_col], sub[y_col], s=point_size, color=colors.get(g, "#777777"),
                   alpha=point_alpha, edgecolor=point_edgecolor,
                   linewidth=point_linewidth, label=f"{g} (n={len(sub)})", zorder=3)

        if ellipse and len(sub) > 2:
            pts = sub[[x_col, y_col]].to_numpy(dtype=float)
            mean, width, height, angle = _confidence_ellipse(
                pts, confidence, scale=ellipse_scale)
            ax.add_patch(Ellipse(xy=mean, width=width, height=height, angle=angle,
                                 fill=False, edgecolor=colors.get(g, "#777777"),
                                 linestyle=ellipse_ls, linewidth=ellipse_lw,
                                 alpha=ellipse_alpha, zorder=2))

    if guides:
        gk = dict(color_map=colors, group_order=groups)
        gk.update(dict(guide_kwargs or {}))
        parallel_centroid_guides(ax, coords, group_col=group_col,
                                 x_col=x_col, y_col=y_col, **gk)

    if zero_lines:
        ax.axhline(0, color="#999999", lw=0.4, zorder=0)
        ax.axvline(0, color="#999999", lw=0.4, zorder=0)

    ax.set_xlabel(xlabel if xlabel is not None else
                  (f"{x_col} ({x_var:.1f}%)" if x_var is not None else x_col))
    ax.set_ylabel(ylabel if ylabel is not None else
                  (f"{y_col} ({y_var:.1f}%)" if y_var is not None else y_col))
    if title:
        ax.set_title(title)
    ax.locator_params(axis="x", nbins=5)
    ax.locator_params(axis="y", nbins=5)

    if legend:
        lk = dict(frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.13), ncol=min(2, len(groups)))
        lk.update(dict(legend_kwargs or {}))
        ax.legend(**lk)

    return fig, ax


def pca_iqr_outlier_screen(
    coords,
    *,
    x_col: str = "PC1",
    y_col: str = "PC2",
    group_col: str = "Group",
    colors: Mapping | None = None,
    group_order: Sequence | None = None,
    flag_col: str | None = None,
    label_col: str | None = None,
    label_offsets: Mapping | None = None,
    iqr_k: float = 2.0,
    box_ls: str = "--",
    box_lw: float = 0.9,
    marker_size: float = 34.0,
    marker_color: str = "black",
    marker_linewidth: float = 1.1,
    point_size: float = 18.0,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax=None,
):
    """PCA score plot with per-group ``Q1 - k*IQR`` to ``Q3 + k*IQR`` boxes and flagged samples.

    Used for QC outlier screening (e.g. proteome / metabolome PCA 2xIQR screens):
    dashed boxes are the per-group acceptable range on PC1 / PC2, flagged samples
    are drawn as black crosses and optionally labelled in place.

    Parameters
    ----------
    coords : DataFrame
        One row per sample with PC1 / PC2 scores and a group column.
    flag_col : str, optional
        Boolean column marking the flagged (outlier) samples.
    label_col : str, optional
        Column with the short label written next to flagged samples.
    label_offsets : mapping, optional
        ``label -> (dx, dy, ha, va)`` in offset points; defaults to (7, 5, left, bottom).
    iqr_k : float
        IQR multiplier for the per-group box (default 2.0).

    Returns
    -------
    (fig, ax)
    """
    fig, ax = pca_score_plot(
        coords, x_col=x_col, y_col=y_col, group_col=group_col,
        colors=colors, group_order=group_order, title=title,
        point_size=point_size, ellipse=False, legend=False,
        figsize=figsize, ax=ax,
    )
    groups = list(group_order) if group_order is not None else list(dict.fromkeys(coords[group_col]))
    palette = colors or {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(groups)}
    for g in groups:
        sub = coords[coords[group_col] == g]
        if len(sub) < 4:
            continue
        lo, hi = {}, {}
        for col in (x_col, y_col):
            q1, q3 = sub[col].quantile([0.25, 0.75])
            spread = q3 - q1
            lo[col], hi[col] = q1 - iqr_k * spread, q3 + iqr_k * spread
        ax.add_patch(Rectangle(
            (lo[x_col], lo[y_col]), hi[x_col] - lo[x_col], hi[y_col] - lo[y_col],
            fill=False, edgecolor=palette[g], linestyle=box_ls, linewidth=box_lw, zorder=1,
        ))
    if flag_col is not None:
        flagged = coords[coords[flag_col].astype(bool)]
        ax.scatter(flagged[x_col], flagged[y_col], marker="x", s=marker_size,
                   linewidths=marker_linewidth, color=marker_color, zorder=5)
        if label_col is not None:
            for _, row in flagged.iterrows():
                dx, dy, ha, va = (label_offsets or {}).get(
                    row[label_col], (7.0, 5.0, "left", "bottom"))
                ax.annotate(str(row[label_col]), (row[x_col], row[y_col]),
                            textcoords="offset points", xytext=(dx, dy),
                            ha=ha, va=va, color="black", zorder=6)
    return fig, ax


__all__ = ["parallel_centroid_guides", "pca_score_plot", "pca_iqr_outlier_screen"]
