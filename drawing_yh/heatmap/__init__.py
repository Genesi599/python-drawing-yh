"""Heatmap templates exposed by drawing_yh."""
from .core import (
    compute_heatmap_figsize,
    long_to_matrix,
    plot_long_heatmap,
    plot_tile_heatmap,
    save_long_heatmap,
    save_tile_heatmap,
    significance_stars,
)
from .heapmap_3D import plot_heatmap_fan_species, plot_heatmap_with_icons
from .heatmap_clustered import clustermap_annot
from .heatmap_tile_style import plot_correlation_heatmap
from .oydeg_enrichment import plot_oydeg_heatmap_enrichment
from .enrichment_dotplot import plot_enrichment_dotplot, pick_enrich_terms
from .row_bars import heatmap_with_row_bars, relative_expression_heatmap_with_terms, wrap_text
from .rescue_arrow import plot_rescue_arrow_heatmap, plot_staircase_rescue_heatmap

__all__ = [
    "compute_heatmap_figsize",
    "long_to_matrix",
    "plot_long_heatmap",
    "plot_tile_heatmap",
    "save_long_heatmap",
    "save_tile_heatmap",
    "significance_stars",
    "plot_heatmap_fan_species",
    "plot_heatmap_with_icons",
    "clustermap_annot",
    "plot_correlation_heatmap",
    "plot_oydeg_heatmap_enrichment",
    "plot_enrichment_dotplot",
    "pick_enrich_terms",
    "heatmap_with_row_bars",
    "relative_expression_heatmap_with_terms",
    "wrap_text",
    "plot_rescue_arrow_heatmap",
    "plot_staircase_rescue_heatmap",
]

def missingness_matrix(
    before,
    after,
    *,
    mode: str | None = None,
    present_color: str = "#F2F2F2",
    missing_color: str = "#3B6EA8",
    only_missing_rows: bool = True,
    xlabel_step: int | None = None,
    figsize: tuple[float, float] = (6.6, 5.2),
    title_fmt: str = "{n} metabolites",
):
    """QC missing-value matrix before / after filtering (metabolites x samples).

    Rows are sorted by missing sample count (high -> low); light grey = detected,
    blue = missing. Used to check that feature filtering removes sparse features
    rather than systematically excluding a batch of samples.

    Parameters
    ----------
    before, after : DataFrame
        Boolean detection masks (True = detected) for the full and filtered feature sets.
    only_missing_rows : bool
        Keep only features with at least one missing value (recommended when the
        overall missing rate is a few percent, otherwise the panel looks blank).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([present_color, missing_color])
    order = (~before).sum(axis=1).sort_values(ascending=False).index
    b = before.loc[order]
    a = after.loc[[i for i in order if i in set(after.index)]]
    if only_missing_rows:
        b = b[(~b).sum(axis=1) > 0]
        a = a[(~a).sum(axis=1) > 0]
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, mask, show_x in ((axes[0], b, True), (axes[1], a, False)):
        ax.imshow((~mask).to_numpy(dtype=float), aspect="auto", cmap=cmap,
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks([])
        step = xlabel_step or max(1, len(mask.columns) // 8)
        pos = list(range(0, len(mask.columns), step))
        if show_x:
            ax.set_xticks(pos)
            labels = []
            for i in pos:
                parts = str(mask.columns[i]).split("_")
                labels.append("_".join(parts[-2:]) if len(parts) >= 3 else str(mask.columns[i]))
            ax.set_xticklabels(labels, rotation=90, fontsize=8)
        else:
            ax.set_xticks([])
        ax.set_title(title_fmt.format(n=mask.shape[0]))
    if mode:
        axes[0].set_ylabel(f"{mode.upper()} metabolites (sorted by missing count)")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.20, wspace=0.12)
    return fig, axes
