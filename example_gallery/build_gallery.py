#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a static gallery of representative drawing-yh chart examples."""
from __future__ import annotations

import html
import json
import math
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

import drawing_yh
from drawing_yh import (
    OKABE_ITO,
    box_strip,
    bubble_plot,
    grouped_hbar,
    grouped_stack_bar,
    hist_panel,
    marker_dotplot,
    diverging_dot_matrix,
    parallel_centroid_guides,
    pca_score_plot,
    pca_iqr_outlier_screen,
    missingness_matrix,
    da_dot_summary,
    report,
    render_mean_dumbbell,
    save_fig,
    threshold_scatter,
    venn_diagram,
)
from drawing_yh.chord import chord_diagram, lr_role_chord_panel, rim_annotated_directional_chord
from drawing_yh.compartment_umap import compartment_umap
from drawing_yh.lollipop import lollipop_plot
from drawing_yh.network import embedding_regulatory_network, hub_spoke, pie_enrichment_network
from drawing_yh.heatmap.enrichment_dotplot import plot_enrichment_dotplot
from drawing_yh.heatmap.heatmap_clustered import clustermap_annot
from drawing_yh.heatmap.rescue_arrow import (
    plot_rescue_arrow_heatmap,
    plot_staircase_rescue_heatmap,
)
from drawing_yh.proportion_strip import fraction_by_age_figure
from drawing_yh.rescue_go_grid import rescue_go_grid
from drawing_yh.tile_heatmap import tile_heatmap
from drawing_yh.umap_overlay import umap_value_panels


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
GEN = OUT / "generated"
PAGES = OUT / "pages"
IMAGE_ASSETS = OUT / "assets" / "gallery_images"
REPO_BLOB_BASE = "https://github.com/Genesi599/python-drawing-yh/blob/main"


@dataclass(frozen=True)
class Example:
    slug: str
    category: str
    sub_category: str
    title: str
    image: Path
    source: Path
    use_case: str
    note: str
    tags: tuple[str, ...]


def _rel_url(path: Path) -> str:
    rel = Path(os.path.relpath(path.resolve(), OUT.resolve())).as_posix()
    return quote(rel, safe="/:#?&=%")


def _root_rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _anchor(prefix: str, value: str) -> str:
    chars = []
    last_dash = False
    for ch in value.lower():
        if ch.isalnum():
            chars.append(ch)
            last_dash = False
        elif not last_dash:
            chars.append("-")
            last_dash = True
    return f"{prefix}-{''.join(chars).strip('-') or 'section'}"


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)


def _add_group_ellipse(ax, points: np.ndarray, *, color: str, scale: float = 2.0) -> None:
    if len(points) < 3:
        return
    mean = points.mean(axis=0)
    cov = np.cov(points.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * scale * np.sqrt(np.maximum(eigvals, 0))
    ax.add_patch(
        Ellipse(
            xy=mean,
            width=width,
            height=height,
            angle=angle,
            facecolor=color,
            edgecolor=color,
            alpha=0.12,
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )
    )


def generate_box_plot() -> Path:
    rng = np.random.default_rng(3)
    vals = {
        "Young": rng.normal(2.2, 0.35, 28),
        "Middle": rng.normal(2.9, 0.42, 28),
        "Old": rng.normal(3.4, 0.38, 28),
    }
    colors = {"Young": OKABE_ITO[2], "Middle": OKABE_ITO[0], "Old": OKABE_ITO[1]}
    out = GEN / "box_plot.png"
    fig, ax = box_strip(
        vals,
        labels=list(vals),
        colors={**colors, **{f"{k}": v for k, v in colors.items()}},
        figsize=(3.35, 2.3),
        ylabel="Score",
        title="Group distribution",
        point_size=8,
        box_alpha=0.65,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_scatter_linear_fit() -> Path:
    rng = np.random.default_rng(5)
    x = np.linspace(20, 85, 46)
    y = 0.035 * x + rng.normal(0, 0.28, len(x)) + 1.0
    coef = np.polyfit(x, y, 1)
    out = GEN / "scatter_linear_fit.png"
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    ax.scatter(x, y, s=18, color=OKABE_ITO[0], alpha=0.78, edgecolor="white", linewidth=0.35)
    ax.plot(x, np.polyval(coef, x), color=OKABE_ITO[1], linewidth=1.2)
    ax.set_xlabel("Age")
    ax.set_ylabel("Module score")
    ax.set_title("Linear trend")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_bubble_plot() -> Path:
    pathways = ["Complement", "ECM", "OXPHOS", "Cytokine", "Proteostasis"]
    groups = ["Plasma", "BMIF", "Tissue"]
    rng = np.random.default_rng(7)
    rows = []
    for i, p in enumerate(pathways):
        for j, g in enumerate(groups):
            rows.append((p, g, rng.uniform(-1, 1), rng.uniform(10, 95)))
    df = pd.DataFrame(rows, columns=["pathway", "group", "effect", "size"])
    out = GEN / "bubble_plot.png"
    fig, ax = plt.subplots(figsize=(4.25, 2.45))
    x = df["group"].map({g: i for i, g in enumerate(groups)})
    y = df["pathway"].map({p: i for i, p in enumerate(pathways)})
    sc = ax.scatter(
        x,
        y,
        s=df["size"] * 2.2,
        c=df["effect"],
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        edgecolor="#303030",
        linewidth=0.25,
    )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_yticks(range(len(pathways)))
    ax.set_yticklabels(pathways)
    ax.set_title("Bubble summary")
    ax.tick_params(length=0)
    ax.grid(color="#e6e6e6", linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Effect")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_rank_plot() -> Path:
    rng = np.random.default_rng(11)
    genes = ["VSIG4", "PTX3", "PZP", "LILRB5", "LGALS3", "S100A4", "IL18BP", "SDC1"]
    vals = np.sort(rng.normal(0.36, 0.13, len(genes)))[::-1]
    out = GEN / "rank_plot.png"
    fig, ax = plt.subplots(figsize=(3.7, 2.35))
    colors = [OKABE_ITO[1] if v >= np.median(vals) else OKABE_ITO[0] for v in vals]
    ax.vlines(range(len(genes)), 0, vals, color="#8b949e", linewidth=0.8)
    ax.scatter(range(len(genes)), vals, s=26, color=colors, edgecolor="#222222", linewidth=0.35)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=45, ha="right")
    ax.set_ylabel("Rank score")
    ax.set_title("Ranked candidates")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_heatmap_tile() -> Path:
    rng = np.random.default_rng(13)
    mat = rng.normal(0, 1, (6, 7))
    out = GEN / "heatmap_tile.png"
    fig, ax = plt.subplots(figsize=(4.0, 2.65))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(7))
    ax.set_xticklabels(["EC", "Fib", "Mac", "VSMC", "T", "B", "Neu"], rotation=45, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(["GO", "KEGG", "Reactome", "LR", "Marker", "Module"])
    ax.set_title("Tile heatmap")
    for i in range(mat.shape[0] + 1):
        ax.axhline(i - 0.5, color="white", linewidth=0.7)
    for j in range(mat.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", linewidth=0.7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Z-score")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_pca_plot() -> Path:
    rng = np.random.default_rng(17)
    centers = np.array([[-1.4, -0.2], [0.7, 0.9], [1.4, -0.65]])
    colors = {"Young": OKABE_ITO[2], "Middle": OKABE_ITO[0], "Old": OKABE_ITO[1]}
    rows = []
    for label, center in zip(["Young", "Middle", "Old"], centers):
        pts = center + rng.normal(0, 0.27, (14, 2))
        for pc1, pc2 in pts:
            rows.append({"PC1": pc1, "PC2": pc2, "Group": label})
    df = pd.DataFrame(rows)

    out = GEN / "pca_score.png"
    fig, ax = pca_score_plot(
        df, colors=colors, group_order=["Young", "Middle", "Old"],
        x_var=38.0, y_var=17.0, title="PCA score plot",
        point_size=22, figsize=(3.35, 2.55),
        legend_kwargs={"ncol": 3},
    )
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_da_dot_summary() -> Path:
    import numpy as np
    rng = np.random.default_rng(3)
    groups = ["Lipid", "Amino Acid", "Carbohydrate", "Nucleotide"]
    rows = []
    for g in groups:
        for i in range(6):
            n = int(rng.integers(8, 26))
            nsig = int(rng.integers(2, max(3, n // 2)))
            nup = int(rng.integers(0, nsig + 1))
            rows.append({
                "sub": f"{g} sub-pathway {i+1}",
                "super": g,
                "n": n,
                "nsig": nsig,
                "mean_absr": float(rng.uniform(0.12, 0.38)),
                "DA": (2 * nup - nsig) / n,
            })
    data = pd.DataFrame(rows)
    out = GEN / "da_dot_summary.png"
    fig, _ = da_dot_summary(
        data, sub_col="sub", super_col="super",
        super_colors={"Lipid": "#BDBDBD", "Amino Acid": "#4F9E9E",
                      "Carbohydrate": "#9EC5E8", "Nucleotide": "#D26A3E"},
        title="DA dot summary (demo)", out_path=None,
    )
    save_fig(fig, out, also=(), save_description="DA dot summary: colour = DA score, size = mean |effect|, right = k/n.")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def generate_missingness_matrix() -> Path:
    rng = np.random.default_rng(7)
    n_feat, n_samp = 160, 24
    before = rng.random((n_feat, n_samp)) > rng.uniform(0.02, 0.45, size=(n_feat, 1))
    keep = np.arange(n_feat)[:120]
    after = before[keep]
    cols = [f"S{i+1:02d}" for i in range(n_samp)]
    out = GEN / "missingness_matrix.png"
    fig, axes = missingness_matrix(
        pd.DataFrame(before, columns=cols), pd.DataFrame(after, columns=cols),
        mode="POS", title_fmt="{n} features with missing",
    )
    save_fig(fig, out, also=(), save_description="QC missing-value matrix before/after filtering.")
    return out


def generate_pca_iqr_outlier_screen() -> Path:
    rng = np.random.default_rng(11)
    groups = ["Group A", "Group B"]
    rows = []
    for g in groups:
        for _ in range(28):
            rows.append({"PC1": rng.normal(0, 5), "PC2": rng.normal(0, 4), "Group": g})
    for i in range(4):
        rows.append({"PC1": rng.normal(-42, 3), "PC2": rng.normal(0, 6), "Group": "Group A"})
    coords = pd.DataFrame(rows)
    coords["flagged"] = coords["PC1"] < -25
    coords["label"] = [f"S{i:02d}" if f else "" for i, f in enumerate(coords["flagged"])]
    offsets = {f"S{i:02d}": ((7, 7, "left", "bottom") if i % 2 else (7, -9, "left", "top"))
               for i in range(len(coords))}
    out = GEN / "pca_iqr_outlier_screen.png"
    fig, ax = pca_iqr_outlier_screen(
        coords, group_col="Group", flag_col="flagged", label_col="label",
        label_offsets=offsets, iqr_k=2.0, title="PCA 2xIQR outlier screen",
    )
    save_fig(fig, out, also=(), save_description="PCA score plot with per-group 2xIQR boxes and flagged samples.")
    return out


def generate_pca_centroid_guides() -> Path:
    rng = np.random.default_rng(18)
    centers = {
        "Young": (-1.5, -0.45),
        "Middle": (0.25, 0.25),
        "Old": (1.65, 0.7),
    }
    colors = {"Young": OKABE_ITO[2], "Middle": OKABE_ITO[0], "Old": OKABE_ITO[1]}
    rows = []
    for label, center in centers.items():
        pts = np.array(center) + rng.normal(0, [0.25, 0.22], (12, 2))
        for pc1, pc2 in pts:
            rows.append({"PC1": pc1, "PC2": pc2, "Group": label})
    df = pd.DataFrame(rows)

    out = GEN / "pca_centroid_guides.png"
    fig, ax = pca_score_plot(
        df, colors=colors, group_order=["Young", "Middle", "Old"],
        x_var=41.0, y_var=16.0, title="PCA centroid guides",
        point_size=22, figsize=(3.35, 2.55), guides=True,
        guide_kwargs={"linewidth": 0.9, "alpha": 0.7},
        legend_kwargs={"ncol": 3},
    )
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_grouped_stack_bar() -> Path:
    cats = ["POS", "NEG", "MERGED"]
    values = {("full", "up"): [202, 164, 366], ("full", "down"): [108, 150, 258],
              ("robust", "up"): [75, 61, 136], ("robust", "down"): [53, 68, 121]}
    out = GEN / "grouped_stack_bar.png"
    fig, ax = grouped_stack_bar(
        cats, ["full", "robust"], stacks=["up", "down"], values=values,
        colors={"up": "#C0392B", "down": "#2E86AB"},
        hatches={"robust": "///"},
        xtick_labels=["POS", "NEG", "Merged\n(compounds)"],
        ylabel="# differential metabolites", title="Differential metabolite counts",
        figsize=(3.9, 3.0),
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_grouped_hbar() -> Path:
    classes = ["Phenylpropanoids and polyketides", "Organic acids and derivatives",
               "Lipids and lipid-like molecules", "Organoheterocyclic compounds",
               "Nucleosides, nucleotides, and analogues"]
    out = GEN / "grouped_hbar.png"
    fig, ax = grouped_hbar(
        classes,
        [{"name": "full (n=624)", "values": [2.35, 1.62, 1.41, 1.30, 1.05],
          "color": "#4C72B0", "highlight_label": "full, q<0.05"},
         {"name": "robust (n=257)", "values": [1.38, 1.20, 1.12, 1.05, 0.98],
          "color": "#DCDCDC", "edgecolor": "#8A8A8A", "linewidth": 0.4}],
        highlight=[True, False, False, False, False],
        highlight_color="#B2182B",
        annotations=["q = 0.025", "", "", "", ""],
        xlabel="fold enrichment (observed / expected)",
        title="Chemical class enrichment (ClassI)",
        figsize=(4.95, 3.1), left_margin=0.525,
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_hist_panel() -> Path:
    rng = np.random.default_rng(11)
    cv = np.clip(rng.normal(18, 6, 1700), 1, 60)
    out = GEN / "hist_panel.png"
    fig, ax = hist_panel(
        cv, bins=40, color="#4C72B0", xlabel="QC CV (%)", ylabel="# features",
        vline=30, vline_label="30%", panel_note="n = 1,783 features",
        figsize=(3.6, 3.0),
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_bubble_colorbar() -> Path:
    families = ["Tryptophan metabolism", "Histidine metabolism",
                "Nicotinate and nicotinamide", "D-Amino acid metabolism",
                "BCAA degradation"]
    columns = ["KEGG\nfull", "SMPDB\nfull", "KEGG\nrobust", "SMPDB\nrobust"]
    rng = np.random.default_rng(23)
    cmap = plt.get_cmap("Blues")
    items = []
    for i, fam in enumerate(families):
        for j, col in enumerate(columns):
            hits = rng.integers(1, 9)
            negp = rng.uniform(0.3, 1.6)
            colour = cmap(0.12 + 0.88 * negp / 1.7)
            items.append((col, fam, hits, colour))
    out = GEN / "bubble_colorbar.png"
    fig, ax, _ = bubble_plot(
        items, columns, families, size_max=10,
        title="Pathway ORA (nominal)", cell_w=0.28, cell_h=0.30,
        left_in=1.55, right_in=1.35, bottom_in=0.95, top_in=0.42,
        xtick_rotation=0, size_legend_label="hits",
        colorbar={"cmap": "Blues", "vmin": 0.2, "vmax": 1.7, "label": "-log10 p"},
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_threshold_scatter() -> Path:
    rng = np.random.default_rng(21)
    n = 1200
    log2fc = rng.normal(0, 0.16, n)
    vip = np.abs(rng.normal(0.7, 0.35, n))
    sig = (np.abs(log2fc) > np.log2(1.2)) & (rng.random(n) < 0.35)
    out = GEN / "threshold_scatter.png"
    fig, ax = threshold_scatter(
        log2fc, vip, highlight=sig, vlines=[0.0], hlines=[1.0],
        xlabel="log2 fold change (FH / NC)", ylabel="PLS-DA VIP",
        title="Effect size vs VIP",
        legend_labels=("not significant", "FDR<0.05 & |FC|>=1.2"),
        figsize=(3.35, 2.7),
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_marker_dotplot() -> Path:
    rows = ["Fib", "EC", "Mac", "VSMC", "T cell", "B cell"]
    genes = ["COL1A1", "PECAM1", "LYZ", "ACTA2", "CD3D", "MS4A1", "PTX3", "VSIG4"]
    rng = np.random.default_rng(19)
    data = []
    for r_i, r in enumerate(rows):
        for g_i, g in enumerate(genes):
            base = 0.22 + 0.55 * (r_i == (g_i % len(rows)))
            avg = base + rng.normal(0, 0.08)
            pct = np.clip(8 + 72 * base + rng.normal(0, 7), 0, 100)
            data.append((r, g, avg, pct))
    df = pd.DataFrame(data, columns=["subtype", "gene", "avg_expr", "pct_expr"])
    out = GEN / "marker_dotplot.png"
    fig, _, _ = marker_dotplot(
        df,
        rows,
        genes,
        title="Marker panel",
        xlabel="Marker gene",
        ylabel="Cell type",
        fig_size=(5.2, 3.25),
        row_colors=dict(zip(rows, OKABE_ITO)),
        block_per_gene={
            "COL1A1": "Lineage",
            "PECAM1": "Lineage",
            "LYZ": "Lineage",
            "ACTA2": "Lineage",
            "CD3D": "Lineage",
            "MS4A1": "Lineage",
            "PTX3": "State",
            "VSIG4": "State",
        },
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_dumbbell() -> Path:
    df = pd.DataFrame(
        {
            "edge": ["Fib -> EC", "Mac -> Fib", "VSMC -> EC", "T cell -> Mac", "B cell -> Mac"],
            "sample_mean_young": [0.18, 0.22, 0.12, 0.09, 0.07],
            "sample_mean_old": [0.34, 0.17, 0.23, 0.05, 0.12],
            "sample_delta_old_minus_young": [0.16, -0.05, 0.11, -0.04, 0.05],
            "age_sig": ["FDR<0.05", "nominal", "FDR<0.05", "nominal", "nominal"],
        }
    )
    base = GEN / "dumbbell"
    render_mean_dumbbell(
        df,
        out_base=str(base),
        title="Young vs Old mean",
        xlabel="Mean communication strength",
        subtitle=None,
        xlim_frac=1.45,
        legend_ncol=2,
    )
    base.with_suffix(".pdf").unlink(missing_ok=True)
    base.with_suffix(".svg").unlink(missing_ok=True)
    return base.with_suffix(".png")


def generate_venn() -> Path:
    out = GEN / "venn_diagram.png"
    a = {"PTX3", "VSIG4", "PZP", "LILRB5", "LGALS3", "IL18BP"}
    b = {"PTX3", "VSIG4", "PZP", "LILRB5", "CRYAB", "CTSG"}
    c = {"PTX3", "VSIG4", "PZP", "MZB1", "BPI", "CD9"}
    fig, _ = venn_diagram(
        [a, b, c],
        ["BMIF", "Plasma", "Array"],
        mode="equal",
        title="Shared candidates",
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_chord() -> Path:
    out = GEN / "chord_diagram.png"
    mat = pd.DataFrame(
        [[0, 5, 1, 3], [2, 0, 4, 1], [3, 1, 0, 5], [1, 3, 2, 0]],
        index=["HSC/MPP", "Mac", "BC", "Neu"],
        columns=["HSC/MPP", "Mac", "BC", "Neu"],
    )
    fig, _ = chord_diagram(mat, figsize=(3.8, 3.8), fontsize=8, pad=4.0)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_lr_chord_panel() -> Path:
    out = GEN / "lr_chord_panel.png"
    cell_colors = {
        "Neuron": "#4C6EDB",
        "Glia": "#58B368",
        "Fib": "#E07A5F",
        "Myeloid": "#9D4EDD",
        "VSMC": "#A97142",
    }
    base_edges = [
        ("NRXN3", "NLGN1", "Neuron", 1, 0.18, "Old > Young", "Rescued", "Rescued"),
        ("COL4A3", "ITGAV", "Fib", 3, 0.14, "Old > Young", "Rescued", "Not rescued"),
        ("NRG3", "ERBB4", "Myeloid", 4, 0.11, "Old < Young", "Rescued", "Not rescued"),
        ("LAMA2", "ITGB8", "Glia", 2, 0.10, "Old > Young", "Not rescued", "Not rescued"),
        ("TENM2", "ADGRL3", "VSMC", 5, 0.08, "Old > Young", "Not rescued", "Rescued"),
    ]
    rows = []
    for source, target, other_cell, cell_no, weight, direction, vc_status, met_status in base_edges:
        rows.extend([
            ("Aging change", source, target, other_cell, cell_no, weight, direction, "Aging"),
            ("VC rescue", source, target, other_cell, cell_no, weight, direction, vc_status),
            ("Met rescue", source, target, other_cell, cell_no, weight, direction, met_status),
        ])
    df = pd.DataFrame(
        rows,
        columns=["panel", "source", "target", "other_cell", "cell_no", "weight", "direction", "status"],
    )
    df["edge_color_base"] = df["other_cell"].map(cell_colors)
    df["edge_color"] = np.where(df["status"].eq("Not rescued"), "#D0D0D0", df["edge_color_base"])
    df["edge_alpha"] = np.where(df["status"].eq("Not rescued"), 0.28, 0.86)
    df["number"] = np.where(df["status"].eq("Not rescued"), "", df["cell_no"].astype(str))
    df["number_color"] = np.where(df["direction"].eq("Old > Young"), "#E67E22", "#1F77B4")
    fig, _, _ = lr_role_chord_panel(
        df,
        panel_order=["Aging change", "VC rescue", "Met rescue"],
        edge_label="other_cell",
        edge_color="edge_color",
        edge_alpha="edge_alpha",
        edge_number="number",
        edge_number_color="number_color",
        edge_legend_color="edge_color_base",
        edge_legend_title="Other cell number",
        edge_legend_order=list(cell_colors),
        status="status",
        status_palette={"Rescued": "#3A8E3A", "Not rescued": "#D0D0D0"},
        number_color_legend={"Old > Young": "#E67E22", "Old < Young": "#1F77B4"},
        source_role_label="Ligand / sender",
        target_role_label="Receptor / receiver",
        source_group_label="Ligands (sender cells)",
        target_group_label="Receptors (receiver cells)",
        group_label_fontsize=8,
        group_label_radius=1.54,
        legend_title="Legend",
        figsize=(12.4, 3.8),
        chord_size=3.8,
        legend_width_ratio=0.58,
        fontsize=7,
        panel_title_fontsize=9,
        legend_fontsize=7,
        legend_heading_fontsize=8,
        legend_title_fontsize=10,
        edge_number_jitter=0.030,
        width=0.075,
        pad=2.4,
        wspace=0.0,
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_diverging_dot_matrix() -> Path:
    """Synthetic signed-effect x p-value matrix showing the approved compact layout."""
    from matplotlib.colors import to_hex
    from matplotlib import colormaps

    rng = np.random.default_rng(241224)
    rows = [f"CT{i:02d}" for i in range(21)]
    cols = [f"TF{j:02d}" for j in range(15)]
    # Deterministic synthetic data: ten positive-direction columns and five negative.
    effect = rng.normal(0.0, 0.22, size=(len(rows), len(cols)))
    effect[:, :10] += rng.gamma(2.0, 0.14, size=(len(rows), 10))
    effect[:, 10:] -= rng.gamma(2.0, 0.13, size=(len(rows), 5))
    strength = np.linspace(0.55, 0.0, len(rows))[:, None]
    effect[:, :10] += strength * rng.uniform(0.15, 0.85, size=(len(rows), 10))
    effect[:, 10:] -= strength * rng.uniform(0.10, 0.60, size=(len(rows), 5))
    effect = np.clip(effect, -1.05, 1.05)
    score = np.clip(0.35 + 1.35 * np.abs(effect) + rng.gamma(1.1, 0.60, size=effect.shape), 0.0, 3.8085)
    pvals = 10.0 ** (-score)
    data = pd.DataFrame({
        "cell_type": np.repeat(rows, len(cols)),
        "tf": np.tile(cols, len(rows)),
        "delta_activity": effect.ravel(),
        "pvalue": pvals.ravel(),
    })
    palette20 = colormaps["tab20"]
    row_colors = {r: to_hex(palette20((i % 20) / 20.0)) for i, r in enumerate(rows)}
    fig, _, _ = diverging_dot_matrix(
        data, row_col="cell_type", col_col="tf", value_col="delta_activity", p_col="pvalue",
        row_order=rows, col_order=cols, title="TF activity changes: Stimulated vs Control",
        colorbar_title="Δ TF activity\n(Stim vs Ctrl)", vlim=0.65,
        colorbar_ticks=[-0.6, -0.3, 0.0, 0.3, 0.6], row_colors=row_colors, divider_after=10,
    )
    out = GEN / "diverging_dot_matrix.png"
    save_fig(fig, out, also=(".svg",))
    plt.close(fig)
    return out


def generate_pie_enrichment_network() -> Path:
    """Synthetic, self-contained demo of the compact pie-node enrichment map."""
    rng = np.random.default_rng(20261224)
    out = GEN / "pie_enrichment_network.png"
    cell_types = [f"Subtype {i + 1:02d}" for i in range(21)]
    cmap = plt.get_cmap("tab20")
    palette = {ct: matplotlib.colors.to_hex(cmap(i % 20)) if i < 20 else "#8C6D4F" for i, ct in enumerate(cell_types)}
    spec = [
        ("Up", "#B58A22", "#FFFDF7", "GO, KEGG & Reactome unified terms\nHigher in condition A", "up",
         [("projection", 45, "Axon guidance &\nneuronal morphogenesis", 4, (95, 235)),
          ("neurodevelopment", 0, "Neural development\n& cell migration", 2, (135, 220)),
          ("synapse", -45, "Synaptic transmission\n& plasticity", 6, (80, 165)),
          ("vesicle", -90, "Vesicular transport,\nendocytosis & axonal traffic", 2, (130, 285)),
          ("photo", -135, "Phototransduction &\nphotoreception", 2, (75, 130)),
          ("cation", 180, "Calcium & monoatomic\ncation transport", 3, (75, 135)),
          ("signalling", 135, "GPCR, RTK & RHO\nGTPase signalling", 3, (80, 150)),
          ("phosphorylation", 90, "Protein\nphosphorylation", 1, (190, 240))]),
        ("Down", "#147D6B", "#F8FCFB", "GO, KEGG & Reactome unified terms\nLower in condition A", "down",
         [("adhesion", 118, "Cell adhesion &\nactin cytoskeleton", 4, (85, 155)),
          ("signalling", 65, "RHO-RTK, MAPK, WNT\n& Hedgehog signalling", 6, (85, 165)),
          ("photo", 15, "Phototransduction &\nvisual perception", 2, (65, 115)),
          ("ion", -25, "Calcium & ion-channel\nsignalling and transport", 5, (75, 150)),
          ("neurodevelopment", -80, "Neural development,\nneurogenesis & migration", 3, (115, 220)),
          ("projection", -135, "Axon guidance &\nneuron morphogenesis", 2, (95, 180)),
          ("synapse", 170, "Synaptic transmission,\nplasticity & assembly", 4, (80, 145))])]
    label_xy = {
        "Up": {"projection": (0.868, 0.836), "neurodevelopment": (0.975, 0.194), "synapse": (0.412, -0.236),
               "vesicle": (0.030, -0.925), "photo": (-0.700, -0.645), "cation": (-0.995, -0.235),
               "signalling": (-0.775, 0.750), "phosphorylation": (0.000, 0.875)},
        "Down": {"photo": (0.805, 0.138), "ion": (0.900, -0.742), "neurodevelopment": (0.160, -0.945),
                 "projection": (-0.660, -0.690), "synapse": (-0.995, -0.190), "adhesion": (-0.490, 0.885),
                 "signalling": (0.410, 0.895)},
    }
    anchors = {"Up": dict((g, (x * 1.22, y * 1.22, "center")) for g, (x, y) in label_xy["Up"].items()),
               "Down": dict((g, (x * 1.22, y * 1.22, "right" if g == "photo" else "center")) for g, (x, y) in label_xy["Down"].items())}
    # Compact demo fixture: node positions and gene-set sizes mirror the audited
    # layout; pie compositions, labels, links and illustrative callout symbols
    # below are synthetic and generated deterministically.
    demo = json.loads((OUT / "assets" / "pie_enrichment_demo_layout.json").read_text(encoding="utf-8"))
    panels = []
    for key, accent, bg, side, arrow, groups in spec:
        nodes, edges, layout = [], [], {}
        for gid, angle, label_text, count, _range in groups:
            members = [row for row in demo[key] if row["group"] == gid]
            assert len(members) == count
            for j, row in enumerate(members):
                nid, value = row["id"], int(row["value"])
                layout[nid] = (row["x"], row["y"])
                active = rng.choice(len(cell_types), size=int(rng.integers(4, 14)), replace=False)
                raw = rng.gamma(1.4, 1.0, len(active)); raw = raw / raw.sum()
                comp = {cell_types[int(a)]: float(value * w) for a, w in zip(active, raw)}
                # Correct rounding drift on the final component.
                last = max(comp, key=comp.get); comp[last] += value - sum(comp.values())
                nodes.append({"id": nid, "label": f"{gid.title()} concept {j + 1}", "group": gid,
                              "value": value, "composition": comp})
        ids = [nd["id"] for nd in nodes]
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                same = next(nd["group"] for nd in nodes if nd["id"] == a) == next(nd["group"] for nd in nodes if nd["id"] == b)
                p = 0.56 if same else 0.055
                if rng.random() < p:
                    edges.append({"source": a, "target": b, "weight": float(rng.uniform(0.18, 0.76) if same else rng.uniform(0.16, 0.40))})
        for i in range(len(ids) - 1):
            if not any(e["source"] == ids[i] and e["target"] == ids[i + 1] for e in edges):
                edges.append({"source": ids[i], "target": ids[i + 1], "weight": float(rng.uniform(0.20, 0.33))})
        groups_dict = {gid: {"angle": float(angle), "label": lab, "label_xy": anchors[key][gid]} for gid, angle, lab, *_ in groups}
        panels.append({"key": key, "accent": accent, "background": bg, "side_label": side, "arrow": arrow,
                       "nodes": nodes, "edges": edges, "groups": groups_dict, "layout": layout})
    panels[0]["highlight"] = {"groups": ["synapse"], "fill": "#FBEBC1", "stroke": "#E6B322", "label_bg": "#FFF9E8",
                               "card": {"genes": ["GRIN1", "GRIA1", "DLG4", "SYP", "BDNF", "NRGN"], "xy": (1.605, -0.45), "facecolor": "white"}}
    panels[1]["highlight"] = {"groups": ["ion"], "fill": "#D8F0EA", "stroke": "#0E8F79", "label_bg": "#EFF9F6",
                               "card": {"genes": ["ANK2", "ANK3", "KCNB1", "RYR2", "ITPR2", "HCN1"], "xy": (1.605, -0.255), "facecolor": "#FBFEFD"}}
    fig, _info = pie_enrichment_network(panels, palette=palette, cell_type_order=cell_types)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_embedding_regulatory_network() -> Path:
    """Synthetic demo of the 2-row embedding + directed regulatory-network overlay.

    All coordinates, cell labels and edge weights below are self-contained demo
    values; the real retinal atlas application lives in the retina project and
    supplies its own coords / landmark medians / inferred edge tables.
    """
    rng = np.random.default_rng(20261225)
    out = GEN / "embedding_regulatory_network.png"
    state_colors = {"Neuron": "#1E8DAB", "Glia": "#6BA843",
                    "Vascular-stromal": "#D45A56", "Melanocyte": "#7B5AC8"}
    node_colors = {
        "Rod": "#0B6178", "Cone": "#127E9B", "ON BC": "#1E8DAB", "OFF BC": "#3FA9C4", "RGC": "#76C9DA",
        "Müller glia": "#4B7F2F", "Astrocyte": "#5E9A3A", "P-glia": "#77B54E",
        "Fib": "#A53545", "VSMC/Mural": "#C94D50", "EC": "#E07063",
        "Mel": "#5E3D9F", "Mel/Pig": "#8A6AD6",
    }
    # (state, landmark, synthetic cluster centre, n cells, sd_along, sd_across, angle deg)
    spec = [
        ("Neuron", "Rod", (-10.56, -7.58), 1100, 1.55, 1.10, -12),
        ("Neuron", "Cone", (-1.14, -4.72), 300, 0.85, 0.50, 12),
        ("Neuron", "ON BC", (-0.57, 1.18), 360, 0.95, 0.52, -24),
        ("Neuron", "OFF BC", (-6.55, 9.59), 300, 0.85, 0.52, 22),
        ("Neuron", "RGC", (-8.86, 2.10), 300, 1.25, 0.42, -32),
        ("Glia", "Müller glia", (6.71, 14.96), 560, 1.65, 0.78, -28),
        ("Glia", "Astrocyte", (8.53, 2.34), 260, 0.62, 0.48, 10),
        ("Glia", "P-glia", (12.46, -1.14), 220, 0.58, 0.42, 18),
        ("Vascular-stromal", "Fib", (10.53, -6.42), 520, 1.45, 0.92, -8),
        ("Vascular-stromal", "VSMC/Mural", (5.22, -14.06), 300, 1.15, 0.50, 16),
        ("Vascular-stromal", "EC", (8.07, -0.06), 260, 0.68, 0.36, -22),
        ("Melanocyte", "Mel", (12.44, 3.00), 280, 0.82, 0.50, 6),
        ("Melanocyte", "Mel/Pig", (17.74, -0.80), 170, 0.72, 0.42, -8),
    ]
    states = ["Neuron", "Glia", "Vascular-stromal", "Melanocyte"]
    coords_parts, label_parts, nodes = [], [], []
    for state, name, (cx, cy), n, s_long, s_short, ang in spec:
        theta = np.deg2rad(ang)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        # 8x synthetic cell count gives realistic atlas-like point density in the raster preview
        pts = rng.normal(0, 1, size=(n * 8, 2)) * np.array([s_long, s_short]) @ rot.T + np.array([cx, cy])
        coords_parts.append(pts)
        label_parts.extend([state] * (n * 8))
        mx, my = np.median(pts, axis=0)  # landmark positions are computed upstream of the template
        nodes.append({"id": name, "label": name, "state": state,
                      "x": float(mx), "y": float(my), "color": node_colors[name]})
    coords = np.vstack(coords_parts)
    labels = np.asarray(label_parts)
    # Illustrative directed weights only (TAP-style arrows; TRS-style T-bars are cross-state).
    activation = [
        ("Rod", "ON BC", 0.82), ("Rod", "RGC", 0.66), ("Cone", "ON BC", 0.75),
        ("ON BC", "OFF BC", 0.88), ("ON BC", "Astrocyte", 0.62), ("OFF BC", "Müller glia", 0.71),
        ("RGC", "ON BC", 0.68),
        ("Müller glia", "Rod", 0.77), ("Müller glia", "Cone", 0.69), ("Müller glia", "ON BC", 0.58),
        ("Müller glia", "Fib", 0.64), ("Astrocyte", "ON BC", 0.83), ("Astrocyte", "EC", 0.61),
        ("Astrocyte", "RGC", 0.54), ("P-glia", "Fib", 0.73), ("P-glia", "Mel", 0.59),
        ("Fib", "EC", 0.86), ("Fib", "P-glia", 0.63), ("Fib", "Müller glia", 0.58),
        ("VSMC/Mural", "Fib", 0.78), ("VSMC/Mural", "EC", 0.52),
        ("EC", "Fib", 0.74), ("EC", "Astrocyte", 0.68), ("EC", "RGC", 0.60),
        ("Mel", "Mel/Pig", 0.80), ("Mel", "Fib", 0.55), ("Mel/Pig", "Mel", 0.72), ("Mel/Pig", "EC", 0.57),
    ]
    repression = [
        ("Rod", "Müller glia", 0.86), ("Rod", "Fib", 0.78), ("Rod", "Mel", 0.62),
        ("Cone", "Astrocyte", 0.74), ("Cone", "EC", 0.58),
        ("ON BC", "VSMC/Mural", 0.69), ("ON BC", "Müller glia", 0.80),
        ("OFF BC", "P-glia", 0.75), ("OFF BC", "Fib", 0.63),
        ("RGC", "Müller glia", 0.90), ("RGC", "Mel/Pig", 0.66),
        ("Müller glia", "RGC", 0.82), ("Müller glia", "EC", 0.71), ("Müller glia", "Mel", 0.58),
        ("Astrocyte", "RGC", 0.65), ("Astrocyte", "VSMC/Mural", 0.77),
        ("P-glia", "ON BC", 0.60), ("P-glia", "Fib", 0.72),
        ("Fib", "RGC", 0.76), ("Fib", "Mel", 0.63),
        ("VSMC/Mural", "Müller glia", 0.57), ("VSMC/Mural", "Mel", 0.67),
        ("EC", "Cone", 0.70), ("EC", "Mel", 0.61),
        ("Mel", "Fib", 0.68), ("Mel", "ON BC", 0.56),
        ("Mel/Pig", "Müller glia", 0.73), ("Mel/Pig", "EC", 0.64),
    ]
    act_edges = [{"source": a, "target": b, "weight": w} for a, b, w in activation]
    rep_edges = [{"source": a, "target": b, "weight": w} for a, b, w in repression]
    fig, _info = embedding_regulatory_network(
        coords, labels, nodes=nodes,
        activation_edges=act_edges, repression_edges=rep_edges,
        state_order=states, state_colors=state_colors,
        activation_title="TAP-style activation arrows  ·  illustrative weights",
        repression_title="TRS-style repression T-bars  ·  cross-state only  ·  illustrative weights",
    )
    save_fig(fig, out)
    plt.close(fig)
    return out


def generate_hub_spoke() -> Path:
    out = GEN / "hub_spoke.png"
    outer = {
        "EC": {"size": 92, "color": 0.92},
        "Fib": {"size": 110, "color": 0.85},
        "Mac": {"size": 75, "color": 0.70},
        "VSMC": {"size": 66, "color": 0.55},
        "T cell": {"size": 42, "color": 0.38},
        "B cell": {"size": 38, "color": 0.30},
        "Neuron": {"size": 58, "color": 0.48},
    }
    mid = {
        "JUN": {"size": 80, "color": 0.72},
        "FOS": {"size": 68, "color": 0.62},
        "NFKB1": {"size": 60, "color": 0.52},
    }
    fig, _ = hub_spoke(
        hub="FOXO3",
        mid=mid,
        outer=outer,
        title="TF hub network",
        color_legend_label="Activity",
        size_legend=(40, 80, 110),
        figsize=(4.2, 4.2),
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_feature_plot() -> Path:
    from drawing_yh import feature_plot

    rng = np.random.default_rng(23)
    per = 200
    centers = np.array([[-2.6, 0.1], [2.1, 2.0], [1.4, -2.3]])
    coords = np.vstack([c + rng.normal(0, 0.7, (per, 2)) for c in centers])

    def marker(cluster_idx: int, strength: float = 3.0):
        v = rng.gamma(0.3, size=coords.shape[0])
        lo, hi = cluster_idx * per, (cluster_idx + 1) * per
        v[lo:hi] += rng.gamma(strength, size=per)
        return v

    values = {"PECAM1": marker(0), "COL1A1": marker(1), "LYZ": marker(2)}
    out = GEN / "feature_plot.png"
    fig, _ = feature_plot(coords, values, panel_size=1.95, point_size=7,
                          vmin="p2", vmax="p98")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_compartment_umap() -> Path:
    """Compartment / lineage UMAP：虚线 gap-filled 域 + 域内标签 + 右侧编号图例。

    对齐示例源码 drawing_yh/single-cell/compartment_umap/main.py。
    """
    rng = np.random.default_rng(7)
    comps = ["Neuron", "Glia", "Ciliary epithelium", "Vascular-stromal",
             "Melanocyte", "RPE", "Immune"]
    colors = {"Neuron": "#1e8dab", "Glia": "#b6f77c", "Ciliary epithelium": "#2a9d8f",
              "Vascular-stromal": "#f77c87", "Melanocyte": "#a07cf7",
              "RPE": "#7cf7a0", "Immune": "#f77cd0"}
    centers = [(0.0, 0.0), (2.6, 2.4), (4.0, 1.6), (2.2, -1.2),
               (3.6, -1.9), (0.4, 2.2), (1.4, -2.2)]
    coords, labels = [], []
    for comp, (x, y) in zip(comps, centers):
        n = int(rng.integers(180, 420))
        coords.append(rng.normal([x, y], 0.42, size=(n, 2)))
        labels += [comp] * n

    out = GEN / "compartment_umap.png"
    fig, ax, info = compartment_umap(
        np.vstack(coords), labels,
        order=comps, colors=colors,
        figsize=(6.4, 4.0),
        title="Biological compartments",
        label_offsets={"Immune": (0.0, 0.15)},
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_dpmp_pathway_link() -> Path:
    """三段式关联图：全量色带枢纽 + 左侧 top-N 放大块 + 右侧富集棒棒糖。

    对齐示例源码 drawing_yh/hybrid_chart/dpmp_pathway_link/main.py。
    """
    import pandas as pd
    from drawing_yh.hybrid_chart.dpmp_pathway_link import render_dpmp_pathway_link

    names = ['picolinoylglycine', 'urea', 'S-carboxyethylcysteine', 'cystine',
             'N2,N2-dimethylguanosine', 'N-linoleoylglycine', 'methylurea',
             '7-methylguanine', 'N1-methylinosine',
             'glycochenodeoxycholate 3-sulfate', '11-ketoetiocholanolone glucuronide',
             'glucose 6-phosphate', 'androsterone sulfate', 'isovalerate (i5:0)',
             'epiandrosterone sulfate', 'glycylleucine', '3-indoxyl sulfate',
             'N-acetylhistidine']

    rng = np.random.default_rng(11)
    n_all = 1034
    rho_all = rng.normal(0, 0.30, n_all)
    rho_all[:12] = np.linspace(0.86, 0.55, 12)
    rho_all[-12:] = np.linspace(-0.55, -0.86, 12)
    band = pd.DataFrame({'name': ['m%d' % i for i in range(n_all)],
                         'spearman_rho': rho_all})

    up_sig = pd.DataFrame({
        'name': names[:10] + ['m%d' % i for i in range(30)],
        'spearman_rho': np.r_[np.linspace(0.86, 0.60, 10), rng.uniform(0.05, 0.55, 30)],
    })
    dn_sig = pd.DataFrame({
        'name': names[8:18] + ['m%d' % (100 + i) for i in range(16)],
        'spearman_rho': np.r_[np.linspace(-0.86, -0.60, 10), rng.uniform(-0.55, -0.05, 16)],
    })
    significant = pd.concat([up_sig, dn_sig], ignore_index=True)

    out = GEN / "dpmp_pathway_link.png"
    fig, ax, info = render_dpmp_pathway_link(
        band=band,
        significant=significant.sort_values('spearman_rho', ascending=False),
        up_terms=[('Nicotinate and nicotinamide metabolism', 0.0008),
                  ('Steroid hormone biosynthesis', 0.0042),
                  ('Spermidine and Spermine Biosynthesis', 0.0210),
                  ('Metabolism of vitamins and cofactors', 0.0455)],
        dn_terms=[('ABC transporters', 0.0113),
                  ('Glycine and Serine Metabolism', 0.0320),
                  ('SLC transporter disorders', 0.0601)],
        members={
            'Nicotinate and nicotinamide metabolism':
                'N1-Me-2-pyridone-5-CA; N1-Me-4-pyridone-3-CA',
            'ABC transporters': 'cystine; urea',
            'Steroid hormone biosynthesis': 'DHEA-S; androsterone-G; etiocholanolone-G',
        },
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_heatmap_row_bars() -> Path:
    from drawing_yh import heatmap_with_row_bars

    rng = np.random.default_rng(29)
    rows = ["Fib", "EC", "Mac", "VSMC", "T cell", "B cell"]
    per = 3
    G = len(rows)
    Z = rng.normal(0, 0.6, (G, G * per))
    for i in range(G):
        Z[i, i * per:(i + 1) * per] += 2.3
    row_bars = {
        "Fib": [("extracellular matrix organization", 6.1), ("collagen fibril", 3.2)],
        "EC": [("vasculature development", 5.4), ("angiogenesis", 2.8)],
        "Mac": [("immune response", 4.9), ("phagocytosis", 2.4)],
        "VSMC": [("muscle contraction", 4.1)],
        "T cell": [("T cell activation", 3.8)],
        "B cell": [("B cell receptor signaling", 3.3)],
    }
    colors = dict(zip(rows, OKABE_ITO))
    out = GEN / "heatmap_row_bars.png"
    fig, _ = heatmap_with_row_bars(
        Z, row_labels=rows, row_bars=row_bars,
        block_sizes=[per] * G, row_colors=colors,
        z_clip=2.5, figsize=(6.2, 3.0),
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_oydeg_enrichment_heatmap() -> Path:
    from drawing_yh import plot_oydeg_heatmap_enrichment

    columns = ["Fib", "EC", "Mac"]
    colors = dict(zip(columns, [OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[1]]))
    genes = [
        "COL1A1", "COL3A1", "POSTN", "MMP2", "CXCL12",
        "PECAM1", "VWF", "KDR", "SOX18", "CLDN5",
        "C1QA", "LST1", "TYROBP", "APOE", "MERTK",
        "DCN", "LUM", "RGS5", "FLT1", "CSF1R",
    ]
    values = pd.DataFrame(0.0, index=genes, columns=columns)
    values.loc[genes[0:5], "Fib"] = [1.8, 1.5, 1.2, -1.1, -0.8]
    values.loc[genes[5:10], "EC"] = [1.6, 1.4, 1.1, -1.2, -0.9]
    values.loc[genes[10:15], "Mac"] = [1.7, 1.3, 1.1, -1.0, -0.8]
    values.loc["DCN", ["Fib", "EC"]] = [0.9, 0.4]
    values.loc["FLT1", ["EC", "Mac"]] = [0.8, 0.3]
    values.loc["CSF1R", "Mac"] = 0.9

    heat_blocks = [
        {"label": "Fib", "color": colors["Fib"], "s": 0, "e": 5},
        {"label": "EC", "color": colors["EC"], "s": 5, "e": 10},
        {"label": "Mac", "color": colors["Mac"], "s": 10, "e": 15},
        {"label": "Shared", "color": "#8b949e", "s": 15, "e": 20},
    ]
    gene_status = {}
    for gene in genes:
        gene_status[gene] = {}
        for col in columns:
            val = values.loc[gene, col]
            if val > 0:
                gene_status[gene][col] = "up"
            elif val < 0:
                gene_status[gene][col] = "down"
    right_blocks = [
        {
            "label": "Fib",
            "color": colors["Fib"],
            "groups": [
                ("Up in old", "#C0392B", [
                    {"term": "Extracellular Matrix Organization", "nlp": 3.4, "db": "G", "genes": ["COL1A1", "COL3A1", "POSTN", "MMP2"]},
                ]),
                ("Down in old", "#2166AC", [
                    {"term": "Chemokine Signaling", "nlp": 1.8, "db": "K", "genes": ["CXCL12"]},
                ]),
            ],
        },
        {
            "label": "EC",
            "color": colors["EC"],
            "groups": [
                ("Up in old", "#C0392B", [
                    {"term": "Vasculature Development", "nlp": 2.8, "db": "G", "genes": ["PECAM1", "VWF", "KDR", "SOX18"]},
                ]),
            ],
        },
        {
            "label": "Mac",
            "color": colors["Mac"],
            "groups": [
                ("Up in old", "#C0392B", [
                    {"term": "Phagosome", "nlp": 2.5, "db": "K", "genes": ["C1QA", "TYROBP", "APOE", "MERTK"]},
                ]),
            ],
        },
    ]
    out = GEN / "oydeg_enrichment_heatmap.png"
    fig, _ = plot_oydeg_heatmap_enrichment(
        values,
        heat_blocks=heat_blocks,
        label_genes=["COL1A1", "POSTN", "CXCL12", "PECAM1", "KDR", "CLDN5", "C1QA", "TYROBP", "APOE", "FLT1"],
        gene_status=gene_status,
        column_colors=colors,
        right_blocks=right_blocks,
        heatmap_title="Top aging DEGs (log2FC)",
        right_title="KEGG + GO enrichment",
        figsize=(6.9, 5.2),
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out



def generate_volcano_gene_rails() -> Path:
    """Volcano + per-direction gene rails（合成数据，演示库模板版式）。"""
    from drawing_yh.volcano_plot import volcano_with_gene_rails

    rng = np.random.default_rng(11)
    n_marker = 260
    n_bg = 2400
    effect = np.concatenate([
        rng.normal(0.0, 0.18, n_bg),
        rng.normal(0.75, 0.25, n_marker // 2),
        -rng.normal(0.70, 0.22, n_marker // 2),
    ])
    fdr = np.clip(
        np.concatenate([
            rng.uniform(0.05, 1.0, n_bg),
            10 ** (-rng.uniform(1.4, 18.0, n_marker // 2)),
            10 ** (-rng.uniform(1.4, 30.0, n_marker // 2)),
        ]),
        1e-30,
        1.0,
    )
    names = [f"GENE{i}" for i in range(len(effect))]
    df = pd.DataFrame({"gene": names, "log2FC": effect, "padj": fdr})

    fig, _ax, _plotted = volcano_with_gene_rails(
        df, "log2FC", "padj", label_col="gene",
        p_cutoff=0.05, fc_cutoff=0.25, top_per_direction=15,
        xlabel="Effect (log2FC)  (left: down; right: up)",
        ylabel="\u2212log10(FDR)",
        legend=True,
    )
    out = GEN / "volcano_gene_rails.png"
    save_fig(fig, out)
    plt.close(fig)
    return out


def generate_volcano_tissues_shared_x() -> Path:
    """Two-tissue stacked mini volcanos on one shared x-axis（合成数据，演示已批准模板）."""
    from drawing_yh.volcano_plot import volcano_tissues_shared_x

    def _toy_tissue(seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n_up, n_down, n_bg = 110, 110, 1900
        effect = np.concatenate([
            rng.normal(0.0, 0.20, n_bg),
            rng.normal(0.95, 0.38, n_up),
            -rng.normal(0.88, 0.34, n_down),
        ])
        padj = np.clip(np.concatenate([
            rng.uniform(0.055, 1.0, n_bg),
            10 ** (-rng.uniform(1.4, 12.0, n_up)),
            10 ** (-rng.uniform(1.4, 9.0, n_down)),
        ]), 1e-20, 1.0)
        names = [f"GENE{i:04d}" for i in range(len(effect))]
        return pd.DataFrame({"gene": names, "log2FC": effect, "padj": padj})

    panels = [
        {"name": "Tissue A", "df": _toy_tissue(23), "x": "log2FC", "y": "padj", "label_col": "gene",
         "up_color": "#B2182B", "down_color": "#1D4E9A"},
        {"name": "Tissue B", "df": _toy_tissue(41), "x": "log2FC", "y": "padj", "label_col": "gene",
         "up_color": "#D48800", "down_color": "#009E73"},
    ]
    fig, _axes, _plotted = volcano_tissues_shared_x(
        panels,
        xticks=(-6, -4, -2, 0, 2, 4, 6),
        yticks=((0, 5, 10), (0, 4, 8)),
    )
    out = GEN / "volcano_tissues_shared_x.png"
    save_fig(fig, out)
    plt.close(fig)
    return out


def generate_gsea_running_es_gallery() -> Path:
    """Direction-aware mini GSEA running-ES gallery (synthetic toy enrichment curves)."""
    from drawing_yh.gsea import gsea_running_es_gallery

    def _toy_curve(seed: int, sign: int, n: int = 1600, n_hits: int = 58):
        rng = np.random.default_rng(seed)
        pos = np.arange(n)
        x = pos / (n - 1)
        metric = 5.0 * (1.0 - 2.0 * x) + rng.normal(0.0, 0.18, n)
        if sign > 0:
            hits = np.unique(np.round(rng.beta(0.62, 1.95, n_hits) * (n - 1)).astype(int))
        else:
            hits = np.unique(np.round((1.0 - rng.beta(0.62, 1.95, n_hits)) * (n - 1)).astype(int))
        w = np.abs(metric[hits])
        inc = np.zeros(n)
        inc[hits] = w / w.sum()
        miss = 1.0 - np.isin(pos, hits).astype(float)
        running = np.cumsum(inc - miss / miss.sum())
        return running, hits, metric

    def _panel(group, title, row, col, seed, sign, nes, q):
        running, hits, metric = _toy_curve(seed, sign)
        if sign > 0:
            hi = max(0.55, np.ceil(running.max() * 6) / 6 + 0.08)
            ylim = (-0.27, round(float(hi), 2))
            yticks = np.round(np.arange(0, ylim[1] + 0.001, 0.2), 1).tolist()
        else:
            lo = round(float(min(-0.65, running.min() - 0.25)), 2)
            ylim = (round(float(lo), 2), 0.12)
            yticks = [t for t in np.round(np.arange(0, ylim[0] - 0.05, -0.2), 1).tolist() if t > lo + 0.05]
        return {
            "group": group, "title": title, "row": row, "col": col,
            "running_es": running, "hits": hits, "rank_metric": metric,
            "nes": nes, "fdr_q": q, "ylim": ylim, "yticks": yticks,
        }

    groups = [
        {"name": "Tissue A", "up": "#B2182B", "down": "#1D4E9A"},
        {"name": "Tissue B", "up": "#D48800", "down": "#009E73"},
    ]
    panels = [
        _panel("Tissue A", "Up theme 1", 0, 0, 11, +1, +2.35, 0.0002),
        _panel("Tissue A", "Up theme 2", 0, 1, 12, +1, +2.21, 0.0031),
        _panel("Tissue A", "Down theme 1", 1, 0, 13, -1, -1.94, 0.0214),
        _panel("Tissue A", "Down theme 2", 1, 1, 14, -1, -1.88, 0.0126),
        _panel("Tissue B", "Up theme 3", 0, 0.5, 15, +1, +1.84, 0.0382),
        _panel("Tissue B", "Down theme 3", 1, 0, 16, -1, -2.16, 0.0118),
        _panel("Tissue B", "Down theme 4", 1, 1, 17, -1, -1.97, 0.0324),
    ]
    fig, _axes, _plotted = gsea_running_es_gallery(panels, groups)
    out = GEN / "gsea_running_es_gallery.png"
    save_fig(fig, out)
    plt.close(fig)
    return out


def generate_venn_enrichment_panels() -> Path:
    """Two-band vertical Venn + region-matched enrichment bars (original bulk-aging layout)."""
    from drawing_yh.venn import venn_enrichment_panels

    shared_down = ["FA2H", "MAL", "NAALAD2", "ENSMFAG00000012041"]
    groups = [
        {
            "key": "old_up", "label": "Old-up",
            "top": {"label": "Retina", "ids": [f"UP_RET_{i}" for i in range(118)], "display_count": 116},
            "bottom": {"label": "RPE/Choroid", "ids": [f"UP_CHO_{i}" for i in range(84)]},
            "colors": {"top": "#B2182B", "bottom": "#D48800"},
            "blocks": [
                {"scope": "top_only", "tag": "RU", "rows": [
                    {"term": "Synapse Pruning (GO:0098883)", "genes": ["TREM2", "DKK1"], "neg_log10_p": 3.288925},
                    {"term": "Regulation of Neuron Differentiation (GO:0045664)", "genes": ["TIAM1", "HEY1", "CALR", "DKK1"], "neg_log10_p": 3.386697},
                    {"term": "Positive Regulation of Endocytosis (GO:0045807)", "genes": ["TF", "TREM2", "CALR", "DOCK2", "CLU"], "neg_log10_p": 4.293263},
                    {"term": "NGF-stimulated Transcription R-HSA-9031628", "genes": ["LYL1", "TF", "ID1", "ID3"], "neg_log10_p": 4.381925},
                    {"term": "Negative Regulation of Amyloid Fibril Formation (GO:1905907)", "genes": ["TREM2", "CLU", "CRYAB"], "neg_log10_p": 4.492456},
                    {"term": "Regulation Of IGF Transport And Uptake By IGFBPs R-HSA-381426", "genes": ["TF", "SERPINA1", "CHRDL1", "CP", "PRSS23", "SCG2"], "neg_log10_p": 4.628434},
                ]},
                {"scope": "bottom_only", "tag": "CU", "opacity": 0.40, "rows": [
                    {"term": "Organic Cation Transport (GO:0015695)", "genes": ["SLC44A5", "SLC22A3", "SLC7A6", "SLC43A1"], "neg_log10_p": 3.914195},
                ]},
            ],
        },
        {
            "key": "old_down", "label": "Old-down",
            "top": {"label": "Retina", "ids": shared_down + [f"DOWN_RET_{i}" for i in range(52)], "display_count": 52},
            "bottom": {"label": "RPE/Choroid", "ids": shared_down + [f"DOWN_CHO_{i}" for i in range(205)] + ["UP_CHO_0", "UP_CHO_1"], "display_count": 205},
            "colors": {"top": "#1D4E9A", "bottom": "#009E73", "shared": "#0E7686"},
            "blocks": [
                {"scope": "top_only", "tag": "RD", "rows": [
                    {"term": "Regulation of Protein Localization to Early Endosome (GO:1902965)", "genes": ["ROCK2", "VEGFA"], "neg_log10_p": 3.566559},
                ]},
                {"scope": "shared", "genes": shared_down},
                {"scope": "bottom_only", "tag": "CD", "rows": [
                    {"term": "Cell adhesion molecules", "genes": ["SELP", "NLGN3", "MAG", "CADM3", "MPZ", "CLDN19", "ITGA6"], "neg_log10_p": 3.538048, "analysis_type": "KEGG"},
                    {"term": "Extracellular Matrix Organization R-HSA-1474244", "genes": ["BMP4", "COL1A1", "SPARC", "CAPN6", "COL5A2", "DAG1", "SERPINH1", "ADAM10", "COL8A1", "ITGA6"], "neg_log10_p": 3.356518},
                ]},
            ],
        },
    ]
    fig, _info = venn_enrichment_panels(groups)
    out = GEN / "venn_enrichment_panels.png"
    save_fig(fig, out)
    plt.close(fig)
    return out


def generate_enrichment_updown() -> Path:
    """Up/down enrichment bars — 代谢物通路富集（随龄升高 / 降低两栏）。"""
    from drawing_yh.bar import enrich_up_down
    data = Path(__file__).resolve().parents[1] / "drawing_yh" / "bar" / "enrichment_bar" / "data"
    out = GEN / "enrichment_updown.png"
    fig, ax_up, ax_down, df_up, df_down = enrich_up_down(
        "KEGG",
        up_file=data / "example_enrich_up.csv",
        down_file=data / "example_enrich_down.csv",
        up_color="red", down_color="blue", alpha=0.1,
        n_term_up=min(6, 6), n_term_down=min(6, 6),
        up_title="Pathways enriched in metabolites up with age",
        down_title="Pathways enriched in metabolites down with age",
    )
    xmax = max(ax_up.get_xlim()[1], ax_down.get_xlim()[1])
    ax_up.set_xlim(0, xmax)
    ax_down.set_xlim(0, xmax)
    save_fig(fig, out, also=(),
             save_description="Metabolite pathway enrichment, up- vs down-with-age panels "
                              "(x = -log10 p, term + hit molecules annotated in-bar).")
    plt.close(fig)
    return out


def _safe_generate(name: str, fn):
    """单条示例生成失败时跳过，不中断整份 gallery 构建。

    历史资源缺失（如 enrichment_bar/data 下的 csv 不在 checkout）曾让整份
    build_gallery 崩掉，新模板因此进不了 gallery（2026-12-10 修）。
    """
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        print(f"[gallery] skip {name}: {type(exc).__name__}: {exc}")
        return None


def generate_enrichment_dotplot() -> Path:
    """富集 bubble dotplot：term × 亚群，颜色=-log10(padj)，大小=hits。"""
    rng = np.random.default_rng(41)
    subtypes = ["Kupffer", "Monocyte", "cDC2", "T cell"]
    terms = ["Lysosome", "Phagosome", "Antigen processing", "Cytokine signaling",
             "Oxidative phosphorylation", "Apoptosis", "Cell cycle", "Complement"]
    rows = []
    for t in terms:
        for s in subtypes:
            hits = int(rng.integers(4, 28))
            rows.append({
                "subtype": s, "Term": t,
                "Adjusted P-value": float(rng.uniform(1e-6, 0.2)),
                "hits": hits, "term_size": int(rng.integers(40, 260)),
                "Genes": ",".join(f"G{i}" for i in range(min(hits, 6))),
            })
    df = pd.DataFrame(rows)
    out = GEN / "enrichment_dotplot.png"
    res = plot_enrichment_dotplot(df, columns=subtypes, top_terms=8,
                                  title="Pathway enrichment")
    if res is None:
        raise RuntimeError("plot_enrichment_dotplot returned None")
    fig, _ax = res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_clustermap_annot() -> Path:
    """带格内值标注 + 行/列色块的聚类热图。"""
    rng = np.random.default_rng(43)
    genes = [f"Gene{i}" for i in range(1, 13)]
    samples = ["Y1", "Y2", "Y3", "O1", "O2", "O3"]
    z = pd.DataFrame(rng.normal(0, 1, (len(genes), len(samples))),
                     index=genes, columns=samples)
    grp = ["#4C72B0"] * 3 + ["#DD8452"] * 3   # col_colors 需颜色，不是分组名
    out = GEN / "clustermap_annot.png"
    fig = clustermap_annot(z, z, col_colors=grp, row_cluster=True,
                           col_cluster=False, annot_fmt=".1f",
                           title="Clustermap with in-cell values",
                           cbar_label="z-score")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close("all")
    return out


def _rescue_demo_df() -> pd.DataFrame:
    genes = ["Saa3", "Nid1", "Il16", "Cdkn1a", "Tgfb1", "Ccl2"]
    ctxs = ["Liver", "Spleen", "Kidney"]
    rows = []
    for g in genes:
        for c in ctxs:
            rows.append({
                "gene": g, "context": c,
                "aging_lfc": float(np.random.default_rng(7).normal(1.2, 0.8)),
                "rescue_lfc": float(np.random.default_rng(11).normal(-1.0, 0.7)),
                "aging_padj": 1e-4, "rescue_padj": 1e-3, "n": 5,
            })
    return pd.DataFrame(rows)


def generate_rescue_arrow_heatmap() -> Path:
    """配对箭头 rescue 热图（aging vs rescue 双向）。"""
    df = _rescue_demo_df()
    out = GEN / "rescue_arrow_heatmap.png"
    res = plot_rescue_arrow_heatmap(
        df, row="gene", column="context",
        aging_lfc="aging_lfc", rescue_lfc="rescue_lfc",
        aging_padj="aging_padj", rescue_padj="rescue_padj", count="n",
        title="Rescue arrows", xlabel="Tissue", ylabel="Gene",
    )
    fig = res[0] if isinstance(res, tuple) else res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close("all")
    return out


def generate_rescue_staircase_heatmap() -> Path:
    """阶梯式 rescue 热图（多 panel 按上/下排）。"""
    df = _rescue_demo_df()
    df["panel"] = np.where(df["aging_lfc"] > 0, "Up with age", "Down with age")
    out = GEN / "rescue_staircase_heatmap.png"
    res = plot_staircase_rescue_heatmap(
        df, row="gene", column="context", panel="panel",
        aging_lfc="aging_lfc", rescue_lfc="rescue_lfc",
        aging_padj="aging_padj", rescue_padj="rescue_padj", count="n",
        title="Staircase rescue", xlabel="Tissue", ylabel="Gene",
    )
    fig = res[0] if isinstance(res, tuple) else res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close("all")
    return out


def generate_lollipop() -> Path:
    """横向 lollipop：带符号效应量排序。"""
    rng = np.random.default_rng(47)
    vals = pd.Series(rng.normal(0, 1.4, 18),
                     index=[f"Term{i}" for i in range(1, 19)])
    out = GEN / "lollipop.png"
    res = lollipop_plot(vals, xlabel="Mean effect (old − young)", ylabel="")
    fig = res[0] if isinstance(res, tuple) else res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_fraction_by_age() -> Path:
    """Young/Old 比例箱线 + 逐样本散点。"""
    rng = np.random.default_rng(53)
    rows = []
    for lab in ["B cell", "Plasma", "Myeloid", "T cell"]:
        for age in ("Young", "Old"):
            for _ in range(7):
                rows.append({"age_stage": age, "label": lab,
                             "fraction": float(np.clip(rng.normal(
                                 0.18 if age == "Young" else 0.24, 0.05), 0.01, 0.6))})
    df = pd.DataFrame(rows)
    # 该函数内部用 save_fig 落盘，返回 outbase（Path），不回 fig
    base = GEN / "fraction_by_age"
    fraction_by_age_figure(
        df, ["B cell", "Plasma", "Myeloid", "T cell"],
        title="Immune fraction by age", ylabel="Fraction of cells",
        outbase=base, fig_h=3.0,
    )
    plt.close("all")
    return base.with_suffix(".png")


def generate_tile_heatmap() -> Path:
    """TF 风格方形 tile 热图（可叠显著性）。"""
    rng = np.random.default_rng(59)
    tf = [f"TF{i}" for i in range(1, 9)]
    cl = ["C1", "C2", "C3", "C4", "C5"]
    mat = pd.DataFrame(rng.normal(0, 1, (len(tf), len(cl))), index=tf, columns=cl)
    pv = pd.DataFrame(rng.uniform(0, 0.2, mat.shape), index=tf, columns=cl)
    out = GEN / "tile_heatmap.png"
    res = tile_heatmap(mat, pvalue_matrix=pv, title="TF activity (square tiles)",
                       ylabel="TF", cbar_label="scaled activity")
    fig = res[0] if isinstance(res, tuple) else res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close("all")
    return out


def generate_umap_value_panels() -> Path:
    """多 panel UMAP 数值叠加（DA / log2FC），带右侧质心编号键。"""
    rng = np.random.default_rng(61)
    pops = ["Pop A", "Pop B", "Pop C"]
    centers = [(-2.0, 0.5), (1.5, 1.8), (1.0, -1.8)]
    x, y, lab, val = [], [], [], []
    for p, (cx, cy) in zip(pops, centers):
        n = 320
        x.append(rng.normal(cx, 0.55, n))
        y.append(rng.normal(cy, 0.55, n))
        lab += [p] * n
        val.append(rng.normal(0, 0.8, n))
    panels = [{
        "x": np.concatenate(x), "y": np.concatenate(y),
        "cell_values": np.concatenate(val), "cell_labels": np.array(lab),
        "title": "Aging log2FC",
    }]
    out = GEN / "umap_value_panels.png"
    res = umap_value_panels(panels, ncols=1, panel_w=4.6, panel_h=3.4,
                            cbar_label="log2FC (old / young)")
    fig = res[0] if isinstance(res, tuple) else res
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close("all")
    return out


def generate_rescue_go_grid() -> Path:
    """多组织 GO 富集分栏列表图（横条 = -log10 padj，附基因列表与组织图标）。

    数据为合成示例；真实用法见 drawing_yh/rescue_go_grid.py 的 docstring
    ——模板只作图，显著性筛选交给调用方。
    """
    rng = np.random.default_rng(71)
    tissues = ["liver", "lung", "brain", "spleen", "kidney", "muscle",
               "lymphnode", "duodenum", "wat"]
    labels = {"liver": "Liver", "lung": "Lung", "brain": "Brain",
              "spleen": "Spleen", "kidney": "Kidney", "muscle": "Muscle",
              "lymphnode": "Lymph node", "duodenum": "Duodenum", "wat": "WAT"}
    terms = {
        "up": [
            ("Regulation Of Cell Migration",
             "Nt5c1; Flt1; Rock2; Flt4; Serpine1; Fam107a; Stc1"),
            ("Extracellular Matrix Organization",
             "Asp; Postn; Gsn; Exoc8; Col12a1; Mmp3; Lamc1"),
            ("Sprouting Angiogenesis",
             "Bmper; Flt4; Srf; Kdr; Cdh13; Nrp2; Thbs1"),
            ("Positive Regulation Of Cytokine Production",
             "Cd274; Cd40; Ebi3; Ptgs2; Aif1; Il1h1; Dhx58"),
            ("Regulation Of Inflammatory Response",
             "Fpr2; Aoah; Ptgs2; Pla2g7; Usp18; Ccl5; Nlrp2"),
        ],
        "down": [
            ("Fatty Acid Catabolic Process",
             "Abcd2; Slc25a17; Ehhadh; Abhd2; Eci2; Echdc1; Hao1"),
            ("Alpha-Amino Acid Biosynthetic Process",
             "Sds; Cps1; Mthfd1; Pah; Sdsl"),
            ("Response To Insulin",
             "Selenos; Got1; Insig2; Capn10; Slc2a1; Irs2; Tsc1"),
            ("Fatty Acid Beta-Oxidation",
             "Abcd2; Slc25a17; Ehhadh; Ivd; Eci2; Echdc1; Crot"),
        ],
    }
    padj = {"up": [1e-8, 3e-6, 2e-5, 4e-4, 3e-3],
            "down": [5e-7, 2e-5, 8e-5, 6e-4, 2e-3]}
    rows = []
    for tis in tissues:
        for direction in ("up", "down"):
            for i, (term, genes) in enumerate(terms[direction]):
                if rng.random() < 0.18:
                    continue
                rows.append({
                    "tissue": tis, "direction": direction, "term": term,
                    "genes": genes,
                    "padj": padj[direction][min(i, len(padj[direction]) - 1)]
                            * float(rng.uniform(0.6, 1.6)),
                })
    df = pd.DataFrame(rows)
    out = GEN / "rescue_go_grid.png"
    fig = rescue_go_grid(
        df,
        direction_order=["up", "down"],
        direction_colors={"up": "#5AA6A6", "down": "#DD8452"},
        direction_labels={
            "up": "Aging Up-Rescued  (aging up, depletion reverses down)",
            "down": "Aging Down-Rescued  (aging down, depletion reverses up)",
        },
        top_n_per_dir=4, gene_max=6,
        title="rescue-gene GO terms",
        tissue_label_map=labels,
    )
    save_fig(fig, str(out), also=())
    plt.close(fig)
    return out


def generate_all() -> dict[str, Path]:
    GEN.mkdir(parents=True, exist_ok=True)
    _raw = {
        "volcano_gene_rails": _safe_generate("volcano_gene_rails", generate_volcano_gene_rails),
        "volcano_tissues_shared_x": _safe_generate("volcano_tissues_shared_x", generate_volcano_tissues_shared_x),
        "gsea_running_es_gallery": _safe_generate("gsea_running_es_gallery", generate_gsea_running_es_gallery),
        "venn_enrichment_panels": _safe_generate("venn_enrichment_panels", generate_venn_enrichment_panels),
        "box_plot": _safe_generate("box_plot", generate_box_plot),
        "scatter_linear_fit": _safe_generate("scatter_linear_fit", generate_scatter_linear_fit),
        "bubble_plot": _safe_generate("bubble_plot", generate_bubble_plot),
        "rank_plot": _safe_generate("rank_plot", generate_rank_plot),
        "heatmap_tile": _safe_generate("heatmap_tile", generate_heatmap_tile),
        "pca_score": _safe_generate("pca_score", generate_pca_plot),
    "pca_iqr_outlier_screen": _safe_generate("pca_iqr_outlier_screen", generate_pca_iqr_outlier_screen),
    "missingness_matrix": _safe_generate("missingness_matrix", generate_missingness_matrix),
    "da_dot_summary": _safe_generate("da_dot_summary", generate_da_dot_summary),
        "pca_centroid_guides": _safe_generate("pca_centroid_guides", generate_pca_centroid_guides),
        "grouped_stack_bar": _safe_generate("grouped_stack_bar", generate_grouped_stack_bar),
        "grouped_hbar": _safe_generate("grouped_hbar", generate_grouped_hbar),
        "enrichment_updown": _safe_generate("enrichment_updown", generate_enrichment_updown),
        "hist_panel": _safe_generate("hist_panel", generate_hist_panel),
        "bubble_colorbar": _safe_generate("bubble_colorbar", generate_bubble_colorbar),
        "threshold_scatter": _safe_generate("threshold_scatter", generate_threshold_scatter),
        "marker_dotplot": _safe_generate("marker_dotplot", generate_marker_dotplot),
        "diverging_dot_matrix": _safe_generate("diverging_dot_matrix", generate_diverging_dot_matrix),
        "feature_plot": _safe_generate("feature_plot", generate_feature_plot),
        "compartment_umap": _safe_generate("compartment_umap", generate_compartment_umap),
        "dpmp_pathway_link": _safe_generate("dpmp_pathway_link", generate_dpmp_pathway_link),
        "enrichment_dotplot": _safe_generate("enrichment_dotplot", generate_enrichment_dotplot),
        "clustermap_annot": _safe_generate("clustermap_annot", generate_clustermap_annot),
        "rescue_arrow_heatmap": _safe_generate("rescue_arrow_heatmap", generate_rescue_arrow_heatmap),
        "rescue_staircase_heatmap": _safe_generate("rescue_staircase_heatmap", generate_rescue_staircase_heatmap),
        "lollipop": _safe_generate("lollipop", generate_lollipop),
        "fraction_by_age": _safe_generate("fraction_by_age", generate_fraction_by_age),
        "tile_heatmap": _safe_generate("tile_heatmap", generate_tile_heatmap),
        "umap_value_panels": _safe_generate("umap_value_panels", generate_umap_value_panels),
        "rescue_go_grid": _safe_generate("rescue_go_grid", generate_rescue_go_grid),
        "heatmap_row_bars": _safe_generate("heatmap_row_bars", generate_heatmap_row_bars),
        "oydeg_enrichment_heatmap": _safe_generate("oydeg_enrichment_heatmap", generate_oydeg_enrichment_heatmap),
        "dumbbell": _safe_generate("dumbbell", generate_dumbbell),
        "venn_diagram": _safe_generate("venn_diagram", generate_venn),
        "chord_diagram": _safe_generate("chord_diagram", generate_chord),
        "lr_chord_panel": _safe_generate("lr_chord_panel", generate_lr_chord_panel),
        "hub_spoke": _safe_generate("hub_spoke", generate_hub_spoke),
        "pie_enrichment_network": _safe_generate("pie_enrichment_network", generate_pie_enrichment_network),
        "embedding_regulatory_network": _safe_generate("embedding_regulatory_network", generate_embedding_regulatory_network),
    }
    return {k: v for k, v in _raw.items() if v is not None}


def build_examples(generated: dict[str, Path]) -> list[Example]:
    p = ROOT / "drawing_yh"
    return [
        Example("bar-horizontal", "Quantitative", "Bar", "Horizontal bar", p / "bar/horizontal/fig.png", p / "bar/horizontal/main.py", "排序比较、top-N 指标、富集结果横向展示。", "适合标签较长的类别。", ("bar", "ranking")),
        Example("bar-circular", "Quantitative", "Bar", "Circular bar", p / "bar/circle/test.png", p / "bar/circle/main.py", "周期性或环形排列的类别值。", "视觉更强，适合少量类别。", ("bar", "radial")),
        Example("bar-enrichment", "Quantitative", "Bar", "Enrichment bar", p / "bar/enrichment_bar/figure/My_GO_KEGG_combo.png", p / "bar/enrichment_bar/enrichment_bar.py", "GO / KEGG / Reactome 富集结果。", "通常用 -log10(FDR) 或 enrichment score 排序。", ("bar", "enrichment")),
        Example("bar-enrichment-updown", "Quantitative", "Bar", "Up/down enrichment bars", generated.get("enrichment_updown"), p / "bar/enrichment_bar/enrichment_bar.py", "同一套富集结果按方向分上下两栏（如随龄升高 / 降低的代谢物通路），条内标 term 与命中分子。", "输入 up / down 两个表（含 Term、P-value、Genes 列）；横轴 -log10(p)；两栏 x 轴需调用方对齐（ax.set_xlim 同值）；字号 8 pt 由包内常量提供。", ("bar", "enrichment", "up-down", "pathway")),
        Example("bar-waterfall", "Quantitative", "Bar", "Waterfall", p / "bar/waterfall/waterfall.png", p / "bar/waterfall/waterfall.py", "按方向和幅度排序的连续变化。", "适合展示个体、基因或通路的正负变化。", ("bar", "waterfall")),
        Example("bar-grouped-stacked", "Quantitative", "Bar", "Grouped + stacked bar", generated.get("grouped_stack_bar"), p / "bar/__init__.py", "按类别分组（如 POS / NEG）、组内并排两种集合、每种集合再按方向堆叠的计数图。", "full = 实心、robust = 斜纹；柱顶自动标总数与 up/down 拆分，不用手写 text。", ("bar", "stacked", "count")),
        Example("bar-grouped-horizontal", "Quantitative", "Bar", "Grouped horizontal bar", generated.get("grouped_hbar"), p / "bar/__init__.py", "富集 fold、指标对比等横向分组条，可高亮唯一显著项。", "highlight 掩码把显著条改色并加图例；流式注释 q 值写在条尾。", ("bar", "enrichment", "horizontal")),
        Example("box-plot", "Quantitative", "Distribution", "Box plot + sample points", generated.get("box_plot"), p / "box_plot/__init__.py", "组间分布与离散程度，叠加每个观测。", "箱体在中层、散点在下层，箱不被点遮挡；同一函数也支持「一样本一箱」的 profile 布局（xticks_hidden=True）。", ("box", "distribution")),
        Example("hist-distribution", "Quantitative", "Distribution", "Histogram", generated.get("hist_panel"), p / "histogram/__init__.py", "单变量分布（QC CV、检出率、feature 计数等）。", "可选阈值参考线与图内注记；hist_grid 并列多面板共享样式。", ("histogram", "distribution", "qc")),
        Example("violin-plot", "Quantitative", "Distribution", "Violin plot", p / "violin_plot/violin.png", p / "violin_plot/violin_function.py", "连续变量的密度分布。", "比 box plot 更突出分布形状。", ("violin", "distribution")),
        Example("scatter-linear", "Quantitative", "Scatter", "Scatter + linear fit", generated.get("scatter_linear_fit"), OUT / "build_gallery.py", "年龄相关、相关性、回归趋势。", "点表示样本，线表示拟合趋势。", ("scatter", "correlation")),
        Example("scatter-threshold", "Quantitative", "Scatter", "Scatter + threshold highlight", generated.get("threshold_scatter"), p / "scatter/threshold_scatter.py", "效应量 × 重要性（如 log2FC × PLS-DA VIP）、任意双连续分数 + 阈值规则。", "highlight 掩码决定强调点，vlines/hlines 画阈值虚线；y 轴不是 -log10 p 时用它（火山图仍用 volcano 模板）。", ("scatter", "threshold", "effect")),
        Example("bubble-plot", "Quantitative", "Scatter", "Bubble plot", generated.get("bubble_plot"), OUT / "build_gallery.py", "二维类别矩阵 + 第三变量大小。", "颜色和气泡大小可同时编码。", ("bubble", "matrix")),
        Example("bubble-colorbar", "Quantitative", "Scatter", "Bubble + continuous colorbar", generated.get("bubble_colorbar"), p / "bubble/bubble_plot.py", "类别 × 类别的矩阵点图 + 连续色标（如 -log10 p）。", "bubble_plot(colorbar={...}) 在轴下方预留色条带；xtick_rotation=0 支持两行横排列名。", ("bubble", "colorbar", "dot")),
        Example("rank-plot", "Quantitative", "Scatter", "Rank plot", generated.get("rank_plot"), OUT / "build_gallery.py", "候选基因、通路、feature 的排序。", "适合强调 top candidates。", ("rank", "candidate")),
        Example("dot-chart", "Quantitative", "Summary dot", "Dot chart", p / "scatter/dot_chart/output/protein_dotplot/TNF_p0.png", p / "scatter/dot_chart/dot_chart.py", "蛋白/代谢物跨组织或分组点图。", "可用颜色、位置、显著性共同编码。", ("dot", "summary")),
        Example("marker-dotplot", "Single-cell", "Marker expression", "Marker dot plot", generated.get("marker_dotplot"), p / "dotplot.py", "单细胞 marker 表达矩阵。", "颜色=gene-scaled mean(grey-red，默认 scseq 配色)，大小=pct expressed，左侧彩点=cell-type 颜色。", ("single-cell", "marker", "dotplot")),
        Example("diverging-dot-matrix", "Single-cell", "TF activity", "Annotated diverging dot matrix", generated.get("diverging_dot_matrix"), p / "diverging_dot_matrix.py", "年轻/年老、刺激/对照或干预前后的有符号 TF/基因活性差（行×列矩阵）。", "颜色=有符号效应（零中心红高蓝低），点面积=−log10(名义p)（可关），行首色点=独立分类注释；右侧上块是色标、下块是共线点大小键，均用水平左对齐标题；纯合成示例数据。", ("single-cell", "tf", "activity", "dotplot", "matrix", "diverging", "pvalue")),
        Example("feature-plot", "Single-cell", "Embedding", "Embedding feature plot", generated.get("feature_plot"), p / "embedding.py", "基因表达投影到 UMAP/tSNE 的多基因网格。", "共享 grey-red colorbar + 角落 UMAP 箭头轴，按非零百分位裁剪。", ("single-cell", "umap", "feature")),
        Example("compartment-umap", "Single-cell", "Embedding", "Compartment UMAP", generated.get("compartment_umap"), p / "compartment_umap.py", "按 compartment / lineage 分组的 UMAP，每群一个虚线 gap-filled 域轮廓。", "域轮廓按密度膨胀填充、域内标群名（自动防重叠），右侧编号图例带细胞数，图例用 fig.legend 放在坐标区外。", ("single-cell", "umap", "compartment", "domain")),
        Example("dpmp-pathway-link", "Omics", "Enrichment", "Three-stage pathway link", generated.get("dpmp_pathway_link"), p / "hybrid_chart/dpmp_pathway_link/main.py", "把「全量分子按相关系数排序」与「富集通路」连起来：中间色带是枢纽，左侧放大显著项 top-N，右侧是通路富集棒棒糖。", "渐变漏斗用 imshow + clip_path 画四边形，保证收聚方向稳定；label_mode='overlay' 通路名居行中心用白描边压线（原味），'above' 移到行上方完全不压线。", ("hybrid", "pathway", "enrichment", "funnel", "band")),
        Example("enrichment-dotplot", "Omics", "Enrichment", "Enrichment dot plot", generated.get("enrichment_dotplot"), p / "heatmap/enrichment_dotplot.py", "富集结果按亚群展开的气泡点图。", "颜色 = -log10(padj)，大小 = hits，term 按 Jaccard 去重后取 top-N。", ("enrichment", "dotplot", "bubble", "pathway")),
        Example("heatmap-clustermap-annot", "Omics", "Heatmap", "Clustermap + in-cell values", generated.get("clustermap_annot"), p / "heatmap/heatmap_clustered/clustermap_annot.py", "带格内数值标注与行/列色块的聚类热图。", "行聚类 dendrogram + 列色块分组；数值超过阈值自动反白以保可读。", ("heatmap", "clustermap", "annotation", "dendrogram")),
        Example("rescue-arrow-heatmap", "Quantitative", "Comparison", "Rescue arrow heatmap", generated.get("rescue_arrow_heatmap"), p / "heatmap/rescue_arrow.py", "成对编码「随龄变化」与「干预后回落」的紧凑热图。", "每格两个块箭头：一个指随龄方向、一个指 rescue 方向；背景色编码 padj 显著性。", ("rescue", "arrow", "heatmap", "aging")),
        Example("rescue-staircase-heatmap", "Quantitative", "Comparison", "Staircase rescue heatmap", generated.get("rescue_staircase_heatmap"), p / "heatmap/rescue_arrow.py", "阶梯式多 panel rescue 热图（按上/下调分栏）。", "每个 panel 独立排序与配色；右侧附 n 计数；适合基因多、上下文多的场景。", ("rescue", "arrow", "heatmap", "panel")),
        Example("lollipop", "Quantitative", "Ranking", "Lollipop", generated.get("lollipop"), p / "lollipop.py", "带符号效应量的排序棒棒糖图。", "按 |effect| 排序；正负用两色；替代条形图省空间。", ("lollipop", "ranking", "effect")),
        Example("fraction-by-age", "Composition", "Proportion", "Fraction by age", generated.get("fraction_by_age"), p / "proportion_strip.py", "Young / Old 比例比较（箱线 + 逐样本散点）。", "每个类别一组箱线，叠加个体点，避免只看均值掩盖个体差异。", ("composition", "proportion", "boxplot", "strip")),
        Example("tile-heatmap", "Omics", "Heatmap", "Square tile heatmap", generated.get("tile_heatmap"), p / "tile_heatmap.py", "TF / 通路活性方形 tile 热图，可叠显著性星号。", "格子强制正方形（跨图物理尺寸一致）；支持分隔线分组与星号标注。", ("heatmap", "tile", "tf", "square")),
        Example("umap-value-panels", "Single-cell", "Embedding", "UMAP value panels", generated.get("umap_value_panels"), p / "umap_overlay.py", "多 panel UMAP 数值叠加（如 log2FC），右侧带质心编号键。", "共享色标、按分位裁剪极值；质心编号与右侧图例一一对应。", ("single-cell", "umap", "overlay", "log2fc")),
        Example("rescue-go-grid", "Omics", "Enrichment", "Rescue GO grid", generated.get("rescue_go_grid"), p / "rescue_go_grid.py", "多组织 GO 富集分栏列表图：每个组织一块，块内按富集方向分组、逐行一条。", "横条长度 = −log10(padj)；term 名按实测宽度自动换行不截断，其下斜体列基因；组织图标取矢量图标库；各栏共享 x 轴便于跨组织比较。", ("enrichment", "go", "grid", "rescue", "tissue")),
        Example("dumbbell", "Quantitative", "Comparison", "Dumbbell chart", generated.get("dumbbell"), p / "dumbbell.py", "Young vs Old 或处理前后均值比较。", "箭头方向编码升降，适合通讯强度或 pathway score。", ("dumbbell", "comparison")),
        Example("volcano", "Omics", "Differential", "Volcano plot", p / "volcano_plot/Volcano_plot.png", p / "volcano_plot/volcano.py", "差异分析结果，logFC × p-value。", "适合快速筛选显著上/下调。", ("volcano", "DEG")),
        Example("volcano-gene-rails", "Omics", "Differential", "Volcano + gene rails", generated.get("volcano_gene_rails"), p / "volcano_plot/volcano_rails.py", "需要同时展示显著基因名单的差异分析结果。", "两侧按 |effect| 列出 top-N 基因：正方色块颜色编码 |effect|，等长短横线接斜线引线指向数据点；阈值线置顶，列表整体位于阈值线之上。", ("volcano", "DEG", "label")),
        Example("volcano-tissues-shared-x", "Omics", "Differential", "Stacked tissue volcanos · shared x-axis", generated.get("volcano_tissues_shared_x"), p / "volcano_plot/volcano_shared_x.py", "两组织或两队列的差异表达并排比较：上下两排紧凑火山图，共用一条横轴。", "`volcano_tissues_shared_x(panels)` 两排共用同一效应量范围，仅底排画刻度；每排两侧基因名按 |effect|×−log10(FDR) 排布，方块同色虚线引线。默认 3.60×2.40 in、8 pt、无纵轴刻度网格；可调 `label_gap_frac` 让基因名离开方块、`rail_bottom_pad_frac` 让最底行离开 FDR 虚线。", ("volcano", "DEG", "label", "shared-axis", "tissue")),
        Example("gsea-running-es-gallery", "Omics", "Enrichment", "GSEA mini running-ES theme gallery", generated.get("gsea_running_es_gallery"), p / "gsea/running_es_gallery.py", "把多库 GSEA 按非冗余生物学主题归并后，展示少量代表性 running-enrichment 曲线；适合两组织并排、每组织上下调分排的紧凑 manuscript panel。", "`gsea_running_es_gallery(panels, groups)`：输入已算好的 running ES、命中位置、排序统计量、原生 NES 与 FDR q；每个主题一条代表曲线，标题只留主题名。组内方向色（上=暖、下=冷）统一用于曲线、标题带和底部排序色带；两组之间自动在可见留白中央加中性虚线；迷你面板 1.95×1.05 in、全字 8 pt 纯黑常规。可选 `gene_labels=[{'symbol': 'ID3', 'hit_index': 1}, ...]` 将代表基因以细同色引线标到真实命中条码下方并自动预留标注带。代表性词条与去重归并须在分析层先完成并记录，不把数据库做成列。", ("GSEA", "enrichment", "running-score", "pathway", "deduplicated", "compact", "tissue", "up-down", "gene-label", "leading-edge")),
        Example("venn-enrichment-panels", "Omics", "Enrichment", "Bidirectional Venn + enrichment bars", generated.get("venn_enrichment_panels"), p / "venn/venn_enrichment_panels.py", "上下调分带的垂直比例 Venn + 区域连接的富集条：上暖下冷，每侧共用一条 -Log10(nominal P) 轴，适合组织特异/共享基因及代表通路联合展示。", "`venn_enrichment_panels(groups)`：集合 ids 决定真实比例圆面积与交集，display_count 可只改圆内计数；blocks 按 top_only/bottom_only/shared 对应上圆、下圆或交集透镜，p 行由既有 `_single_enrich` 模板绘条（括号内斜体基因、名义 P 着色深浅），无多基因 term 的 shared 可只列基因一行；圆、三角引线与条同色，8 pt 全黑常规。", ("venn", "enrichment", "ORA", "pathway", "shared", "tissue", "up-down", "compact")),
        Example("pca", "QC", "Dimension reduction", "PCA score plot", generated.get("pca_score"), p / "pca/__init__.py", "样本整体结构、批次、分组分离。", "pca_score_plot：散点 + 组内 95% 置信椭圆（卡方分位数，非固定 1.96 SD）；用于 QC 和组间结构展示。", ("PCA", "QC")),
        Example("pca-centroid-guides", "QC", "Dimension reduction", "PCA centroid guides", generated.get("pca_centroid_guides"), p / "pca/__init__.py", "PCA 散点中过各组质心画平行参考线。", "参考线垂直于组质心最大分离轴，用于强调组间沿主分离方向的错位。", ("PCA", "QC", "centroid")),
        Example("pca-iqr-outlier-screen", "QC", "Dimension reduction", "PCA 2xIQR outlier screen", generated.get("pca_iqr_outlier_screen"), p / "pca/__init__.py", "PCA 散点 + 每组 Q1-k*IQR 到 Q3+k*IQR 虚线框；被标记样本画黑叉并就近标注。", "用于 QC 离群筛查（如蛋白质组/代谢组 PCA 2xIQR screen）：框表示组内可接受范围，叉为判为离群的样本。", ("PCA", "QC", "outlier", "IQR")),
        Example("missingness-matrix", "QC", "Missing values", "Missing-value matrix (before/after filtering)", generated.get("missingness_matrix"), p / "heatmap/__init__.py", "过滤前后缺失值矩阵：行=特征（按缺失数排序），列=样本，浅灰=检出、蓝=缺失。", "用于确认特征过滤去掉的是稀疏检出特征，而不是系统性排除某一批样本。", ("QC", "missing", "matrix")),
        Example("da-dot-summary", "Omics", "Enrichment", "DA dot summary", generated.get("da_dot_summary"), p / "scatter/da_dot_summary/da_dot_summary.py", "通路/亚类层面差异汇总：点色 = DA score，点径 = 平均效应量，右侧 = 显著数/检出数。", "用于把大量通路的组间偏移压成一张可读的汇总图（骨髓项目 metabolome_subpathways 同款）。", ("pathway", "DA", "summary")),
        Example("heatmap-clustered", "Omics", "Heatmap", "Clustered heatmap", p / "heatmap/heatmap_clustered/HMM 20241126/heatmap_with_colorbar_cluster.png", p / "heatmap/heatmap_clustered/heapmap_clustered.py", "矩阵聚类、表达模式、样本/基因分组。", "适合 feature 数中等的全局模式。", ("heatmap", "cluster")),
        Example("heatmap-tile", "Omics", "Heatmap", "Tile heatmap", generated.get("heatmap_tile"), p / "heatmap/heatmap_tile_style/heatmap_tile_style.py", "通路 × 细胞类型、组织 × feature 的紧凑矩阵。", "适合报告里快速比较方向。", ("heatmap", "tile")),
        Example("heatmap-row-bars", "Omics", "Heatmap", "Heatmap + per-row bars", generated.get("heatmap_row_bars"), p / "heatmap/row_bars.py", "z-score 热图 + 每行 top 富集条(如各 cell type GO)。", "左侧行彩条 + 列块分隔，右侧横向条标注通路。", ("single-cell", "heatmap", "enrichment")),
        Example("oydeg-enrichment-heatmap", "Omics", "Heatmap", "OY-DEG heatmap + enrichment", generated.get("oydeg_enrichment_heatmap"), p / "heatmap/oydeg_enrichment.py", "Old vs Young DEG log2FC 热图 + 动态 gene labels + Up/Down 富集块。", "输入为已整理矩阵、block、label genes 和 enrichment blocks；DEG/enrichment 计算留在分析流程。", ("single-cell", "DEG", "enrichment")),
        Example("dose-heatmap", "Curves", "Dose response", "Dose-response heatmap", p / "dose_response/heatmap_with_colorbar.png", p / "dose_response/heatmap_with_colorbar.py", "药物浓度 × 组合条件矩阵。", "适合筛选敏感窗口。", ("dose-response", "heatmap")),
        Example("pie", "Composition", "Pie / Donut", "Pie chart", p / "pie_chart/pie/pie.png", p / "pie_chart/pie/main.py", "少量类别的组成比例。", "类别过多时优先换 bar plot。", ("pie", "composition")),
        Example("donut", "Composition", "Pie / Donut", "Donut chart", p / "pie_chart/donut/donut.png", p / "pie_chart/donut/main.py", "组成比例 + 中心注释。", "比普通 pie 更适合放总数或标签。", ("donut", "composition")),
        Example("explode-pie", "Composition", "Pie / Donut", "Exploded pie", p / "pie_chart/explode/explode.png", p / "pie_chart/explode/main.py", "强调某一个组成部分。", "只适合非常明确的 highlight。", ("pie", "highlight")),
        Example("zoom-pie", "Composition", "Pie / Donut", "Zoom pie", p / "pie_chart/zoom_pie/zoom_pie.png", p / "pie_chart/zoom_pie/main.py", "大类 + 小类局部放大。", "适合比例悬殊但又要展示小类。", ("pie", "zoom")),
        Example("venn", "Composition", "Set overlap", "Venn diagram", generated.get("venn_diagram"), p / "venn/venn_plot.py", "2-3 个集合交集。", "集合大小悬殊时可用 equal/log 模式。", ("venn", "set")),
        Example("dose-curve", "Curves", "Dose / enzyme", "Dose-response curve", p / "dose_response/fig.png", p / "dose_response/main.py", "药物浓度-效应曲线。", "适合 IC50/viability 展示。", ("curve", "dose-response")),
        Example("michaelis-menten", "Curves", "Dose / enzyme", "Michaelis-Menten curve", p / "michaelis_menten/fig.png", p / "michaelis_menten/MM_curve.py", "酶动力学 Vmax/Km 曲线。", "适合反应速率拟合。", ("curve", "enzyme")),
        Example("chord", "Network", "Flow / relation", "Chord diagram", generated.get("chord_diagram"), p / "chord/main.py", "有向加权网络，如细胞通讯 sender → receiver。", "ribbon 宽度表示权重，颜色跟 sender 对齐。", ("network", "chord")),
        Example("lr-chord-panel", "Network", "Flow / relation", "LR chord panel", generated.get("lr_chord_panel"), p / "chord/main.py", "配体-受体弦图的横向多面板比较。", "共享 legend、可选 rescue 灰边、边编号和方向色，适合 aging / intervention 对照。", ("network", "chord", "ligand-receptor", "panel")),
        Example("rim-annotated-directional-chord", "Network", "Flow / relation", "Rim-annotated directional chord", OUT / "generated" / "rim_annotated_directional_chord.png", p / "chord/rim_annotated.py", "固定 7 pt 标签的极紧凑单向通讯面板：仅画入选事件，ribbon 颜色区分上调／下调方向，配体／受体写在对应细胞类型弧外。", "`rim_annotated_directional_chord(matrix, names, colors, edge_direction_colors=..., rim_labels=...)`：每事件独立权重与方向色；外环每细胞类型一段实线弧，起止角度与 RGB 精确继承内环；内置交错文字框审计、外环颜色/角度校验和文字净距。图为视网膜–脉络膜 CellChat 项目的批准版式示例。", ("network", "chord", "ligand-receptor", "directional", "segmented-ring", "radial-labels", "compact")),
        Example("hub-spoke", "Network", "Flow / relation", "Hub-spoke network", generated.get("hub_spoke"), p / "network/hub_spoke.py", "中心 TF / ligand 与 target/cell type 的辐射网络。", "适合展示一个核心节点的调控范围。", ("network", "TF")),
        Example("pie-enrichment-network", "Omics", "Enrichment network", "Pie-node enrichment network", generated.get("pie_enrichment_network"), p / "network/pie_enrichment_network.py", "方向成对的功能富集图谱：节点为统一功能概念，饼=细胞类型贡献，大小=唯一基因数，边=共享基因。", "`pie_enrichment_network(panels, palette=..., cell_type_order=...)`：紧凑双面板、功能叶高亮与斜体基因卡；节点用面积编码基因数，右侧为外置细胞类型与真实尺度圆圈图例。", ("network", "enrichment", "pathway", "pie", "single-cell", "cell-type", "compact")),
        Example("embedding-regulatory-network", "Single-cell", "Embedding network", "Embedding + directed regulatory network overlay", generated.get("embedding_regulatory_network"), p / "network/embedding_regulatory_network.py", "单细胞 UMAP/嵌入图上叠加两组有向关系：上排激活箭头（TAP 式），下排抑制平头线（TRS 式，仅跨状态）；每列一个源状态、固定编号节点、底部编号键。", "`embedding_regulatory_network(coords, labels, nodes=..., activation_edges=..., repression_edges=...)`：淡灰全细胞底图 + 源状态色云；箭头/平头线颜色随源节点，线宽与箭头随权重；2×4 宽版 8 pt、全部文字纯黑常规（节点内白色编号除外）。示例为自包含合成坐标与演示边权，仅供版式预览；真实图由上游传入推断好的边表与节点坐标。", ("single-cell", "umap", "embedding", "network", "regulatory", "tap", "trs", "directed", "activation", "repression", "facet")),
        Example("tissue-icons", "Utility", "Assets", "Tissue / species icons", p / "icon/lib/brain.png", p / "icon/generate_missing_icons.py", "报告和组合图里的组织/物种图标。", "用于 legend、schematic 或 atlas overview。", ("icon", "utility")),
        Example("flat-cell-schematic", "Utility", "Assets", "Flat cell schematic", p / "cell_schematic/templates/flat_eukaryotic_cell_preview.png", p / "cell_schematic/__init__.py", "亚细胞定位、细胞器分布和蛋白定位总览。", "可编辑 SVG + placement 列表；可控制细胞器数量、位置、大小和旋转，并附锚点与素材许可。", ("cell", "organelle", "localization", "schematic")),
    ]


def materialize_gallery_images(examples: list[Example]) -> list[Example]:
    """Copy example images that live outside the gallery into gallery assets.

    历史示例的静态资源可能不在 checkout（如 bar/horizontal/fig.png 等 16 张），
    缺图条目**逐条跳过**并打印，不让整份 gallery 无法重建（2026-12-10 修）。
    """
    if IMAGE_ASSETS.exists():
        shutil.rmtree(IMAGE_ASSETS)
    IMAGE_ASSETS.mkdir(parents=True, exist_ok=True)

    out_root = OUT.resolve()
    materialized: list[Example] = []
    missing: list[str] = []
    for ex in examples:
        image = ex.image.resolve()
        if image.is_relative_to(out_root):
            materialized.append(ex)
            continue
        if not image.exists():
            missing.append(ex.slug)
            continue
        dest = IMAGE_ASSETS / f"{ex.slug}{image.suffix.lower()}"
        shutil.copy2(image, dest)
        materialized.append(replace(ex, image=dest))
    if missing:
        print(f"[gallery] skip {len(missing)} example(s) with missing static image: "
              f"{', '.join(missing)}")
    return materialized


def _categories(examples: list[Example]) -> list[str]:
    categories: list[str] = []
    for ex in examples:
        if ex.category not in categories:
            categories.append(ex.category)
    return categories


def _sub_categories(examples: list[Example]) -> dict[str, list[str]]:
    sub_categories: dict[str, list[str]] = {}
    for ex in examples:
        sub_categories.setdefault(ex.category, [])
        if ex.sub_category not in sub_categories[ex.category]:
            sub_categories[ex.category].append(ex.sub_category)
    return sub_categories


def _page_slug(category: str, sub_category: str | None = None) -> str:
    if sub_category is None:
        return _anchor("top", category).removeprefix("top-")
    return _anchor("sub", f"{category}-{sub_category}").removeprefix("sub-")


def _page_href(slug: str) -> str:
    return f"{slug}.html"


def _image_href(path: Path, *, from_pages: bool = True) -> str:
    rel = Path(os.path.relpath(path.resolve(), OUT.resolve())).as_posix()
    if from_pages:
        rel = f"../{rel}"
    return quote(rel, safe="/:#?&=%")


def _source_href(path: Path, *, from_pages: bool = True) -> str:
    return f"{REPO_BLOB_BASE}/{quote(_root_rel(path), safe='/')}"


def _super_switch(categories: list[str], current: str) -> str:
    out = ['<div class="super-switch"><span class="super-label">图类</span>']
    out.append(f'<a class="super-btn{" current" if current == "index" else ""}" href="index.html">Overview</a>')
    for cat in categories:
        slug = _page_slug(cat)
        cls = " current" if cat == current else ""
        out.append(f'<a class="super-btn{cls}" href="{_page_href(slug)}">{html.escape(cat)}</a>')
    out.append("</div>")
    return "".join(out)


def _top_nav(categories: list[str], current: str) -> str:
    items = [(_page_slug(cat), cat, _page_href(_page_slug(cat))) for cat in categories]
    return report.build_nav(items, current=_page_slug(current), label=None)


def _sidebar(
    examples: list[Example],
    current: str,
    current_sub: str | None = None,
    *,
    overview: bool = False,
) -> str:
    items: list[tuple] = [("index", "Overview", "index.html")]
    sub_categories = _sub_categories(examples)
    categories = _categories(examples)
    if overview:
        for cat in categories:
            items.append(("section", cat))
            items.append((_page_slug(cat), f"{cat} overview", _page_href(_page_slug(cat))))
            for sub in sub_categories[cat]:
                items.append((_page_slug(cat, sub), sub, _page_href(_page_slug(cat, sub))))
        return report.build_sidebar(items, current="index")

    items.append(("section", current))
    items.append((_page_slug(current), f"{current} overview", _page_href(_page_slug(current))))
    for sub in sub_categories[current]:
        items.append((_page_slug(current, sub), sub, _page_href(_page_slug(current, sub))))
        if current_sub == sub:
            for ex in examples:
                if ex.category == current and ex.sub_category == sub:
                    items.append((f"{ex.slug}", f"  {ex.title}", f"#{ex.slug}"))
    current_slug = _page_slug(current, current_sub) if current_sub else _page_slug(current)
    return report.build_sidebar(items, current=current_slug)


def _gallery_extra_css() -> str:
    return """
<style>
.super-switch {
  display: flex; gap: 8px; justify-content: center; align-items: center;
  margin: 0 0 14px 0; padding: 8px 10px;
  background: var(--bg-elev); border: 1px solid var(--border); border-radius: 12px;
  flex-wrap: wrap;
}
.super-switch .super-label {
  color: var(--muted); font-size: .78em; font-weight: 600;
  letter-spacing: .08em; margin-right: 6px; text-transform: uppercase;
}
.super-switch a.super-btn {
  padding: 6px 18px; border-radius: 999px; color: var(--fg); font-weight: 600;
  font-size: .95em; border: 1px solid var(--border); background: var(--bg-soft);
}
.super-switch a.super-btn:hover { background: var(--bg); color: var(--link-hover); text-decoration: none; }
.super-switch a.super-btn.current { background: var(--accent); color: #0d1117; border-color: var(--accent-strong); }
.gallery-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
  gap: 18px; margin: 1.2em 0 2em;
}
.gallery-search {
  display: grid; grid-template-columns: auto minmax(0, 1fr) auto;
  gap: 10px; align-items: center; margin: 1em 0 1.2em; padding: 10px 12px;
  border: 1px solid var(--border); border-radius: 8px; background: var(--bg-elev);
}
.gallery-search label {
  color: var(--muted); font-size: .86em; font-weight: 700; letter-spacing: .04em;
  text-transform: uppercase;
}
.gallery-search input {
  min-width: 0; width: 100%; box-sizing: border-box; padding: 8px 10px;
  border: 1px solid var(--border); border-radius: 6px;
  color: var(--fg); background: var(--bg-soft);
}
.gallery-search input:focus {
  outline: 2px solid var(--accent); outline-offset: 1px; border-color: var(--accent-strong);
}
.gallery-search-count { color: var(--muted); font-size: .86em; white-space: nowrap; }
.tag-filter {
  grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 6px;
  margin-top: 6px; padding-top: 8px; border-top: 1px dashed var(--border);
}
.tag-chip {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 999px; cursor: pointer;
  font-size: .82em; font-family: inherit; line-height: 1.5;
  color: var(--fg); background: var(--bg-soft);
  border: 1px solid var(--border);
  transition: background .12s ease, border-color .12s ease, transform .08s ease;
}
.tag-chip:hover { background: var(--bg); border-color: var(--accent-strong); }
.tag-chip:active { transform: scale(.97); }
.tag-chip .tag-n { color: var(--muted); font-size: .88em; }
.tag-chip.active {
  background: var(--accent); color: #0d1117; border-color: var(--accent-strong); font-weight: 600;
}
.tag-chip.active .tag-n { color: #0d1117; opacity: .7; }
.tag-clear { font-weight: 600; }
.tag-chip.tag-empty { opacity: .38; cursor: default; }
.tag-more { display: inline-flex; }
.tag-more > summary {
  cursor: pointer; list-style: none; padding: 4px 10px; border-radius: 999px;
  font-size: .82em; color: var(--muted); border: 1px dashed var(--border);
  background: transparent; white-space: nowrap;
}
.tag-more > summary::-webkit-details-marker { display: none; }
.tag-more > summary:hover { color: var(--fg); border-color: var(--accent-strong); }
.tag-more[open] > summary { color: var(--fg); border-style: solid; }
.tag-more[open] { display: contents; }
.tag-more:not([open]) .tag-filter-inner { display: none; }
.tag-more[open] .tag-filter-inner {
  display: flex; flex-wrap: wrap; gap: 6px; flex-basis: 100%; margin-top: 6px;
}
.gallery-topbar { display: flex; justify-content: flex-start; margin: 0 0 10px; }
.ghost-btn {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 999px; font-size: .88em; font-weight: 600;
  color: var(--fg); background: var(--bg-elev); border: 1px solid var(--border);
}
.ghost-btn:hover { border-color: var(--accent-strong); color: var(--link-hover); text-decoration: none; }
.gallery-zoom { cursor: zoom-in; display: block; }
/* 灯箱 */
.lightbox {
  /* z-index 必须高于基础模板自带的 .img-lightbox(99999)，否则关闭按钮被压在下面 */
  position: fixed; inset: 0; z-index: 100010; display: flex;
  align-items: center; justify-content: center;
  background: rgba(0, 0, 0, .82); backdrop-filter: blur(2px);
  padding: 32px;
}
.lightbox[hidden] { display: none !important; }
.lightbox img {
  pointer-events: none;
  max-width: min(94vw, 1600px); max-height: 88vh; width: auto; height: auto;
  object-fit: contain; border: 0; border-radius: 6px; background: #fff;
  box-shadow: 0 12px 40px rgba(0, 0, 0, .55);
}
.lightbox-close {
  position: absolute; top: 16px; right: 20px; z-index: 4;
  display: inline-flex; align-items: center; gap: 8px;
  padding: 9px 18px; border-radius: 999px;
  font-size: 15px; line-height: 1; font-weight: 600; cursor: pointer;
  color: #111; background: #fff;
  border: 1px solid rgba(255, 255, 255, .85);
  box-shadow: 0 4px 16px rgba(0, 0, 0, .5);
}
.lightbox-close:hover { background: #eaeaea; }
.lightbox-close .x { font-size: 17px; line-height: 1; }
.lightbox-caption {
  position: absolute; bottom: 16px; left: 0; right: 0; text-align: center;
  z-index: 3; pointer-events: none;
  color: #e8e8e8; font-size: .9em; padding: 0 16px;
}
.lightbox-open { overflow: hidden; }
.gallery-hero { margin: 4px 0 18px; }
.gallery-hero h1 { margin: 0 0 6px; font-size: 1.45em; }
.gallery-hero p { margin: 0; color: var(--muted); font-size: .92em; }
.gallery-card { transition: border-color .12s ease, transform .12s ease; }
.gallery-card:hover { border-color: var(--accent-strong); transform: translateY(-2px); }
.gallery-empty {
  margin: 1em 0 2em; padding: 18px; text-align: center;
  color: var(--muted); border: 1px dashed var(--border); border-radius: 8px;
  background: var(--bg-soft);
}
.gallery-card[hidden], .gallery-empty[hidden] { display: none !important; }
.gallery-card {
  border: 1px solid var(--border); border-radius: 8px; background: var(--bg-soft);
  overflow: hidden;
}
.gallery-card figure { margin: 0; }
.gallery-card img {
  height: 230px; width: 100%; object-fit: contain; margin: 0;
  border: 0; border-bottom: 1px solid var(--border); border-radius: 0;
}
.gallery-card .body { padding: 12px 14px 14px; }
.gallery-card h3 { margin: 0 0 8px; }
.gallery-card p { margin: .45em 0; }
.gallery-meta {
  color: var(--muted); font-size: .86em; word-break: break-all;
}
.gallery-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.gallery-tags span {
  border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px;
  color: var(--accent-strong); background: var(--bg-elev); font-size: .82em;
}
.gallery-links { display: flex; gap: 14px; margin-top: 10px; font-weight: 600; }
@media (max-width: 640px) {
  .gallery-search { grid-template-columns: 1fr; }
  .gallery-search-count { white-space: normal; }
}
</style>
"""


def _header(examples: list[Example], current: str, current_sub: str | None = None,
            *, overview: bool = False) -> str:
    """标签制单页：不再输出分类侧栏与分类 tab（2026-12-10 用户令）。

    分类信息保留在每张卡片的标签里，导航完全交给顶部 tag 筛选 + 搜索。
    """
    # 标题与提示都交给 markdown 正文；此处只放返回主站的常驻入口
    topbar = ('<div class="gallery-topbar">'
              '<a class="ghost-btn" href="/">\u2190 \u8fd4\u56de\u4e3b\u7ad9</a>'
              '</div>')
    return (_gallery_extra_css() + "\n" + topbar
            + '\n<main class="report-main">')


def _example_card(ex: Example) -> str:
    img_url = _image_href(ex.image)
    source_url = _source_href(ex.source)
    source_label = html.escape(_root_rel(ex.source)).replace("_", "&#95;")
    tags = " ".join(f"<span>{html.escape(tag)}</span>" for tag in ex.tags)
    search_text = " ".join(
        [
            ex.slug,
            ex.title,
            ex.category,
            ex.sub_category,
            ex.use_case,
            ex.note,
            _root_rel(ex.source),
            *ex.tags,
        ]
    )
    return f"""
<article class="gallery-card" id="{html.escape(ex.slug)}" data-tags="{"|".join(html.escape(t) for t in ex.tags)}" data-search="{html.escape(search_text, quote=True)}">
<figure>
<a href="{img_url}" class="gallery-zoom" data-lightbox="{img_url}" data-caption="{html.escape(ex.title)}" aria-label="放大查看 {html.escape(ex.title)}"><img src="{img_url}" alt="{html.escape(ex.title)}"></a>
</figure>
<div class="body">
<h3>{html.escape(ex.title)}</h3>
<p>{html.escape(ex.use_case)}</p>
<p><em>{html.escape(ex.note)}</em></p>
<div class="gallery-meta">{html.escape(ex.category)} / {html.escape(ex.sub_category)} · {source_label}</div>
<div class="gallery-tags">{tags}</div>
<div class="gallery-links"><a href="{source_url}" target="_blank" rel="noopener" title="在新标签页打开 GitHub 源码">源码/示例 &#8599;</a></div>
</div>
</article>
"""


def _gallery_search(total: int, examples: list[Example] | None = None) -> str:
    """搜索框 + 标签筛选条（标签制，分类只作为可选标签之一）。"""
    chips = ""
    if examples:
        from collections import Counter

        cnt: Counter[str] = Counter()
        for ex in examples:
            for t in ex.tags:
                cnt[t] += 1
        ordered = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        def _chip(tag: str, n: int) -> str:
            safe = html.escape(tag)
            return (f'<button type="button" class="tag-chip" data-tag="{safe}" '
                    f'aria-pressed="false">{safe}'
                    f'<span class="tag-n">{n}</span></button>')

        # 高频标签常驻；只出现 1 次的收进「更多」，避免 60+ chip 铺满屏
        hot = [(t, n) for t, n in ordered if n >= 2]
        cold = [(t, n) for t, n in ordered if n < 2]
        parts = [_chip(t, n) for t, n in hot]
        more = ""
        if cold:
            more = ('<details class="tag-more"><summary>More tags '
                    f'({len(cold)})</summary><div class="tag-filter-inner">'
                    + "".join(_chip(t, n) for t, n in cold)
                    + "</div></details>")
        chips = ('<div class="tag-filter" role="group" aria-label="Filter by tag">'
                 '<button type="button" class="tag-chip tag-clear" data-tag-clear>'
                 'All</button>' + "".join(parts) + more + "</div>")
    return f"""
<div class="gallery-search" role="search" data-gallery-search>
<label>Search</label>
<input type="search" placeholder="Title, tag, text" autocomplete="off" aria-label="Search examples">
<div class="gallery-search-count" data-gallery-count>{total} examples</div>
{chips}
</div>
"""


def _gallery_empty_state() -> str:
    return '<p class="gallery-empty" data-gallery-empty hidden>No results</p>'


def _gallery_lightbox_html() -> str:
    """页内灯箱：关闭按钮 + ESC + 点背景关闭（解决「点图后无法返回」）。"""
    return """
<div class="lightbox" id="gallery-lightbox" hidden role="dialog" aria-modal="true" aria-label="Image preview">
  <button type="button" class="lightbox-close" data-lightbox-close aria-label="关闭图片预览"><span class="x" aria-hidden="true">&times;</span>关闭</button>
  <img alt="" data-lightbox-img>
  <div class="lightbox-caption" data-lightbox-caption></div>
</div>
<script>
document.addEventListener('DOMContentLoaded', function () {
  var box = document.getElementById('gallery-lightbox');
  if (!box) return;
  var img = box.querySelector('[data-lightbox-img]');
  var cap = box.querySelector('[data-lightbox-caption]');
  function open(src, caption) {
    // 基础模板的 document 级 IMG 监听会额外造一个无关闭按钮的 .img-lightbox(99999)，
    // 若已存在先清掉，避免它盖在本灯箱上面。
    document.querySelectorAll('.img-lightbox').forEach(function (m) { m.remove(); });
    img.src = src;
    img.alt = caption || '';
    if (cap) cap.textContent = caption || '';
    box.hidden = false;
    document.body.classList.add('lightbox-open');
  }
  function close() {
    box.hidden = true;
    img.removeAttribute('src');
    document.body.classList.remove('lightbox-open');
  }
  document.querySelectorAll('[data-lightbox]').forEach(function (a) {
    a.addEventListener('click', function (ev) {
      ev.preventDefault();
      // 掐断基础模板的 document 级 click（否则它再造一个无关闭按钮的 .img-lightbox 盖住本灯箱）
      ev.stopPropagation();
      open(a.getAttribute('data-lightbox'), a.getAttribute('data-caption'));
    });
  });
  box.addEventListener('click', function (ev) {
    // 灯箱内的点击（含点图）不再冒泡到 document，避免触发基础模板的放大遮罩
    ev.stopPropagation();
    if (ev.target === box || ev.target.closest('[data-lightbox-close]')) close();
  });
  document.addEventListener('keydown', function (ev) {
    if (ev.key === 'Escape' && !box.hidden) close();
  });
});
</script>
"""


def _gallery_search_script() -> str:
    """搜索 + 标签筛选。标签为 AND 逻辑，与搜索关键词叠加。"""
    return """
<script>
document.addEventListener('DOMContentLoaded', function () {
  document.querySelectorAll('[data-gallery-search]').forEach(function (box) {
    var input = box.querySelector('input[type="search"]');
    var main = box.closest('main') || document;
    var cards = Array.prototype.slice.call(main.querySelectorAll('.gallery-card'));
    var empty = main.querySelector('[data-gallery-empty]');
    var count = box.querySelector('[data-gallery-count]');
    var chips = Array.prototype.slice.call(box.querySelectorAll('.tag-chip[data-tag]'));
    var clearBtn = box.querySelector('[data-tag-clear]');
    var active = [];

    function normalize(value) {
      return (value || '').toLowerCase().trim();
    }
    function cardTags(card) {
      var raw = card.getAttribute('data-tags') || '';
      return raw ? raw.split('|') : [];
    }
    function applyFilter() {
      var query = normalize(input.value);
      var shown = 0;
      cards.forEach(function (card) {
        var text = normalize(card.getAttribute('data-search') || card.textContent);
        var byText = !query || text.indexOf(query) !== -1;
        var tags = cardTags(card);
        var byTag = active.every(function (t) { return tags.indexOf(t) !== -1; });
        var matched = byText && byTag;
        card.hidden = !matched;
        if (matched) shown += 1;
      });
      if (empty) empty.hidden = shown !== 0;
      var suffix = (query || active.length) ? shown + ' / ' + cards.length + ' examples'
                                            : cards.length + ' examples';
      if (count) count.textContent = suffix;

      chips.forEach(function (chip) {
        var on = active.indexOf(chip.getAttribute('data-tag')) !== -1;
        chip.classList.toggle('active', on);
        chip.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      if (clearBtn) clearBtn.classList.toggle('active', active.length === 0);
      updateChipCounts(query);
    }

    // 标签数字改为动态：显示「在当前搜索/已选条件下点它还能看到几张」
    function updateChipCounts(query) {
      chips.forEach(function (chip) {
        var tag = chip.getAttribute('data-tag');
        var selected = active.indexOf(tag) !== -1;
        var others = active.filter(function (t) { return t !== tag; });
        var n = 0;
        cards.forEach(function (card) {
          var tags = cardTags(card);
          if (tags.indexOf(tag) === -1) return;
          var text = normalize(card.getAttribute('data-search') || card.textContent);
          if (query && text.indexOf(query) === -1) return;
          if (!others.every(function (t) { return tags.indexOf(t) !== -1; })) return;
          n += 1;
        });
        var badge = chip.querySelector('.tag-n');
        if (badge) badge.textContent = n;
        chip.classList.toggle('tag-empty', n === 0 && !selected);
      });
    }

    chips.forEach(function (chip) {
      chip.addEventListener('click', function () {
        var tag = chip.getAttribute('data-tag');
        var i = active.indexOf(tag);
        if (i === -1) { active.push(tag); } else { active.splice(i, 1); }
        applyFilter();
      });
    });
    if (clearBtn) {
      clearBtn.addEventListener('click', function () { active = []; applyFilter(); });
    }
    input.addEventListener('input', applyFilter);
    input.addEventListener('search', applyFilter);
    applyFilter();
  });
});
</script>
"""


def _render_report_page(md: str, out_html: Path, title: str, header_html: str) -> None:
    report.render(
        md,
        out_html=out_html,
        css=report.css_path("dark"),
        toc=False,
        title=title,
        favicon_emoji="🎨",
        header_html=header_html,
        footer_html="</main>" + _gallery_lightbox_html() + _gallery_search_script(),
        extra_args=["--resource-path", str(OUT)],
    )


def render_report_site(examples: list[Example]) -> None:
    if PAGES.exists():
        shutil.rmtree(PAGES)
    PAGES.mkdir(parents=True, exist_ok=True)
    categories = _categories(examples)
    sub_categories = _sub_categories(examples)

    # ---- 单页 + 标签制（2026-12-10 用户令：不按分类，用 tag 管理）----
    from collections import Counter

    tag_counter: Counter[str] = Counter()
    for ex in examples:
        for t in ex.tags:
            tag_counter[t] += 1
    tag_total = len(tag_counter)

    lines = [
        "# drawing-yh 图型示例库",
        "",
        "点标签筛选（多选为交集），或搜索标题 / 标签 / 正文；点图看原图，点源码路径看示例代码。",
        "",
        f"{len(examples)} 个示例图型，{tag_total} 个标签。",
        "",
        _gallery_search(len(examples), examples),
        '<div class="gallery-grid">',
    ]
    lines += [_example_card(ex) for ex in examples]
    lines += ["</div>", _gallery_empty_state()]
    _render_report_page(
        "\n".join(lines) + "\n",
        PAGES / "index.html",
        "drawing-yh 图型示例库",
        _header(examples, "", overview=True),
    )

    legacy_routes = {"": "pages/index.html"}
    # 旧的分类/子类页统一重定向到单页（保留旧链接不 404）
    for cat in _categories(examples):
        legacy_routes[_page_slug(cat)] = "pages/index.html"
        legacy_routes[cat] = "pages/index.html"
    for cat in _categories(examples):
        for sub in _sub_categories(examples)[cat]:
            legacy_routes[_page_slug(cat, sub)] = "pages/index.html"
            legacy_routes[sub] = "pages/index.html"
    _redundant_legacy = {
        "top-quantitative": "pages/quantitative.html",
        "Quantitative": "pages/quantitative.html",
        "Bar": "pages/quantitative-bar.html",
        "Distribution": "pages/quantitative-distribution.html",
        "Scatter": "pages/quantitative-scatter.html",
        "Omics": "pages/omics.html",
        "Heatmap": "pages/omics-heatmap.html",
        "Composition": "pages/composition.html",
        "Curve": "pages/curves.html",
        "Curves": "pages/curves.html",
        "Network": "pages/network.html",
        "Utility": "pages/utility.html",
    }
    for cat in categories:
        legacy_routes[_anchor("top", cat)] = f"pages/{_page_href(_page_slug(cat))}"
        for sub in sub_categories[cat]:
            legacy_routes[_anchor("sub", f"{cat}-{sub}")] = f"pages/{_page_href(_page_slug(cat, sub))}"
    for ex in examples:
        legacy_routes[ex.slug] = f"pages/{_page_href(_page_slug(ex.category, ex.sub_category))}#{ex.slug}"

    routes_json = json.dumps(legacy_routes, ensure_ascii=False)
    (OUT / "index.html").write_text(
        f"""<!doctype html>
<meta charset="utf-8">
<title>redirect</title>
<script>
const routes = {routes_json};
const key = decodeURIComponent(location.hash.replace(/^#/, ""));
location.replace(routes[key] || routes[""]);
</script>
<p>Redirect to <a href="pages/index.html">report</a>.</p>
""",
        encoding="utf-8",
    )


def _coverage_gate() -> None:
    """构建末尾跑一次覆盖率检查：模板库有、网页没登记 -> 醒目告警。

    只警告不抛错（构建产物仍可用）；提交时由 pre-commit 硬拦截。
    见 example_gallery/check_coverage.py。
    """
    import subprocess
    import sys as _sys

    checker = Path(__file__).resolve().parent / "check_coverage.py"
    if not checker.exists():
        return
    try:
        rc = subprocess.call([_sys.executable, str(checker), "--quiet"])
    except Exception as exc:  # noqa: BLE001
        print(f"[coverage] 检查未能运行: {exc}")
        return
    if rc != 0:
        print("\n[coverage] ⚠ 有模板还没进示例网页 —— 跑 "
              "`python example_gallery/check_coverage.py` 看清单；"
              "提交会被 pre-commit 拦下。\n")


def main() -> None:
    generated = generate_all()
    examples = build_examples(generated)
    _before = len(examples)
    examples = [e for e in examples if e.image is not None]
    if len(examples) != _before:
        print(f"[gallery] drop {_before - len(examples)} example(s) whose image failed to generate")
    missing = [ex for ex in examples if not ex.image.exists()]
    if missing:
        # 历史静态资源可能不在 checkout —— 逐条跳过而不是整份中断（2026-12-10 修）
        print(f"[gallery] skip {len(missing)} example(s) with missing image: "
              f"{', '.join(ex.slug for ex in missing)}")
        examples = [ex for ex in examples if ex.image.exists()]
    examples = materialize_gallery_images(examples)
    render_report_site(examples)
    manifest = pd.DataFrame(
        [
            {
                "slug": ex.slug,
                "category": ex.category,
                "sub_category": ex.sub_category,
                "title": ex.title,
                "image": _root_rel(ex.image),
                "source": _root_rel(ex.source),
                "use_case": ex.use_case,
                "note": ex.note,
                "tags": ",".join(ex.tags),
            }
            for ex in examples
        ]
    )
    manifest.to_csv(OUT / "gallery_manifest.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT / 'index.html'}")
    print(f"Wrote {OUT / 'gallery_manifest.csv'}")
    print(f"Examples: {len(examples)}")
    _coverage_gate()


if __name__ == "__main__":
    main()
