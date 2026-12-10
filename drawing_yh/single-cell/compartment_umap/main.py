"""Compartment / lineage UMAP — 虚线 gap-filled 域 + 域内标签 + 右侧编号图例。

模板：drawing_yh.compartment_umap.compartment_umap
（内部组合 embedding_domain.draw_gapfilled_embedding_domains + embedding.add_embedding_axes）

来源：视网膜报告「Retina-choroid biological compartments (7)」那张图的定型写法。
"""
import numpy as np

import drawing_yh  # noqa: F401  → Arial 8 pt
from drawing_yh import save_fig
from drawing_yh.compartment_umap import compartment_umap

COMPS = ["Neuron", "Glia", "Ciliary epithelium", "Vascular-stromal",
         "Melanocyte", "RPE", "Immune"]
COLORS = {"Neuron": "#1e8dab", "Glia": "#b6f77c", "Ciliary epithelium": "#2a9d8f",
          "Vascular-stromal": "#f77c87", "Melanocyte": "#a07cf7",
          "RPE": "#7cf7a0", "Immune": "#f77cd0"}

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    centers = [(0.0, 0.0), (2.6, 2.4), (4.0, 1.6), (2.2, -1.2),
               (3.6, -1.9), (0.4, 2.2), (1.4, -2.2)]
    coords, labels = [], []
    for comp, (x, y) in zip(COMPS, centers):
        n = int(rng.integers(180, 420))
        coords.append(rng.normal([x, y], 0.42, size=(n, 2)))
        labels += [comp] * n

    fig, ax, info = compartment_umap(
        np.vstack(coords), labels,
        order=COMPS, colors=COLORS,
        figsize=(6.4, 4.0),
        title="Biological compartments",
        label_offsets={"Immune": (0.0, 0.15)},
    )
    save_fig(fig, "compartment_umap.png")