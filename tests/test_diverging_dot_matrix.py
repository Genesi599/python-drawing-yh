"""Contract tests for drawing_yh.diverging_dot_matrix (approved Retina TF layout)."""
from __future__ import annotations

import math
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drawing_yh import diverging_dot_matrix


def _toy(n_rows=21, n_cols=6):
    rows = [f"CT{i:02d}" for i in range(n_rows)]
    cols = [f"TF{j:02d}" for j in range(n_cols)]
    recs = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            effect = (-1 if j >= n_cols - 2 else 1) * (0.08 + 0.04 * ((i + j) % 9))
            p = 10 ** (-min(4.0, 0.15 + 0.17 * ((i * 3 + j * 2) % 21)))
            recs.append((r, c, effect, p))
    return pd.DataFrame(recs, columns=["row", "column", "effect", "p"])


class DivergingDotMatrixTests(unittest.TestCase):
    def test_pvalue_area_colour_and_row_chips(self):
        df = _toy()
        rows = list(dict.fromkeys(df["row"]))
        cols = list(dict.fromkeys(df["column"]))
        palette = {r: "#7cecf7" if i % 2 else "#f77cbb" for i, r in enumerate(rows)}
        fig, ax, plotted = diverging_dot_matrix(
            df, row_col="row", col_col="column", value_col="effect", p_col="p",
            row_order=rows, col_order=cols, title="Toy activity", vlim=0.8,
            colorbar_title="Δ activity\n(Stim − Ctrl)", colorbar_ticks=[-0.8, -0.4, 0, 0.4, 0.8],
            row_colors=palette, divider_after=4, size_score_limits=(0, 4),
            size_area_limits=(12, 97),
        )
        try:
            self.assertEqual(len(plotted), 21 * 6)
            self.assertEqual(set(plotted.columns),
                             {"x_index", "y_index", "row", "column", "effect", "pvalue",
                              "neglog10_p", "marker_area_pt2", "color_hex"})
            np.testing.assert_allclose(plotted["neglog10_p"], -np.log10(plotted["pvalue"]))
            np.testing.assert_allclose(plotted["marker_area_pt2"], 12 + 85 * plotted["neglog10_p"] / 4)
            self.assertEqual(len(set(plotted["marker_area_pt2"].round(6))), 21)
            # Red sign > blue sign: RGB red channel above blue for positive, reverse for negative.
            for val, hx in zip(plotted["effect"], plotted["color_hex"]):
                rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
                self.assertTrue((rgb[0] > rgb[2]) if val > 0 else (rgb[2] > rgb[0]))
            # Inner UMAP-coloured filled chips are the final scatter collection.
            chips = ax.collections[-1]
            self.assertEqual(len(chips.get_offsets()), 21)
            self.assertEqual(set(chips.get_sizes()), {30.0})
            # Freeze top-left/black text handling and legend lane.
            self.assertTrue(all(t.get_color() == "#000000" for t in ax.get_yticklabels()))
            self.assertEqual(set(t.get_fontstyle() for t in ax.get_xticklabels()), {"italic"})
            self.assertEqual([t.get_text() for t in fig.texts][-1].startswith("−log10"), True)
            self.assertEqual(len(fig.axes), 3)   # data + colour bar + size key
        finally:
            plt.close(fig)

    def test_uniform_dots_without_p_column(self):
        df = _toy(n_rows=21, n_cols=4).drop(columns=["p"])
        fig, ax, plotted = diverging_dot_matrix(
            df, row_col="row", col_col="column", value_col="effect",
            row_order=list(dict.fromkeys(df["row"])), col_order=list(dict.fromkeys(df["column"])),
        )
        try:
            self.assertEqual(len(plotted), 21 * 4)
            self.assertNotIn("pvalue", plotted.columns)
            self.assertEqual(set(plotted["marker_area_pt2"]), {90.0})
            self.assertEqual(len(fig.axes), 2)   # data + colour bar only
            self.assertEqual(len(ax.collections), 1)  # no row-colour chips when row_colors=None
            # Default symmetric colour limit = 95th percentile |effect|, zero-centred.
            norm = ax.collections[0].norm
            self.assertEqual(norm.vmin, -norm.vmax)
        finally:
            plt.close(fig)

    def test_validation_guards(self):
        df = _toy(n_rows=21, n_cols=4)
        dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            diverging_dot_matrix(dup, row_col="row", col_col="column", value_col="effect")
        badp = df.copy(); badp.loc[0, "p"] = 0.0
        with self.assertRaisesRegex(ValueError, "p_col values"):
            diverging_dot_matrix(badp, row_col="row", col_col="column", value_col="effect", p_col="p")
        with self.assertRaisesRegex(ValueError, "largest dot"):
            diverging_dot_matrix(df, row_col="row", col_col="column", value_col="effect",
                                 p_col="p", size_area_limits=(12, 200))
        with self.assertRaisesRegex(KeyError, "row_colors missing"):
            diverging_dot_matrix(df, row_col="row", col_col="column", value_col="effect",
                                 row_colors={"CT00": "#000000"})


if __name__ == "__main__":
    unittest.main()
