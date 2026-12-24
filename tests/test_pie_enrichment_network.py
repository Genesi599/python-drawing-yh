"""Contract tests for drawing_yh.pie_enrichment_network (synthetic data only)."""
from __future__ import annotations

import math
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drawing_yh import pie_enrichment_network


def _demo():
    palette = {"A": "#E6B422", "B": "#177E89", "C": "#CC6677"}
    panels = []
    for k, accent, bg, arrow in [("Up", "#B58A22", "#FFFDF7", "up"), ("Down", "#147D6B", "#F8FCFB", "down")]:
        ids = ["g1", "g2", "g3", "g4", "h1", "h2", "h3"]
        nodes = []
        for i, nid in enumerate(ids):
            value = [120.0, 80.0, 60.0, 45.0, 90.0, 70.0, 50.0][i]
            comp = {"A": value * 0.5, "B": value * 0.3, "C": value * 0.2}
            nodes.append({"id": nid, "label": nid, "group": "left" if i < 4 else "right", "value": value, "composition": comp})
        edges = [
            {"source": "g1", "target": "g2", "weight": 0.42},
            {"source": "g2", "target": "g3", "weight": 0.31},
            {"source": "g3", "target": "g4", "weight": 0.25},
            {"source": "h1", "target": "h2", "weight": 0.50},
            {"source": "h2", "target": "h3", "weight": 0.33},
            {"source": "g2", "target": "h1", "weight": 0.21},
        ]
        panels.append({"key": k, "accent": accent, "background": bg, "arrow": arrow,
                       "nodes": nodes, "edges": edges,
                       "groups": {"left": {"angle": 145.0, "label": "Left lobe"},
                                  "right": {"angle": 35.0, "label": "Right lobe"}},
                       "highlight": {"groups": ["right"], "fill": "#DDEEF0", "stroke": "#147D6B"}})
    return panels, palette, ["A", "B", "C"]


class PieEnrichmentNetworkTests(unittest.TestCase):
    def test_exports_and_returns_fig_info(self):
        import drawing_yh
        from drawing_yh.network import pie_enrichment_network as fn
        self.assertIs(drawing_yh.pie_enrichment_network, fn)
        panels, palette, cats = _demo()
        fig, info = pie_enrichment_network(panels, palette=palette, cell_type_order=cats)
        try:
            self.assertEqual(fig.get_size_inches().tolist(), [4.80, 5.75])
            self.assertTrue({"axes", "positions", "radii", "hulls", "clearance", "audit"} <= set(info))
            self.assertEqual(len(info["axes"]), 2)
            self.assertTrue(all(h is not None for h in info["hulls"]))
            self.assertTrue(info["audit"]["passed"])
            self.assertEqual(set(info["clearance"]), {"label_node", "label_label", "label_frame"})
        finally:
            plt.close(fig)

    def test_node_area_law_and_size_key_share_radius(self):
        panels, palette, cats = _demo()
        fig, info = pie_enrichment_network(panels, palette=palette, cell_type_order=cats)
        try:
            for pi, panel in enumerate(panels):
                for i, nd in enumerate(panel["nodes"]):
                    expected = info["style"]["node_area_k"] * info["style"]["node_gain"] * math.sqrt(nd["value"]) / 72.0 / (info["style"]["ax_h"] / 2.6)
                    self.assertAlmostEqual(info["radii"][pi][i], expected, places=12)
                    self.assertTrue(math.isclose(sum(nd["composition"].values()), nd["value"]))
            k = info["style"]
            self.assertAlmostEqual(info["size_key_radii_in"][0], k["node_area_k"] * math.sqrt(300) * k["node_gain"] / 72.0, places=12)
        finally:
            plt.close(fig)

    def test_rejects_bad_inputs(self):
        panels, palette, cats = _demo()
        panels[0]["nodes"][0]["composition"] = {"A": 1.0}
        with self.assertRaisesRegex(ValueError, "wedge weights"):
            pie_enrichment_network(panels, palette=palette, cell_type_order=cats)
        panels, palette, cats = _demo()
        panels[0]["edges"].append({"source": "missing", "target": "g1", "weight": 0.2})
        with self.assertRaisesRegex(KeyError, "edge endpoint"):
            pie_enrichment_network(panels, palette=palette, cell_type_order=cats)


if __name__ == "__main__":
    unittest.main()
