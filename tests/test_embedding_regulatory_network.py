"""Contract tests for drawing_yh.embedding_regulatory_network (synthetic data only)."""
from __future__ import annotations

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

import drawing_yh
from drawing_yh import embedding_regulatory_network


def _demo():
    rng = np.random.default_rng(7)
    states = ["S1", "S2", "S3"]
    nodes = [
        {"id": "a1", "label": "Alpha one", "state": "S1", "x": -4.0, "y": 1.0},
        {"id": "a2", "label": "Alpha two", "state": "S1", "x": -1.2, "y": -2.0},
        {"id": "b1", "label": "Beta one", "state": "S2", "x": 1.5, "y": 2.4},
        {"id": "b2", "label": "Beta two", "state": "S2", "x": 3.8, "y": -0.4},
        {"id": "c1", "label": "Gamma one", "state": "S3", "x": 0.2, "y": -3.8},
        {"id": "c2", "label": "Gamma two", "state": "S3", "x": 4.6, "y": 1.8},
    ]
    colors = {"S1": "#1E8DAB", "S2": "#6BA843", "S3": "#D45A56"}
    xs, ys, labels = [], [], []
    for nd in nodes:
        pts = rng.normal([nd["x"], nd["y"]], 0.35, size=(24, 2))
        xs.append(pts[:, 0]); ys.append(pts[:, 1]); labels.extend([nd["state"]] * 24)
    coords = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
    activation = [
        {"source": "a1", "target": "a2", "weight": 0.30},   # within state S1
        {"source": "a1", "target": "b1", "weight": 0.90},   # S1 -> S2
        {"source": "b1", "target": "c1", "weight": 0.55},   # S2 -> S3
        {"source": "c2", "target": "a2", "weight": 0.70},   # S3 -> S1
    ]
    repression = [
        {"source": "a1", "target": "b1", "weight": 0.80},
        {"source": "a2", "target": "c1", "weight": 0.40},
        {"source": "b2", "target": "a1", "weight": 0.60},
        {"source": "c1", "target": "b1", "weight": 0.35},
    ]
    return coords, labels, nodes, activation, repression, states, colors


class EmbeddingRegulatoryNetworkTests(unittest.TestCase):
    def test_exports_and_returns_fig_info(self):
        from drawing_yh.network import embedding_regulatory_network as fn
        self.assertIs(drawing_yh.embedding_regulatory_network, fn)
        coords, labels, nodes, activation, repression, states, colors = _demo()
        fig, info = embedding_regulatory_network(
            coords, labels, nodes=nodes, activation_edges=activation, repression_edges=repression,
            state_order=states, state_colors=colors,
            activation_title="Activation edges", repression_title="Repression edges (cross-state only)",
        )
        try:
            self.assertEqual(fig.get_size_inches().tolist(), [13.8, 8.2])
            self.assertEqual(info["axes"].shape, (2, 3))
            self.assertEqual(info["node_numbers"], {"a1": 1, "a2": 2, "b1": 3, "b2": 4, "c1": 5, "c2": 6})
            self.assertEqual(info["edge_counts"]["activation"], {"S1": 2, "S2": 1, "S3": 1})
            self.assertEqual(info["edge_counts"]["repression"], {"S1": 2, "S2": 1, "S3": 1})
            self.assertEqual(info["audit"]["overlap"], 0)
            self.assertEqual(info["audit"]["outside"], 0)
            self.assertEqual(info["audit"]["small_fonts"], [])
            self.assertTrue(info["audit"]["passed"], info["audit"]["failures"])
            for key in ("S1", "S2", "S3"):
                artists = info["edge_artists"][("activation", key)]
                self.assertTrue(all(isinstance(a, FancyArrowPatch) for a in artists))
            # thicker edge maps to larger linewidth (a1->a2 .30 vs a1->b1 .90)
            acts = info["edge_artists"][("activation", "S1")]
            self.assertGreater(acts[-1].get_linewidth(), acts[0].get_linewidth())
            # titles and key stay at the house 8 pt regular black
            texts = [t for ax in info["axes"].flat for t in ax.texts] + info["legend_texts"]
            self.assertTrue(all(float(t.get_fontsize()) == 8.0 for t in texts))
            for t in info["legend_texts"]:
                self.assertEqual(t.get_color(), "#000000")
            self.assertEqual(len(info["legend_texts"]), 6)  # 3 headers + 1 line each (all items fit)
        finally:
            plt.close(fig)

    def test_default_palette_and_optional_arguments(self):
        coords, labels, nodes, activation, repression, _, _ = _demo()
        fig, info = embedding_regulatory_network(coords, labels, nodes=nodes, activation_edges=activation)
        try:
            self.assertEqual(info["state_order"], ["S1", "S2", "S3"])
            self.assertEqual(info["edge_counts"]["repression"], {"S1": 0, "S2": 0, "S3": 0})
            self.assertTrue(info["audit"]["passed"])
            self.assertEqual(info["positions"]["a1"].tolist(), [-4.0, 1.0])
        finally:
            plt.close(fig)

    def test_same_state_repression_is_rejected(self):
        coords, labels, nodes, activation, repression, _, _ = _demo()
        bad = repression + [{"source": "a1", "target": "a2", "weight": 0.5}]
        with self.assertRaisesRegex(ValueError, "different states"):
            embedding_regulatory_network(coords, labels, nodes=nodes, activation_edges=activation,
                                         repression_edges=bad)

    def test_bad_inputs_raise(self):
        coords, labels, nodes, activation, repression, states, colors = _demo()
        with self.assertRaisesRegex(KeyError, "endpoint"):
            embedding_regulatory_network(coords, labels, nodes=nodes, activation_edges=activation + [
                {"source": "a1", "target": "missing", "weight": 0.5}], state_colors=colors)
        with self.assertRaisesRegex(ValueError, "labels"):
            embedding_regulatory_network(coords, labels[:-1], nodes=nodes, activation_edges=activation)
        with self.assertRaisesRegex(ValueError, "coords"):
            embedding_regulatory_network(coords[:, :1], labels, nodes=nodes, activation_edges=activation)
        dup = nodes + [dict(nodes[0])]
        with self.assertRaisesRegex(ValueError, "duplicate node id"):
            embedding_regulatory_network(coords, labels, nodes=dup, activation_edges=activation)
        with self.assertRaisesRegex(ValueError, "node_order"):
            embedding_regulatory_network(coords, labels, nodes=nodes, activation_edges=activation,
                                         node_order=["a1", "a2", "b1", "b2", "c1"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            embedding_regulatory_network(coords, labels, nodes=nodes)
        with self.assertRaisesRegex(ValueError, "positive"):
            embedding_regulatory_network(coords, labels, nodes=nodes, activation_edges=[
                {"source": "a1", "target": "a2", "weight": 0.0}])


if __name__ == "__main__":
    unittest.main()
