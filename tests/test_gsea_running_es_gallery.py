"""Optional hit-gene callouts in the compact GSEA gallery."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D

from drawing_yh import audit_layout
from drawing_yh.gsea import gsea_running_es_gallery


def _panel(labels=None):
    x = np.arange(200)
    running = 0.7 * np.sin(np.pi * x / 199.0)
    panel = {
        "group": "Programme A", "title": "Positive example", "row": 0, "col": 0,
        "running_es": running, "hits": np.array([1, 3, 8, 20, 50, 100, 150]),
        "rank_metric": np.linspace(4.0, -4.0, 200),
        "nes": 2.0, "fdr_q": 0.01, "ylim": (-0.3, 0.8), "yticks": [0, 0.4, 0.8],
    }
    if labels is not None:
        panel["gene_labels"] = labels
    return panel


GROUPS = [{"name": "Programme A", "up": "#B2182B", "down": "#1D4E9A"}]
LABELS = [
    {"symbol": "ID3", "hit_index": 1}, {"symbol": "TF", "hit_index": 3},
    {"symbol": "LYL1", "hit_index": 8}, {"symbol": "ID1", "hit_index": 20},
]


def test_optional_gene_callouts_at_true_hit_positions():
    fig0, _, tab0 = gsea_running_es_gallery([_panel()], GROUPS)
    h0 = fig0.get_size_inches()[1]
    assert tab0.loc[0, "gene_labels"] == ""
    plt.close(fig0)

    fig, axes, tab = gsea_running_es_gallery([_panel(LABELS)], GROUPS)
    try:
        assert fig.get_size_inches()[1] == pytest.approx(h0 + 0.62)
        assert tab.loc[0, "gene_labels"] == "ID3;TF;LYL1;ID1"
        label_texts = [t for t in fig.texts if t.get_text() in {x["symbol"] for x in LABELS}]
        assert len(label_texts) == 4
        for t in label_texts:
            assert t.get_fontsize() == pytest.approx(8.0)
            assert t.get_fontweight() in ("normal", 400)
            assert t.get_fontstyle() == "normal"
            assert t.get_fontfamily()[0] == "Arial"
            assert t.get_rotation() == pytest.approx(90.0)
            assert matplotlib.colors.to_hex(t.get_color()).upper() == "#000000"
        # Labels are ordered by true hit rank and remain inside the panel's physical width.
        xs = [t.get_position()[0] for t in sorted(label_texts, key=lambda t: t.get_position()[0])]
        assert [t.get_text() for t in sorted(label_texts, key=lambda t: t.get_position()[0])] == ["ID3", "TF", "LYL1", "ID1"]
        assert all(axes[0].get_position().x0 < x < axes[0].get_position().x1 for x in xs)
        # One program-coloured three-segment leader per selected member:
        # vertical at the tick, diagonal bridge, vertical down to the gene name.
        leaders = [a for a in fig.artists if isinstance(a, Line2D)]
        assert len(leaders) == 4
        assert all(matplotlib.colors.to_hex(a.get_color()).upper() == "#B2182B" for a in leaders)
        for a in leaders:
            x = a.get_xdata()
            y = a.get_ydata()
            assert len(x) == len(y) == 4
            assert x[0] == pytest.approx(x[1]) and y[1] < y[0]        # front vertical down
            assert x[2] == pytest.approx(x[3]) and y[3] < y[2]        # back vertical down
            assert x[2] > x[1] and y[2] < y[1]                        # sloped middle bridge
        y_label = label_texts[0].get_position()[1]
        y_xlabel = axes[0].xaxis.label.get_position()[1]
        # xlabel is in axes-transAxes coordinates; compare after renderer transforms.
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        label_bottom = min(t.get_window_extent(rend).y0 for t in label_texts)
        xlabel_top = axes[0].xaxis.label.get_window_extent(rend).y1
        assert xlabel_top < label_bottom
        assert y_label < axes[0].get_position().y0 and y_xlabel < 0
        metrics = audit_layout(fig, label="gsea_gene_labels_test", verbose=False, raise_on_fail=False)
        assert metrics["passed"] is True and metrics["overlap"] == 0 and metrics["outside"] == 0
    finally:
        plt.close(fig)


def test_invalid_or_overcrowded_labels_fail_explicitly():
    with pytest.raises(ValueError, match="hit_index.*hit positions"):
        gsea_running_es_gallery([_panel([{"symbol": "ID3", "hit_index": 2}])], GROUPS)
    many = [{"symbol": f"LONGGENE{i}", "hit_index": h} for i, h in enumerate([1, 3, 8, 20, 50, 100, 150])]
    with pytest.raises(ValueError, match="selected gene labels.*only .* available"):
        gsea_running_es_gallery([_panel(many)], GROUPS, gene_label_gap_in=0.30)


def test_optional_wider_title_ribbon_for_long_official_term_name():
    from matplotlib.patches import Rectangle

    panel = _panel()
    panel["title"] = "Regulation Of IGF Transport And Uptake By IGFBPs"
    fig0, axes0, _ = gsea_running_es_gallery([panel], GROUPS)
    try:
        ribbon0 = next(p for p in axes0[0].patches if isinstance(p, Rectangle))
        assert ribbon0.get_x() == pytest.approx(0.0)
        assert ribbon0.get_width() == pytest.approx(1.0)
    finally:
        plt.close(fig0)

    panel["title_ribbon_width_in"] = 2.70
    fig, axes, _ = gsea_running_es_gallery([panel], GROUPS)
    try:
        ribbon = next(p for p in axes[0].patches if isinstance(p, Rectangle))
        assert ribbon.get_x() == pytest.approx(0.5 - 0.5 * 2.70 / 1.95)
        assert ribbon.get_width() == pytest.approx(2.70 / 1.95)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        tb = axes[0].title.get_window_extent(rend)
        rb = ribbon.get_window_extent(rend)
        assert rb.x0 <= tb.x0 and tb.x1 <= rb.x1
        metrics = audit_layout(fig, label="gsea_title_ribbon_test", verbose=False, raise_on_fail=False)
        assert metrics["overlap"] == 0 and metrics["outside"] == 0
    finally:
        plt.close(fig)

    panel["title_ribbon_width_in"] = 1.90
    with pytest.raises(ValueError, match="title_ribbon_width_in cannot be narrower"):
        gsea_running_es_gallery([panel], GROUPS)
