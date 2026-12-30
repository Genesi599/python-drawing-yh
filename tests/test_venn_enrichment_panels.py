"""Contract tests for the registered direction-paired Venn + ORA template."""
from __future__ import annotations

import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

import drawing_yh
from drawing_yh import audit_layout, save_fig
from drawing_yh.venn import venn_enrichment_panels


def _demo_groups():
    shared = ["FA2H", "MAL", "NAALAD2", "ENSMFAG00000012041"]
    return [
        {
            "key": "up", "label": "Old-up",
            "top": {"label": "Retina", "ids": [f"UR{i}" for i in range(118)], "display_count": 116},
            "bottom": {"label": "RPE/Choroid", "ids": [f"UC{i}" for i in range(84)]},
            "colors": {"top": "#B2182B", "bottom": "#D48800"},
            "blocks": [
                {"scope": "top_only", "rows": [
                    {"term": "Term A (GO:0000001)", "genes": ["G1", "G2"], "neg_log10_p": 3.1},
                    {"term": "Term B (GO:0000002)", "genes": ["G1", "G3"], "neg_log10_p": 3.5},
                    {"term": "Term C (GO:0000003)", "genes": ["G2"], "neg_log10_p": 3.8},
                    {"term": "Term D (GO:0000004)", "genes": ["G4", "G5"], "neg_log10_p": 4.0},
                    {"term": "Term E R-HSA-123456", "genes": ["G1", "G6", "G7"], "neg_log10_p": 4.2},
                    {"term": "Term F R-HSA-654321", "genes": ["G1", "G8", "G9"], "neg_log10_p": 4.6},
                ]},
                {"scope": "bottom_only", "opacity": 0.40, "rows": [
                    {"term": "Term G (GO:0000007)", "genes": ["G10", "G11"], "neg_log10_p": 3.9},
                ]},
            ],
        },
        {
            "key": "down", "label": "Old-down",
            "top": {"label": "Retina", "ids": shared + [f"DR{i}" for i in range(52)], "display_count": 52},
            "bottom": {"label": "RPE/Choroid", "ids": shared + [f"DC{i}" for i in range(205)] + ["DISC1", "DISC2"], "display_count": 205},
            "colors": {"top": "#1D4E9A", "bottom": "#009E73", "shared": "#0E7686"},
            "blocks": [
                {"scope": "top_only", "rows": [
                    {"term": "Term H (GO:0000008)", "genes": ["G12", "G13"], "neg_log10_p": 3.5},
                ]},
                {"scope": "shared", "genes": shared},
                {"scope": "bottom_only", "rows": [
                    {"term": "Term I", "genes": ["G14", "G15"], "p_value": 1e-3, "analysis_type": "KEGG"},
                    {"term": "Term J R-HSA-999999", "genes": ["G16", "G17"], "neg_log10_p": 3.2},
                ]},
            ],
        },
    ]


def _texts(fig):
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]


def test_exported_and_reference_layout():
    assert drawing_yh.venn_enrichment_panels is venn_enrichment_panels
    fig, info = venn_enrichment_panels(_demo_groups())
    try:
        assert tuple(fig.get_size_inches()) == pytest.approx((4.80, 4.62))
        assert info["reference_geometry"] is True
        # Real set counts drive circle area; displayed counts can encode a prespecified subset.
        up, down = [ax.venn_geometry["counts"] for ax in info["venn_axes"]]
        assert up == {"10": 118, "01": 84, "11": 0}
        assert down == {"10": 52, "01": 207, "11": 4}
        labels = [t.get_text() for t in _texts(fig)]
        for expected in ("Retina\nOld-up\n116", "RPE/Choroid\nOld-up\n84", "Retina\nOld-down\n52", "RPE/Choroid\nOld-down\n205", "4"):
            assert expected in labels
        table = info["plotted"]
        assert table["element_type"].value_counts().to_dict() == {"enrichment_bar": 10, "gene_only_line": 1}
        assert table.loc[table["scope"].eq("bottom_only"), "group"].nunique() == 2
        assert table.loc[table["group"].eq("up") & table["opacity"].eq(0.4), "term"].tolist() == ["Term G (GO:0000007)"]
        gene_line = table.loc[table["element_type"].eq("gene_only_line")].iloc[0]
        assert gene_line["visible_genes"] == ";".join(["FA2H", "MAL", "NAALAD2", "ENSMFAG00000012041"])
        # Bar rows are sorted by ascending -log10(P) from bottom to top, matching the template.
        top = table.loc[table["group"].eq("up") & table["scope"].eq("top_only")].sort_values("rank_from_bottom")
        # _single_enrich derives the plotted value from P-value (a round-trip through 10**-x).
        assert top["neg_log10_p"].tolist() == pytest.approx([3.1, 3.5, 3.8, 4.0, 4.2, 4.6], abs=1e-9)
        # Every visible label is regular Arial 8 pt black. The only italic text is the shared gene line.
        for t in _texts(fig):
            assert t.get_fontsize() == pytest.approx(8.0)
            assert t.get_fontweight() in ("normal", 400)
            assert matplotlib.colors.to_hex(t.get_color()).upper() == "#000000"
            if not t.get_fontstyle() == "italic":
                assert t.get_fontfamily()[0] == "Arial"
        assert any(t.get_fontstyle() == "italic" and t.get_text().startswith("(FA2H, MAL") for t in _texts(fig))
    finally:
        plt.close(fig)


def test_shared_axis_and_audit(tmp_path):
    fig, info = venn_enrichment_panels(_demo_groups())
    metrics = audit_layout(fig, label="venn_enrichment_test", verbose=False, raise_on_fail=False)
    assert metrics["passed"] is True
    assert metrics["overlap"] == 0 and metrics["outside"] == 0 and metrics["stray_text"] == 0
    assert metrics["marker_ratio"] == "N/A"
    xmin, xmax = info["xlim"]
    assert xmin == 0 and xmax == pytest.approx(4.6 * 1.008)
    plt.close(fig)

    fig, _ = venn_enrichment_panels(_demo_groups())
    out = tmp_path / "venn_enrichment_panels.png"
    save_fig(fig, out)
    plt.close(fig)
    with Image.open(out) as im:
        assert im.size == (1236, 1213)


def test_p_value_and_caller_metadata_are_preserved():
    groups = _demo_groups()
    top_rows = groups[0]["blocks"][0]["rows"]
    top_rows[0]["p_value"] = 0.001
    top_rows[0]["library"] = "GO_BP"
    del top_rows[0]["neg_log10_p"]
    fig, info = venn_enrichment_panels(groups)
    try:
        row = info["plotted"].query("term == 'Term A (GO:0000001)'").iloc[0]
        assert row["neg_log10_p"] == pytest.approx(3.0)
        assert row["library"] == "GO_BP"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("mutate,match", [
    (lambda g: g.pop(), "exactly two"),
    (lambda g: g[0]["blocks"][0].update(scope="elsewhere"), "block scope"),
    (lambda g: g[0]["blocks"][0]["rows"][0].pop("genes"), "term.*genes"),
    (lambda g: g[1]["top"].update(ids=[]), "non-empty"),
])
def test_invalid_input_is_explicit(mutate, match):
    groups = copy.deepcopy(_demo_groups())
    mutate(groups)
    with pytest.raises(ValueError, match=match):
        venn_enrichment_panels(groups)
