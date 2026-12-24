import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from drawing_yh.chord import rim_annotated_directional_chord


NAMES = ["Alpha", "Beta", "Gamma", "Delta"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
MAT = [
    [0, 0.30, 0.20, 0],
    [0.10, 0, 0.05, 0.40],
    [0.20, 0.10, 0, 0.30],
    [0, 0.25, 0.10, 0],
]
UP, DOWN = "#D55E00", "#0072B2"
EDGES = {
    ("Alpha", "Beta"): UP, ("Gamma", "Beta"): UP, ("Gamma", "Alpha"): UP,
    ("Beta", "Delta"): DOWN, ("Delta", "Gamma"): DOWN, ("Beta", "Alpha"): DOWN,
}
LABELS = [
    dict(node="Alpha", text="L1", role="ligand", events="E1"),
    dict(node="Beta", text="R1", role="receptor", events="E1,E2"),
    dict(node="Gamma", text="L2", role="ligand", events="E2"),
    dict(node="Delta", text="R2", role="receptor", events="E3"),
]


def _draw(**overrides):
    kwargs = dict(
        names=NAMES, colors=COLORS, edge_direction_colors=EDGES, rim_labels=LABELS,
        figsize=(3.2, 3.2), rim_radius=1.02, cell_radius=1.43,
        ring_radius=1.36, ring_linewidth=1.5,
    )
    kwargs.update(overrides)
    return rim_annotated_directional_chord(MAT, **kwargs)


def test_rim_annotated_chord_audit_and_metadata():
    result = _draw()
    report = result["audit"]
    assert report["overlap"] == 0
    assert report["outside"] == 0
    assert report["min_text_bbox_gap_pt"] > 0
    assert report["font_pt"] == 7.0
    assert report["n_rim_genes"] == 4
    assert report["n_cell_labels"] == 4
    assert report["n_visible_text_items"] == 8
    assert report["all_gene_angles_inside_own_sector_arc"] is True
    ring = report["celltype_ring"]
    assert ring["n_segments"] == 4
    assert ring["one_segment_per_cell_type"] is True
    assert ring["colors_match_inner_arc_exactly"] is True
    assert ring["start_end_match_inner_arc_exactly"] is True
    assert ring["inside_text_gap"] is True
    assert ring["gene_to_ring_stroke_clearance_pt"] > 0
    assert ring["ring_stroke_to_cell_clearance_pt"] > 0
    assert [g["text"] for g in result["gene_labels"]] == ["L1", "R1", "L2", "R2"]
    assert result["gene_labels"][0]["role"] == "ligand"
    assert result["gene_labels"][1]["events"] == "E1,E2"
    assert result["edge_direction_colors"][(1, 3)] == DOWN.lower()
    plt.close(result["fig"])


def test_explicit_angle_must_belong_to_own_arc():
    labels = [dict(node="Alpha", text="L1", angle=95.0)]
    with pytest.raises(ValueError, match="outside its own arc"):
        _draw(rim_labels=labels)
    plt.close("all")


def test_ring_can_be_disabled_and_all_labels_still_audited():
    result = _draw(ring=False)
    assert result["ring_segments"] == []
    assert result["audit"]["celltype_ring"] == {"enabled": False}
    assert result["audit"]["overlap"] == 0
    assert result["audit"]["n_visible_text_items"] == 8
    plt.close(result["fig"])


def test_partial_direction_overrides_fall_back_to_node_colors():
    result = _draw(names=NAMES, colors=COLORS,
                   edge_direction_colors={("Alpha", "Beta"): UP},
                   rim_labels=[], figsize=(3.5, 3.5), rim_radius=1.04,
                   cell_radius=1.55, ring_radius=1.45)
    # Unspecified edges retain source-node ribbon colours.
    assert result["edge_direction_colors"] == {(0, 1): UP.lower()}
    assert result["audit"]["overlap"] == 0
    plt.close(result["fig"])
