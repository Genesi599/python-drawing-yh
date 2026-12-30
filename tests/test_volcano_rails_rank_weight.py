"""Optional significance weighting in the volcano rail display score."""
import numpy as np
import pandas as pd
import pytest

from drawing_yh.volcano_plot.volcano_rails import volcano_with_gene_rails


def _frame():
    return pd.DataFrame({
        "log2FC": [1.8, 1.1, 1.4, 0.9, 3.6, 0.8, -0.5, -0.7, -2.6, -0.85],
        "padj": [1e-10, 1e-11, 1e-8, 2e-2, 7e-3, 3e-2, 1e-3, 4e-4, 3e-2, 3e-3],
        "label": list("ABCDEFGHIJ"),
    })


def _call(exponent=1.0):
    _, _, tab = volcano_with_gene_rails(
        _frame(), "log2FC", "padj", label_col="label", rank_by="combined",
        significance_exponent=exponent, legend=False, audit=False,
        top_per_direction=10,
    )
    return tab


def test_default_and_weighted_score_formula():
    default = _call()
    expected = default["abs_effect"] * default["neglog10_p"]
    assert np.allclose(default["rank_score"], expected)
    weighted = _call(1.5)
    expected_w = weighted["abs_effect"] * weighted["neglog10_p"] ** 1.5
    assert np.allclose(weighted["rank_score"], expected_w)
    # Raising the significance exponent moves the stronger-FDR gene G above D.
    order_default = default.sort_values("rank_score", ascending=False)["feature"].tolist()
    order_weighted = weighted.sort_values("rank_score", ascending=False)["feature"].tolist()
    assert order_default.index("D") < order_default.index("G")
    assert order_weighted.index("G") < order_weighted.index("D")


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_significance_exponent_fails(bad):
    with pytest.raises(ValueError, match="significance_exponent must be finite and > 0"):
        _call(bad)
