"""Input handling for AnnData-like objects and plain arrays."""

from __future__ import annotations

import numpy as np
import pytest

import labelpin as lp
from labelpin._inputs import categorize, default_palette, resolve_inputs


def test_categorize_sorts_naturally():
    names, codes = categorize(["10", "2", "1", "2"])
    assert names == ["1", "2", "10"]
    assert codes.tolist() == [2, 1, 0, 1]


def test_categorize_handles_numbers_and_missing():
    names, codes = categorize(np.array([3, 1, np.nan, 1], dtype=float))
    assert names == ["1.0", "3.0"]
    assert codes.tolist() == [1, 0, -1, 0]
    names, codes = categorize(["a", None, "b"])
    assert names == ["a", "b"]
    assert codes.tolist() == [0, -1, 1]


def test_categorize_keeps_categorical_order():
    pd = pytest.importorskip("pandas")
    cat = pd.Categorical(["b", "a", "c", "a"], categories=["c", "b", "a"])
    names, codes = categorize(cat)
    assert names == ["c", "b", "a"]
    assert codes.tolist() == [1, 2, 0, 2]
    names2, codes2 = categorize(pd.Series(cat))
    assert names2 == names
    assert codes2.tolist() == codes.tolist()


def test_default_palette_sizes():
    for k in (3, 15, 27, 70):
        colors = default_palette(k)
        assert len(colors) == k
        assert all(c.startswith("#") for c in colors)


def test_plain_arrays(spread):
    coords, groups = spread
    inp = resolve_inputs(coords=coords, groups=groups)
    assert inp.names == ["alpha", "beta", "delta", "epsilon", "gamma", "zeta"]
    assert inp.coords.shape == (len(coords), 2)
    assert len(inp.colors) == 6
    assert inp.groupby is None and inp.basis is None


def test_anndata_like(fake_adata):
    inp = resolve_inputs(fake_adata, groupby="cell_type", basis="umap")
    assert inp.names == ["zeta", "alpha", "beta", "gamma", "delta", "epsilon"]
    assert inp.colors[0] == "#111111"
    assert inp.basis == "X_umap"
    assert inp.groupby == "cell_type"
    again = resolve_inputs(fake_adata, groupby="cell_type", basis="X_umap")
    assert again.basis == "X_umap"


def test_empty_categories_are_dropped_with_their_colors(fake_adata):
    obs = fake_adata.obs
    keep = (obs["cell_type"] != "alpha").to_numpy()
    fake_adata.obs = obs[keep]
    fake_adata.obsm = {"X_umap": fake_adata.obsm["X_umap"][keep]}
    inp = resolve_inputs(fake_adata, groupby="cell_type")
    assert "alpha" not in inp.names
    assert inp.colors == ["#111111", "#333333", "#444444", "#555555", "#666666"]


def test_exclude(spread):
    coords, groups = spread
    inp = resolve_inputs(coords=coords, groups=groups, exclude=["beta"])
    assert "beta" not in inp.names
    assert (inp.codes == -1).sum() == 200


def test_colors_list_and_dict(spread):
    coords, groups = spread
    six = ["red", "green", "blue", "cyan", "magenta", "yellow"]
    inp = resolve_inputs(coords=coords, groups=groups, colors=six)
    assert inp.colors[0] == "#ff0000"
    inp = resolve_inputs(coords=coords, groups=groups, colors={"beta": "black"})
    assert inp.colors[inp.names.index("beta")] == "#000000"
    with pytest.raises(ValueError, match="colors"):
        resolve_inputs(coords=coords, groups=groups, colors=["red", "blue"])


def test_non_finite_rows_are_ignored(spread):
    coords, groups = spread
    coords = coords.copy()
    coords[0] = np.nan
    inp = resolve_inputs(coords=coords, groups=groups)
    assert inp.codes[0] == -1


def test_input_errors(spread, fake_adata):
    coords, groups = spread
    with pytest.raises(ValueError, match="AnnData object, or both"):
        resolve_inputs()
    with pytest.raises(ValueError, match="not both"):
        resolve_inputs(fake_adata, groupby="cell_type", coords=coords, groups=groups)
    with pytest.raises(ValueError, match="groupby is required"):
        resolve_inputs(fake_adata)
    with pytest.raises(KeyError, match="basis"):
        resolve_inputs(fake_adata, groupby="cell_type", basis="tsne")
    with pytest.raises(KeyError, match="nope"):
        resolve_inputs(fake_adata, groupby="nope")
    with pytest.raises(ValueError, match="shape"):
        resolve_inputs(coords=coords[:, 0], groups=groups)
    with pytest.raises(ValueError, match="rows"):
        resolve_inputs(coords=coords, groups=groups[:-1])
    with pytest.raises(ValueError, match="No groups"):
        resolve_inputs(coords=coords, groups=[None] * len(coords))


def test_argument_validation(spread):
    coords, groups = spread
    for bad in (
        {"style": "fancy"},
        {"anchor": "middle"},
        {"layout": "spiral"},
        {"on_mismatch": "ignore"},
    ):
        with pytest.raises(ValueError):
            lp.label_clusters(coords=coords, groups=groups, **bad)
