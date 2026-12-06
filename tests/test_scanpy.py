"""End to end with a real AnnData object. Skipped when scanpy is not installed."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import labelpin as lp
from conftest import artists_with_gid, pixels

sc = pytest.importorskip("scanpy")


@pytest.fixture(scope="module")
def pbmc():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sc.datasets.pbmc68k_reduced()


def _umap_axes(adata):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sc.pl.umap(adata, color="bulk_labels", legend_loc=None, show=False, title="")


def test_reads_groups_colors_and_basis(pbmc):
    labels = lp.label_clusters(pbmc, groupby="bulk_labels")
    assert labels.names == list(pbmc.obs["bulk_labels"].cat.categories)
    assert labels._inputs.colors == [c.lower() for c in pbmc.uns["bulk_labels_colors"]]
    assert labels._inputs.basis == "X_umap"
    same = lp.label_clusters(pbmc, groupby="bulk_labels", basis="X_umap")
    assert same.positions == labels.positions
    pca = lp.label_clusters(pbmc, groupby="bulk_labels", basis="pca")
    assert pca._inputs.basis == "X_pca"
    assert pca._inputs.coords.shape == (pbmc.n_obs, 2)


@pytest.mark.parametrize("style", ["text", "callout", "numbered", "boxed"])
def test_labels_a_scanpy_plot_and_reloads_it(pbmc, tmp_path, style):
    path = tmp_path / "pbmc.json"
    ax = _umap_axes(pbmc)
    n_collections = len(ax.collections)
    first = lp.label_clusters(pbmc, groupby="bulk_labels", ax=ax, style=style, positions=path)
    assert first.ax is ax
    assert len(ax.collections) == n_collections, "the points must not be drawn twice"
    assert len(artists_with_gid(first, "labelpin-label")) == 10
    assert path.exists()

    second = lp.label_clusters(pbmc, groupby="bulk_labels", ax=_umap_axes(pbmc), positions=path)
    assert second.style == style
    assert second.positions == first.positions
    assert np.array_equal(pixels(first), pixels(second))


def test_matches_plain_arrays(pbmc):
    from_adata = lp.label_clusters(pbmc, groupby="bulk_labels", style="numbered")
    from_arrays = lp.label_clusters(
        coords=pbmc.obsm["X_umap"],
        groups=pbmc.obs["bulk_labels"],
        colors=list(pbmc.uns["bulk_labels_colors"]),
        style="numbered",
    )
    assert from_arrays.positions == from_adata.positions


def test_subsetting_the_data_reports_orphans(pbmc, tmp_path):
    path = tmp_path / "pbmc.json"
    lp.label_clusters(pbmc, groupby="bulk_labels", positions=path)
    subset = pbmc[pbmc.obs["bulk_labels"] != "CD34+"].copy()
    with pytest.warns(lp.LabelpinWarning, match="no matching cluster"):
        labels = lp.label_clusters(subset, groupby="bulk_labels", positions=path)
    assert labels.report["orphans"] == ["CD34+"]
    assert labels.report["moved"] == []
    assert "CD34+" not in labels.names


def test_integer_like_clusters_sort_naturally(pbmc):
    adata = pbmc.copy()
    codes = adata.obs["bulk_labels"].cat.codes.to_numpy()
    adata.obs["cluster"] = [str(c * 3) for c in codes]
    labels = lp.label_clusters(adata, groupby="cluster", style="numbered", layout="anchor")
    assert labels.names == [str(i * 3) for i in range(10)]
