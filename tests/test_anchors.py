"""Anchor computation."""

from __future__ import annotations

import numpy as np
import pytest

from labelpin import compute_anchors


def _is_row(point, rows) -> bool:
    return bool((np.abs(rows - point).sum(axis=1) == 0).any())


def _nearest(point, rows) -> float:
    return float(np.sqrt(((rows - point) ** 2).sum(axis=1)).min())


def test_median_and_centroid():
    coords = np.array([[0, 0], [1, 0], [8, 3], [10, 10], [12, 14]], dtype=float)
    codes = np.array([0, 0, 0, 1, 1])
    med = compute_anchors(coords, codes, 2, "median")
    cen = compute_anchors(coords, codes, 2, "centroid")
    assert np.allclose(med, [[1, 0], [11, 12]])
    assert np.allclose(cen, [[3, 1], [11, 12]])


def test_negative_codes_are_ignored():
    coords = np.array([[0, 0], [2, 2], [100, 100]], dtype=float)
    codes = np.array([0, 0, -1])
    assert np.allclose(compute_anchors(coords, codes, 1, "centroid"), [[1, 1]])


def test_empty_group_gives_nan():
    coords = np.array([[0, 0], [2, 2]], dtype=float)
    out = compute_anchors(coords, np.array([0, 0]), 2, "median")
    assert np.isnan(out[1]).all()


def test_unknown_method():
    with pytest.raises(ValueError, match="anchor must be one of"):
        compute_anchors(np.zeros((2, 2)), np.array([0, 0]), 1, "mode")


def test_densest_returns_a_real_point():
    rng = np.random.default_rng(1)
    coords = rng.normal(size=(500, 2))
    codes = np.zeros(500, dtype=int)
    out = compute_anchors(coords, codes, 1, "densest")[0]
    assert _is_row(out, coords)


def test_densest_returns_a_real_point_when_subsampling():
    rng = np.random.default_rng(2)
    coords = rng.normal(size=(6000, 2))
    out = compute_anchors(coords, np.zeros(6000, dtype=int), 1, "densest")[0]
    assert _is_row(out, coords)


def test_densest_stays_on_a_crescent_where_the_median_does_not():
    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 1500)
    coords = np.c_[10 * np.cos(t), 10 * np.sin(t)] + rng.normal(scale=0.3, size=(1500, 2))
    codes = np.zeros(1500, dtype=int)
    med = compute_anchors(coords, codes, 1, "median")[0]
    dense = compute_anchors(coords, codes, 1, "densest")[0]
    assert _nearest(med, coords) > 1.5  # the median floats inside the arc
    assert _nearest(dense, coords) == 0.0


def test_densest_picks_a_blob_of_a_split_cluster():
    rng = np.random.default_rng(4)
    a = rng.normal(loc=[0, 0], scale=0.5, size=(700, 2))
    b = rng.normal(loc=[20, 0], scale=0.5, size=(300, 2))
    coords = np.vstack([a, b])
    codes = np.zeros(1000, dtype=int)
    cen = compute_anchors(coords, codes, 1, "centroid")[0]
    dense = compute_anchors(coords, codes, 1, "densest")[0]
    assert _nearest(cen, coords) > 2.0  # the centroid sits in the gap
    assert min(np.hypot(*(dense - [0, 0])), np.hypot(*(dense - [20, 0]))) < 1.5


def test_tiny_groups():
    coords = np.array([[1.0, 2.0], [5.0, 5.0], [6.0, 6.0]])
    codes = np.array([0, 1, 1])
    out = compute_anchors(coords, codes, 2, "densest")
    assert np.allclose(out[0], [1, 2])
    assert _is_row(out[1], coords)
