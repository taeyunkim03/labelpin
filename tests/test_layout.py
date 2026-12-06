"""Automatic placement."""

from __future__ import annotations

import time

import numpy as np
import pytest

import labelpin as lp
from conftest import label_boxes
from labelpin._geometry import crossing_matrix, data_to_px, overlap_matrix, wrap_angle
from labelpin._layout import _Envelope, assign_min_length, isotonic, ring_layout


def _overlaps(labels) -> list[tuple[str, str]]:
    names, centers, sizes = label_boxes(labels)
    ov = overlap_matrix(centers, sizes, centers, sizes)
    np.fill_diagonal(ov, False)
    return [(names[i], names[j]) for i, j in np.argwhere(np.triu(ov))]


def _crossings(labels) -> list[tuple[str, str]]:
    pos = labels.positions
    names = list(pos)
    anchors = data_to_px(labels.ax, np.array([pos[n]["anchor"] for n in names]))
    ends = data_to_px(labels.ax, np.array([pos[n]["label"] for n in names]))
    cross = crossing_matrix(anchors, ends)
    return [(names[i], names[j]) for i, j in np.argwhere(np.triu(cross))]


# ------------------------------------------------------------------- geometry


def test_overlap_matrix():
    centers = np.array([[0.0, 0.0], [5.0, 0.0], [30.0, 0.0]])
    sizes = np.array([[10.0, 10.0]] * 3)
    ov = overlap_matrix(centers, sizes, centers, sizes)
    assert ov[0, 1] and ov[1, 0]
    assert not ov[0, 2] and not ov[1, 2]
    apart = np.array([[0.0, 0.0], [10.5, 0.0]])
    two = np.array([[10.0, 10.0]] * 2)
    assert not overlap_matrix(apart, two, apart, two)[0, 1]
    assert overlap_matrix(apart, two, apart, two, pad=2.0)[0, 1]


def test_crossing_matrix():
    a = np.array([[0.0, 0.0], [0.0, 10.0], [100.0, 100.0]])
    p = np.array([[10.0, 10.0], [10.0, 0.0], [110.0, 100.0]])
    cross = crossing_matrix(a, p)
    assert cross[0, 1] and cross[1, 0]
    assert not cross[0, 2] and not cross[2, 2]
    parallel = crossing_matrix(
        np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([[5.0, 0.0], [5.0, 1.0]])
    )
    assert not parallel.any()


def test_wrap_angle():
    assert np.isclose(wrap_angle(3 * np.pi / 2), -np.pi / 2)
    assert np.isclose(wrap_angle(-3 * np.pi / 2), np.pi / 2)


def test_isotonic():
    assert np.allclose(isotonic([1, 3, 2, 2, 5]), [1, 7 / 3, 7 / 3, 7 / 3, 5])
    assert np.allclose(isotonic([3, 2, 1]), [2, 2, 2])
    assert np.allclose(isotonic([1, 2, 3]), [1, 2, 3])
    assert len(isotonic([])) == 0


def test_assignment_is_optimal():
    import itertools

    rng = np.random.default_rng(0)
    for n in (1, 2, 4, 6):
        for _ in range(15):
            cost = rng.uniform(size=(n, n))
            got = assign_min_length(cost)
            assert sorted(got) == list(range(n))
            best = min(
                sum(cost[i, perm[i]] for i in range(n)) for perm in itertools.permutations(range(n))
            )
            assert np.isclose(cost[np.arange(n), got].sum(), best)


def test_envelope_encloses_the_points():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(5000, 2)) * [300, 120]
    env = _Envelope(pts, np.zeros(2))
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert (env.radius(ang) >= r).mean() > 0.985


# ----------------------------------------------------------------------- ring


@pytest.mark.parametrize("style", ["callout", "numbered"])
def test_ring_has_no_overlaps_and_no_crossings(blobs, style):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    assert _overlaps(labels) == []
    assert _crossings(labels) == []


@pytest.mark.parametrize("style", ["callout", "numbered"])
def test_ring_labels_sit_outside_the_data(blobs, style):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    _, centers, sizes = label_boxes(labels)
    pts = data_to_px(labels.ax, coords)
    covered = 0
    for c, s in zip(centers, sizes, strict=False):
        inside = (np.abs(pts[:, 0] - c[0]) < s[0] / 2) & (np.abs(pts[:, 1] - c[1]) < s[1] / 2)
        covered += int(inside.sum())
    assert covered / len(pts) < 0.003


def test_ring_points_each_label_toward_its_cluster(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    center = (coords.min(axis=0) + coords.max(axis=0)) / 2
    for entry in labels.positions.values():
        to_anchor = np.subtract(entry["anchor"], center)
        to_label = np.subtract(entry["label"], center)
        assert np.dot(to_anchor, to_label) > 0
        assert np.hypot(*to_label) > np.hypot(*to_anchor)


def test_placement_is_deterministic(blobs):
    coords, groups = blobs
    for style in ("text", "callout", "numbered", "boxed"):
        a = lp.label_clusters(coords=coords, groups=groups, style=style)
        b = lp.label_clusters(coords=coords, groups=groups, style=style)
        assert a.positions == b.positions, style


def test_ring_layout_avoids_fixed_boxes():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(4000, 2)) * 100 + 500
    anchors = np.array([[560.0, 500.0], [570.0, 510.0], [565.0, 490.0]])
    sizes = np.array([[60.0, 14.0]] * 3)
    free, _ = ring_layout(anchors, sizes, points, gap=8, pad=3)
    blocked, _ = ring_layout(
        anchors, sizes, points, gap=8, pad=3, fixed_centers=free[:1], fixed_sizes=sizes[:1]
    )
    assert not overlap_matrix(blocked, sizes, free[:1], sizes[:1], 3).any()
    ov = overlap_matrix(blocked, sizes, blocked, sizes, 3)
    np.fill_diagonal(ov, False)
    assert not ov.any()


def test_ring_layout_handles_tiny_inputs():
    points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    none, _ = ring_layout(np.zeros((0, 2)), np.zeros((0, 2)), points, gap=5, pad=2)
    assert none.shape == (0, 2)
    one, _ = ring_layout(np.array([[5.0, 5.0]]), np.array([[20.0, 10.0]]), points, gap=5, pad=2)
    assert one.shape == (1, 2) and np.isfinite(one).all()
    same, _ = ring_layout(
        np.array([[5.0, 5.0]] * 4), np.array([[20.0, 10.0]] * 4), points, gap=5, pad=2
    )
    ov = overlap_matrix(same, np.array([[20.0, 10.0]] * 4), same, np.array([[20.0, 10.0]] * 4))
    np.fill_diagonal(ov, False)
    assert not ov.any()


@pytest.mark.parametrize("style", ["callout", "numbered"])
def test_many_clusters_are_placed_quickly(style):
    coords, groups = lp.datasets.blobs(45, 20000, seed=5)
    start = time.perf_counter()
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    assert time.perf_counter() - start < 10
    assert len(labels.positions) == 45
    assert _overlaps(labels) == []
    assert _crossings(labels) == []


def test_too_many_labels_warn_instead_of_hanging():
    coords, groups = lp.datasets.blobs(60, 12000, seed=5)
    start = time.perf_counter()
    with pytest.warns(lp.LabelpinWarning, match="still overlap"):
        labels = lp.label_clusters(
            coords=coords, groups=groups, style="numbered", figsize=(4.0, 3.0), legend=False
        )
    assert time.perf_counter() - start < 15
    assert len(labels.positions) == 60


def test_single_cluster():
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(200, 2))
    for style in ("text", "callout", "numbered", "boxed"):
        labels = lp.label_clusters(coords=coords, groups=["only"] * 200, style=style)
        assert np.isfinite(labels.positions["only"]["label"]).all()


# --------------------------------------------------------------------- anchor


@pytest.mark.parametrize("style", ["text", "boxed"])
def test_anchor_layout_leaves_free_labels_on_their_anchor(spread, style):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    for name, entry in labels.positions.items():
        assert np.allclose(entry["label"], entry["center"], atol=1e-3), name
    assert _overlaps(labels) == []


@pytest.mark.parametrize("style", ["text", "boxed"])
def test_anchor_layout_moves_only_colliding_labels(blobs, style):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    pos = labels.positions
    stayed = [n for n, e in pos.items() if np.allclose(e["label"], e["center"], atol=1e-3)]
    moved = [n for n in pos if n not in stayed]
    assert len(stayed) >= 12, "labels with room should stay on their cluster"
    assert len(moved) >= 3, "the crowded region should force some labels to move"
    assert _overlaps(labels) == []
    # Every label that moved was crowded out by a bigger cluster that kept its spot.
    counts = {n: int((groups == n).sum()) for n in pos}
    size = {lab.name: np.array(labels._size(lab)) for lab in labels._shown()}
    home = {n: data_to_px(labels.ax, [pos[n]["center"]])[0] for n in pos}
    for m in moved:
        blockers = [
            s
            for s in stayed
            if counts[s] >= counts[m]
            and overlap_matrix(home[m], size[m], home[s], size[s], pad=5.0)[0, 0]
        ]
        assert blockers, f"{m} moved although nothing bigger was in its way"


def test_numbers_can_sit_on_the_clusters(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered", layout="anchor")
    for entry in labels.positions.values():
        assert np.allclose(entry["label"], entry["center"], atol=1e-3)
    assert labels.legend_artist is not None


# ----------------------------------------------------------------------- near


def test_near_layout_puts_labels_beside_their_cluster(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout", layout="near")
    span = np.hypot(*(coords.max(axis=0) - coords.min(axis=0)))
    for name, entry in labels.positions.items():
        dist = np.hypot(*np.subtract(entry["label"], entry["anchor"]))
        assert 0 < dist < 0.45 * span, name
    assert _overlaps(labels) == []


# ---------------------------------------------------------------------- reset


def test_reset_everything_reproduces_the_first_layout(blobs):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    first = labels.positions
    labels.move("Cell type 3", label=(0.0, 0.0), anchor=(1.0, 1.0))
    labels.move("Cell type 9", label=(5.0, 5.0))
    labels.reset()
    assert labels.positions == first


def test_reset_some_keeps_the_others_and_avoids_them(blobs):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    before = labels.positions
    labels.move("Cell type 3", label=(0.0, 0.0), anchor=(1.0, 1.0))
    labels.reset(["Cell type 3", "Cell type 9"])
    after = labels.positions
    for name in labels.names:
        if name not in ("Cell type 3", "Cell type 9"):
            assert after[name] == before[name], name
    assert after["Cell type 3"]["anchor"] == after["Cell type 3"]["center"]
    assert _overlaps(labels) == []
    labels.reset("Cell type 3")
    assert _overlaps(labels) == []


def test_hidden_labels_are_placed_when_shown_again(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    labels.set("alpha", visible=False)
    labels._labels["alpha"].pos = None
    labels.set("alpha", visible=True)
    assert "alpha" in labels.positions
    assert _overlaps(labels) == []


# ------------------------------------------------------- small figures, limits


def _long_names(n_clusters: int = 6):
    coords, groups = lp.datasets.blobs(n_clusters, 3000, seed=2)
    names = {f"Cell type {i + 1}": f"Longer cluster name {i + 1}" for i in range(n_clusters)}
    return coords, np.array([names[g] for g in groups], dtype=object)


def test_wide_callouts_fall_back_to_near_on_a_small_figure():
    import matplotlib.pyplot as plt

    coords, groups = _long_names()
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.scatter(coords[:, 0], coords[:, 1], s=1)
    base = np.array(ax.get_xlim())
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout")
    span = np.diff(base)[0]
    assert np.diff(ax.get_xlim())[0] < 1.3 * span, "the data must not be squeezed"
    for entry in labels.positions.values():
        assert base[0] - 0.2 * span < entry["label"][0] < base[1] + 0.2 * span


def test_forced_ring_with_wide_labels_warns_and_stays_bounded():
    import matplotlib.pyplot as plt

    coords, groups = _long_names()
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.scatter(coords[:, 0], coords[:, 1], s=1)
    span = np.diff(ax.get_xlim())[0]
    with pytest.warns(lp.LabelpinWarning, match="data was shrunk"):
        labels = lp.label_clusters(
            coords=coords, groups=groups, ax=ax, style="callout", layout="ring"
        )
    assert np.diff(ax.get_xlim())[0] <= lp.ClusterLabels.MAX_GROWTH * span * 1.001
    assert _crossings(labels) == []


def test_numbers_fit_on_a_small_figure():
    import matplotlib.pyplot as plt

    coords, groups = lp.datasets.blobs(12, 3000, seed=1)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.scatter(coords[:, 0], coords[:, 1], s=1)
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered", legend=False)
    assert _overlaps(labels) == []
    assert _crossings(labels) == []


def test_solve_axis():
    solve = lp.ClusterLabels._solve_axis
    assert solve([0.0, 10.0], np.array([]), np.array([]), 500.0) == ([0.0, 10.0], True)
    assert solve([0.0, 10.0], np.array([5.0]), np.array([20.0]), 500.0) == ([0.0, 10.0], True)
    # One label centered on each edge, 50 px half width, on a 500 px axis.
    (lo, hi), fits = solve([0.0, 10.0], np.array([0.0, 10.0]), np.array([50.0, 50.0]), 500.0)
    k = (hi - lo) / 500.0
    assert fits
    assert np.isclose(lo, 0.0 - 50.0 * k) and np.isclose(hi, 10.0 + 50.0 * k)
    assert np.isclose(hi - lo, 12.5)
    # Labels wider than the axis can never fit. Growth stops at the cap.
    (lo, hi), fits = solve([0.0, 10.0], np.array([0.0, 10.0]), np.array([300.0, 300.0]), 500.0)
    assert not fits
    assert np.isclose(hi - lo, 10.0 * lp.ClusterLabels.MAX_GROWTH)
    assert np.isclose(-lo, hi - 10.0)
