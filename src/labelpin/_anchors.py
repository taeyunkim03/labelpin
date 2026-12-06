"""Anchor points. An anchor is where a leader line points, or where an on-cluster label sits."""

from __future__ import annotations

import numpy as np

ANCHOR_METHODS = ("median", "centroid", "densest")


def _densest_point(pts: np.ndarray, max_points: int = 2000) -> np.ndarray:
    """Return an actual point from the densest part of ``pts``.

    Density is judged by the distance to the k-th nearest neighbor, so the
    result always lies on real cells. That holds even for curved or split
    clusters, where the median can land in empty space.
    """
    m = len(pts)
    if m <= 2:
        return pts[0]
    if m > max_points:
        idx = np.unique(np.linspace(0, m - 1, max_points).round().astype(int))
        sub = pts[idx]
    else:
        sub = pts
    n = len(sub)
    k = int(np.clip(round(0.05 * n), 5, 100))
    k = min(k, n - 1)
    sq = (sub**2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (sub @ sub.T)
    kth = np.partition(d2, k, axis=1)[:, k]
    return sub[int(np.argmin(kth))]


def compute_anchors(
    coords: np.ndarray, codes: np.ndarray, n_groups: int, method: str = "median"
) -> np.ndarray:
    """Compute one anchor per group.

    Parameters
    ----------
    coords
        Embedding coordinates with shape ``(n, 2)``.
    codes
        Integer group code per cell. Negative codes are ignored.
    n_groups
        Number of groups.
    method
        ``"median"`` (per-axis median), ``"centroid"`` (mean) or ``"densest"``
        (a real cell in the densest part of the group).

    Returns
    -------
    Array with shape ``(n_groups, 2)``.
    """
    if method not in ANCHOR_METHODS:
        raise ValueError(f"anchor must be one of {ANCHOR_METHODS}. Got {method!r}.")
    out = np.full((n_groups, 2), np.nan)
    valid = codes >= 0
    order = np.argsort(codes[valid], kind="stable")
    sorted_codes = codes[valid][order]
    sorted_xy = coords[valid][order]
    bounds = np.searchsorted(sorted_codes, np.arange(n_groups + 1))
    for g in range(n_groups):
        pts = sorted_xy[bounds[g] : bounds[g + 1]]
        if len(pts) == 0:
            continue
        if method == "median":
            out[g] = np.median(pts, axis=0)
        elif method == "centroid":
            out[g] = pts.mean(axis=0)
        else:
            out[g] = _densest_point(pts)
    return out
