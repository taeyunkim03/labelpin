"""Helpers for saving figures."""

from __future__ import annotations

from matplotlib.collections import PathCollection


def rasterize_points(ax, min_points: int = 2000) -> list:
    """Rasterize the large scatter collections on ``ax``.

    A UMAP with 100,000 cells makes a PDF that is heavy and slow to open when
    every point is a vector shape. Rasterizing the points avoids that, while
    labels, lines and text stay vector.

    Parameters
    ----------
    ax
        Axes to look at.
    min_points
        Collections with fewer points are left alone.

    Returns
    -------
    The collections that were switched to rasterized.
    """
    touched = []
    for coll in ax.collections:
        if not isinstance(coll, PathCollection):
            continue
        if coll.get_rasterized():
            continue
        if len(coll.get_offsets()) >= min_points:
            coll.set_rasterized(True)
            touched.append(coll)
    return touched
