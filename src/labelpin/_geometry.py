"""Small display-space helpers. Everything here works in pixels."""

from __future__ import annotations

import numpy as np


def get_renderer(fig):
    """Return a renderer that can measure text for ``fig``."""
    canvas = fig.canvas
    if hasattr(canvas, "get_renderer"):
        return canvas.get_renderer()
    return fig._get_renderer()


def data_to_px(ax, xy) -> np.ndarray:
    """Data coordinates to display pixels."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return ax.transData.transform(xy)


def px_to_data(ax, xy) -> np.ndarray:
    """Display pixels to data coordinates."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return ax.transData.inverted().transform(xy)


def wrap_angle(a):
    """Wrap angles to the interval from -pi to pi."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def overlap_matrix(c1, s1, c2, s2, pad: float = 0.0) -> np.ndarray:
    """Boolean matrix saying which boxes of set 1 overlap which boxes of set 2.

    Boxes are given by centers ``c`` and full sizes ``s``.
    """
    c1 = np.asarray(c1, dtype=float).reshape(-1, 2)
    c2 = np.asarray(c2, dtype=float).reshape(-1, 2)
    s1 = np.asarray(s1, dtype=float).reshape(-1, 2)
    s2 = np.asarray(s2, dtype=float).reshape(-1, 2)
    dx = np.abs(c1[:, None, 0] - c2[None, :, 0])
    dy = np.abs(c1[:, None, 1] - c2[None, :, 1])
    lim_x = (s1[:, None, 0] + s2[None, :, 0]) / 2 + pad
    lim_y = (s1[:, None, 1] + s2[None, :, 1]) / 2 + pad
    return (dx < lim_x) & (dy < lim_y)


def crossing_matrix(a, p) -> np.ndarray:
    """Boolean matrix saying which segments ``a[i] -> p[i]`` properly cross each other."""
    a = np.asarray(a, dtype=float)
    p = np.asarray(p, dtype=float)

    def orient(o, q, r):
        return (q[..., 0] - o[..., 0]) * (r[..., 1] - o[..., 1]) - (q[..., 1] - o[..., 1]) * (
            r[..., 0] - o[..., 0]
        )

    ai, pi = a[:, None, :], p[:, None, :]
    aj, pj = a[None, :, :], p[None, :, :]
    d1 = orient(ai, pi, aj)
    d2 = orient(ai, pi, pj)
    d3 = orient(aj, pj, ai)
    d4 = orient(aj, pj, pi)
    cross = (d1 * d2 < 0) & (d3 * d4 < 0)
    np.fill_diagonal(cross, False)
    return cross


def point_in_box(pt, center, size, pad: float = 0.0) -> bool:
    """True when ``pt`` lies inside the box, grown by ``pad`` on every side."""
    return bool(
        abs(pt[0] - center[0]) <= size[0] / 2 + pad and abs(pt[1] - center[1]) <= size[1] / 2 + pad
    )
