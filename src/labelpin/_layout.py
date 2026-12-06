"""Automatic label placement.

Three layouts are available.

``ring``
    Labels sit just outside the data, each roughly in the direction of its
    cluster, and are spread apart until none overlap. Slots are then swapped
    to remove crossing leader lines.
``anchor``
    Labels sit on their anchor. Labels that would overlap a more important
    label are handed to textalloc, which finds a free spot nearby.
``near``
    Every label is handed to textalloc, which places it close to its cluster
    but off the points.

All functions take and return display pixels. The caller converts to data
coordinates.
"""

from __future__ import annotations

import numpy as np

from ._geometry import crossing_matrix, overlap_matrix, wrap_angle

LAYOUTS = ("ring", "anchor", "near")


class _Envelope:
    """Star-shaped outline of a point cloud, seen from ``center``."""

    def __init__(self, pts: np.ndarray, center: np.ndarray, nbins: int = 120, q: float = 99.7):
        d = pts - center
        r = np.hypot(d[:, 0], d[:, 1])
        a = np.arctan2(d[:, 1], d[:, 0])
        b = np.floor((a + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
        order = np.argsort(b, kind="stable")
        b_sorted, r_sorted = b[order], r[order]
        bounds = np.searchsorted(b_sorted, np.arange(nbins + 1))
        rad = np.full(nbins, np.nan)
        for i in range(nbins):
            seg = r_sorted[bounds[i] : bounds[i + 1]]
            if len(seg):
                rad[i] = np.percentile(seg, q)
        ang = (np.arange(nbins) + 0.5) / nbins * 2 * np.pi - np.pi
        have = ~np.isnan(rad)
        if not have.any():
            rad[:] = 1.0
        elif not have.all():
            rad[~have] = np.interp(ang[~have], ang[have], rad[have], period=2 * np.pi)
        w = max(1, nbins // 30)
        widened = np.max([np.roll(rad, s) for s in range(-w, w + 1)], axis=0)
        k = 2 * w + 1
        smooth = np.mean([np.roll(widened, s) for s in range(-(k // 2), k // 2 + 1)], axis=0)
        self._ang = ang
        self._rad = np.maximum(smooth, rad)

    def radius(self, theta: np.ndarray, half_width: np.ndarray | float = 0.0) -> np.ndarray:
        """Largest outline radius within ``half_width`` radians of each ``theta``."""
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        hw = np.broadcast_to(np.asarray(half_width, dtype=float), theta.shape)
        offsets = np.linspace(-1.0, 1.0, 7)
        samples = theta[:, None] + offsets[None, :] * hw[:, None]
        vals = np.interp(wrap_angle(samples), self._ang, self._rad, period=2 * np.pi)
        return vals.max(axis=1)


def isotonic(y: np.ndarray) -> np.ndarray:
    """Closest non-decreasing sequence to ``y`` in the least squares sense."""
    vals: list[float] = []
    wts: list[int] = []
    for v in np.asarray(y, dtype=float):
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            merged = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:] = [merged]
            wts[-2:] = [w]
    return np.repeat(vals, wts)


def assign_min_length(cost: np.ndarray) -> np.ndarray:
    """Solve the assignment problem. Returns the column chosen for each row.

    This is the Hungarian algorithm. It is used to match anchors with label
    slots so that leader lines stay short.
    """
    cost = np.asarray(cost, dtype=float)
    n = cost.shape[0]
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    match = np.zeros(n + 1, dtype=int)  # match[j] is the row assigned to column j
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[match[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while True:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
            if j0 == 0:
                break
    out = np.zeros(n, dtype=int)
    out[match[1:] - 1] = np.arange(n)
    return out


#: How far outside the data the ring may be pushed, as multiples of ``gap``.
RING_LEVELS = (1.0, 2.2, 3.6, 5.2, 7.0)


def ring_layout(
    anchors: np.ndarray,
    sizes: np.ndarray,
    points: np.ndarray,
    *,
    gap: float,
    pad: float,
    fixed_centers: np.ndarray | None = None,
    fixed_sizes: np.ndarray | None = None,
    min_level: int = 0,
    max_level: int | None = None,
    max_iter: int = 150,
) -> tuple[np.ndarray, int]:
    """Place labels on a ring around the data.

    Each label starts in the direction of its cluster. Labels are then spread
    along the ring, moving as little as possible, until none overlap. If they
    do not fit, the ring is moved further out. Last, labels trade places so
    that leader lines are short and do not cross.

    Parameters
    ----------
    anchors
        Anchor of each label, shape ``(k, 2)``.
    sizes
        Width and height of each label box, shape ``(k, 2)``.
    points
        The scatter points, used to find the outline of the data.
    gap
        Space between the data outline and the labels.
    pad
        Minimum space between two labels.
    fixed_centers, fixed_sizes
        Boxes of labels that already have a position and must be avoided.
    min_level
        Do not use a ring closer than this entry of ``RING_LEVELS``.
    max_level
        Do not use a ring further out than this entry of ``RING_LEVELS``.

    Returns
    -------
    centers
        Label centers with shape ``(k, 2)``.
    level
        The entry of ``RING_LEVELS`` that was used.
    """
    anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
    sizes = np.asarray(sizes, dtype=float).reshape(-1, 2)
    k = len(anchors)
    if k == 0:
        return np.zeros((0, 2)), min_level
    if len(points) > 50000:
        points = points[:: len(points) // 50000 + 1]
    lo = np.percentile(points, 0.5, axis=0)
    hi = np.percentile(points, 99.5, axis=0)
    center = (lo + hi) / 2
    env = _Envelope(points, center)
    half = sizes / 2
    mean_radius = max(float(env.radius(np.linspace(-np.pi, np.pi, 60)).mean()), 1.0)
    # Angle a label covers as seen from the center. Capped so that long thin data
    # does not push every label out to the distance of its far end.
    half_angle = np.minimum(np.arctan2(half.max(axis=1), mean_radius), np.deg2rad(20))
    step = float(np.clip(0.25 * 2 * half.min() / mean_radius, np.deg2rad(0.3), np.deg2rad(2.5)))
    idx = np.arange(k)
    uniform = bool(np.allclose(sizes, sizes[0]))

    have_fixed = fixed_centers is not None and len(fixed_centers) > 0
    if have_fixed:
        fixed_centers = np.asarray(fixed_centers, dtype=float).reshape(-1, 2)
        fixed_sizes = np.asarray(fixed_sizes, dtype=float).reshape(-1, 2)
        fd = fixed_centers - center
        fixed_theta = np.arctan2(fd[:, 1], fd[:, 0])

    # Wide labels stack neatly at the left and right of the plot but take a lot
    # of room above and below it. Lean their direction toward the sides.
    aspect = float(np.mean(sizes[:, 0] / np.maximum(sizes[:, 1], 1e-9)))
    side_bias = float(np.clip(np.sqrt(aspect), 1.0, 2.5))
    d = anchors - center
    desired = np.arctan2(d[:, 1], d[:, 0] * side_bias) + 1e-6 * idx

    def positions(theta: np.ndarray, offset: float) -> np.ndarray:
        u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        r = env.radius(theta, half_angle)
        support = np.abs(u[:, 0]) * half[:, 0] + np.abs(u[:, 1]) * half[:, 1]
        return center + (r + offset + support)[:, None] * u

    def separate(theta: np.ndarray, offset: float) -> tuple[np.ndarray, bool]:
        theta = theta.copy()
        for _ in range(max_iter):
            pos = positions(theta, offset)
            ov = overlap_matrix(pos, sizes, pos, sizes, pad)
            np.fill_diagonal(ov, False)
            any_overlap = bool(ov.any())
            push = np.zeros(k)
            if any_overlap:
                delta = wrap_angle(theta[None, :] - theta[:, None])
                sign = np.sign(delta)
                tie = sign == 0
                sign[tie] = np.sign(idx[None, :] - idx[:, None])[tie]
                push = -(ov * sign).sum(axis=1).astype(float)
            if have_fixed:
                ovf = overlap_matrix(pos, sizes, fixed_centers, fixed_sizes, pad)
                if ovf.any():
                    any_overlap = True
                    sf = np.sign(wrap_angle(fixed_theta[None, :] - theta[:, None]))
                    sf[sf == 0] = 1.0
                    push -= (ovf * sf).sum(axis=1)
            if not any_overlap:
                return theta, True
            theta = theta + step * np.clip(push, -1.0, 1.0)
        return theta, False

    def spread(offset: float) -> tuple[np.ndarray, bool]:
        """Spread labels along the ring so neighbors have room, moving them as little as
        possible. Works on arc length, where this is an isotonic regression."""
        m = 720
        phi = np.linspace(-np.pi, np.pi, m + 1)
        u = np.stack([np.cos(phi), np.sin(phi)], axis=1)
        curve = (env.radius(phi) + offset + float(half.mean()))[:, None] * u
        seg = np.hypot(*np.diff(curve, axis=0).T)
        seg = np.maximum(seg, 1e-9)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total = arc[-1]
        tangent = np.abs(np.diff(curve, axis=0)) / seg[:, None]

        wanted = np.interp(wrap_angle(desired), phi, arc)
        order = np.argsort(wanted, kind="stable")
        sorted_s = wanted[order]
        gaps = np.diff(np.concatenate([sorted_s, [sorted_s[0] + total]]))
        cut = int(np.argmax(gaps))
        order = np.roll(order, -(cut + 1))
        sorted_s = np.roll(sorted_s, -(cut + 1))
        sorted_s = np.where(sorted_s < sorted_s[0], sorted_s + total, sorted_s)
        start = sorted_s[0] - gaps[cut] / 2
        w, h = sizes[order, 0], sizes[order, 1]

        s = sorted_s.copy()
        fits = True
        for _ in range(4):
            seg_idx = np.clip(np.searchsorted(arc, s % total, side="right") - 1, 0, m - 1)
            extent = tangent[seg_idx, 0] * w + tangent[seg_idx, 1] * h
            need = (extent[:-1] + extent[1:]) / 2 + pad
            offsets = np.concatenate([[0.0], np.cumsum(need)])
            wrap_need = (extent[-1] + extent[0]) / 2 + pad
            fits = offsets[-1] + wrap_need <= total
            if fits:
                lo = start + (extent[0] + pad) / 2
                hi = start + total - (extent[-1] + pad) / 2 - offsets[-1]
                s = np.clip(isotonic(sorted_s - offsets), lo, hi) + offsets
            else:
                s = start + (offsets + extent[0] / 2) * total / (offsets[-1] + wrap_need)
        theta = np.empty(k)
        theta[order] = np.interp(s % total, arc, phi)
        return theta, fits

    last = len(RING_LEVELS) - 1
    if max_level is not None:
        last = min(max(max_level, 0), last)
    first = min(max(min_level, 0), last)
    level = first
    theta = desired
    for level in range(first, last + 1):
        offset = gap * RING_LEVELS[level]
        theta, fits = spread(offset)
        if not fits and level < last:
            continue
        theta, ok = separate(theta, offset)
        if ok:
            break
    offset = gap * RING_LEVELS[level]

    # Let labels trade places. Matching on squared length keeps any single line from
    # getting very long. Swapping the ends of two crossing lines always shortens
    # their total length, so the uncrossing loop below must come to an end.
    slots = positions(theta, offset)
    cost = (anchors[:, None, 0] - slots[None, :, 0]) ** 2 + (
        anchors[:, None, 1] - slots[None, :, 1]
    ) ** 2
    perm = assign_min_length(cost)
    theta = theta[perm]
    for _ in range(3):
        if not uniform:
            # Labels of different sizes changed places, so spacing needs another pass.
            theta, _ = separate(theta, offset)
        swapped = False
        for _ in range(4 * k * k):
            pairs = np.argwhere(np.triu(crossing_matrix(anchors, positions(theta, offset))))
            if len(pairs) == 0:
                break
            i, j = pairs[0]
            theta[[i, j]] = theta[[j, i]]
            swapped = True
        if not swapped:
            break
    if not uniform:
        theta, _ = separate(theta, offset)

    return positions(theta, offset), level


def _scratch_axes(ax):
    """A blank axes with the same pixel geometry as ``ax``."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = ax.figure
    scratch = Figure(figsize=fig.get_size_inches(), dpi=fig.dpi)
    FigureCanvasAgg(scratch)
    sax = scratch.add_axes(ax.get_position().bounds)
    sax.set_xlim(ax.get_xlim())
    sax.set_ylim(ax.get_ylim())
    return sax


def _box_obstacles(ax, centers: np.ndarray, sizes: np.ndarray):
    """Line obstacles covering each box, in data coordinates, for textalloc."""
    inv = ax.transData.inverted()
    xs, ys = [], []
    for (cx, cy), (w, h) in zip(centers, sizes, strict=False):
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        paths = [
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
            [(x0, y0), (x1, y1)],
            [(x0, y1), (x1, y0)],
            [(x0, cy), (x1, cy)],
        ]
        for path in paths:
            data = inv.transform(np.asarray(path, dtype=float))
            xs.append(data[:, 0])
            ys.append(data[:, 1])
    return xs, ys


def textalloc_layout(
    ax,
    anchors: np.ndarray,
    texts: list[str],
    fontsizes: list[float],
    *,
    obstacle_centers: np.ndarray | None = None,
    obstacle_sizes: np.ndarray | None = None,
    points: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    pad: float = 0.0,
    margin: float = 0.008,
    min_distance: float = 0.012,
    max_distance: float = 0.2,
    avoid_lines: bool = False,
) -> np.ndarray:
    """Ask textalloc for free spots near each anchor. Returns centers in pixels.

    textalloc only knows the bare text. ``sizes`` gives the real size of each
    label, including its box, outline or circle, so the spacing can make up
    the difference.
    """
    import textalloc as ta
    from matplotlib.text import Text

    anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
    if len(anchors) == 0:
        return np.zeros((0, 2))
    sax = _scratch_axes(ax)
    inv = sax.transData.inverted()
    xy = inv.transform(anchors)
    kwargs: dict = {}
    if sizes is not None:
        renderer = sax.figure.canvas.get_renderer()
        grow = 0.0
        for text, fontsize, size in zip(texts, fontsizes, np.asarray(sizes), strict=True):
            probe = Text(0, 0, text, fontsize=fontsize)
            probe.set_figure(sax.figure)
            bb = probe.get_window_extent(renderer)
            grow = max(grow, size[0] - bb.width, size[1] - bb.height)
        width = max(float(sax.get_window_extent().width), 1.0)
        margin = max(margin, (pad + grow) / width)
    if obstacle_centers is not None and len(obstacle_centers):
        kwargs["x_lines"], kwargs["y_lines"] = _box_obstacles(sax, obstacle_centers, obstacle_sizes)
    if points is not None and len(points):
        pts = inv.transform(points)
        kwargs["x_scatter"], kwargs["y_scatter"] = pts[:, 0], pts[:, 1]
    result_xy, _, _, _ = ta.allocate(
        sax,
        xy[:, 0],
        xy[:, 1],
        list(texts),
        textsize=[float(f) for f in fontsizes],
        margin=margin,
        min_distance=min_distance,
        max_distance=max_distance,
        # textalloc only tracks label lines when it draws them. The scratch
        # figure is thrown away, so drawing them costs nothing.
        draw_lines=avoid_lines,
        draw_all=True,
        avoid_label_lines_overlap=avoid_lines,
        avoid_crossing_label_lines=avoid_lines,
        auto_ha=False,
        ha="center",
        va="center",
        verbose=False,
        **kwargs,
    )
    out = np.array([[r[0], r[1]] for r in result_xy], dtype=float)
    return sax.transData.transform(out)


def anchor_layout(
    ax,
    anchors: np.ndarray,
    sizes: np.ndarray,
    texts: list[str],
    fontsizes: list[float],
    priority: np.ndarray,
    *,
    pad: float,
    fixed_centers: np.ndarray | None = None,
    fixed_sizes: np.ndarray | None = None,
) -> np.ndarray:
    """Put labels on their anchors and move only the ones that would overlap.

    Labels are considered in order of ``priority`` (highest first). A label
    that overlaps an already accepted one is moved by textalloc.
    """
    anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
    sizes = np.asarray(sizes, dtype=float).reshape(-1, 2)
    k = len(anchors)
    centers = anchors.copy()
    kept_c = [] if fixed_centers is None else [np.asarray(c, float) for c in fixed_centers]
    kept_s = [] if fixed_sizes is None else [np.asarray(s, float) for s in fixed_sizes]
    movers: list[int] = []
    for i in np.argsort(-np.asarray(priority, dtype=float), kind="stable"):
        if kept_c and overlap_matrix(anchors[i], sizes[i], kept_c, kept_s, pad).any():
            movers.append(int(i))
        else:
            kept_c.append(anchors[i])
            kept_s.append(sizes[i])
    # Give labels that found no free spot nearby a wider search on later passes.
    for reach in (0.25, 0.5, 0.9):
        if not movers:
            break
        placed = textalloc_layout(
            ax,
            anchors[movers],
            [texts[i] for i in movers],
            [fontsizes[i] for i in movers],
            obstacle_centers=np.asarray(kept_c),
            obstacle_sizes=np.asarray(kept_s) + pad,
            sizes=sizes[movers],
            pad=pad,
            min_distance=0.0,
            max_distance=reach,
        )
        still: list[int] = []
        for i, c in zip(movers, placed, strict=True):
            centers[i] = c
            if overlap_matrix(c, sizes[i], kept_c, kept_s, pad * 0.5).any():
                still.append(i)
            else:
                kept_c.append(c)
                kept_s.append(sizes[i])
        movers = still
    assert len(centers) == k
    return centers


def near_layout(
    ax,
    anchors: np.ndarray,
    texts: list[str],
    fontsizes: list[float],
    points: np.ndarray,
    *,
    sizes: np.ndarray | None = None,
    pad: float = 0.0,
    fixed_centers: np.ndarray | None = None,
    fixed_sizes: np.ndarray | None = None,
    max_points: int = 3000,
) -> np.ndarray:
    """Place every label near its cluster but off the points, using textalloc."""
    if len(points) > max_points:
        idx = np.unique(np.linspace(0, len(points) - 1, max_points).round().astype(int))
        points = points[idx]
    return textalloc_layout(
        ax,
        anchors,
        texts,
        fontsizes,
        obstacle_centers=fixed_centers,
        obstacle_sizes=fixed_sizes,
        points=points,
        sizes=sizes,
        pad=pad,
        min_distance=0.01,
        max_distance=0.3,
        avoid_lines=True,
    )
