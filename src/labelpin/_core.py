"""The public entry point and the object it returns."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.colors import to_hex

from . import _store
from ._anchors import ANCHOR_METHODS, compute_anchors
from ._geometry import data_to_px, get_renderer, overlap_matrix, point_in_box, px_to_data
from ._inputs import Inputs, resolve_inputs
from ._layout import LAYOUTS, RING_LEVELS, anchor_layout, near_layout, ring_layout
from ._store import LabelpinWarning
from ._styles import (
    DEFAULT_LAYOUT,
    DEFAULT_LEADER,
    DOT_STYLES,
    STYLES,
    LabelSpec,
    Look,
    NumberHandle,
    NumberHandler,
    draw_label,
    legend_handle_length,
    measure,
    resolve_colors,
)

ON_MISMATCH = ("warn", "reset", "relative")
_UNSET: Any = object()


@dataclass
class _Label:
    name: str
    index: int
    number: int
    color: str
    count: int
    center: np.ndarray
    pos: np.ndarray | None = None
    anchor: np.ndarray | None = None
    style: str | None = None
    text: str | None = None
    fontsize: float | None = None
    visible: bool | None = None
    pinned: bool = False
    artists: list = field(default_factory=list)


def _root_figure(ax):
    try:
        return ax.get_figure(root=True)
    except TypeError:  # matplotlib < 3.9
        fig = ax.figure
        return getattr(fig, "figure", fig) or fig


def _short_list(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(repr(n) for n in names[:limit])
    if len(names) > limit:
        shown += f" and {len(names) - limit} more"
    return shown


def _background(ax) -> str:
    """Color behind the labels. A see-through axes shows the figure color."""
    for owner in (ax, _root_figure(ax)):
        r, g, b, alpha = owner.get_facecolor()
        if alpha > 0:
            return to_hex((r, g, b))
    return "#ffffff"


def _drop_inline_snapshot(fig) -> None:
    """Keep the inline backend from printing a static copy of ``fig``.

    The inline backend shows every open pyplot figure when a cell ends. Under a
    live editor that copy is out of date after the first drag, so the figure is
    taken off pyplot's list. The figure object itself stays fully usable. Other
    backends are left alone, because closing would destroy their window.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    if "inline" not in matplotlib.get_backend().lower():
        return
    number = getattr(fig, "number", None)
    if number is not None and plt.fignum_exists(number):
        plt.close(fig)


class ClusterLabels:
    """Cluster labels drawn on one axes.

    Create one with :func:`label_clusters`. The object keeps track of where
    every label sits, redraws them when something changes, and writes the
    positions file.

    Attributes
    ----------
    ax
        The axes the labels are drawn on.
    fig
        The figure that holds ``ax``.
    names
        Cluster names in display order.
    path
        Path of the positions file, or ``None``.
    report
        What happened when the positions file was read. A dict with the keys
        ``new``, ``moved``, ``orphans`` and ``restyled``, each a list of
        cluster names. ``restyled`` holds the labels that were placed again
        because the style or layout is not the one the file was saved with.
    """

    def __init__(
        self,
        ax,
        inputs: Inputs,
        *,
        style: str,
        anchor: str,
        layout: str | None,
        leader: bool | None,
        anchor_dot: bool | None,
        look: Look,
        numbers: dict[str, int] | None,
        path: str | os.PathLike | None,
        autosave: bool,
        expand_limits: bool,
        legend: bool | None,
        legend_kwargs: dict[str, Any] | None,
    ):
        self.ax = ax
        self.fig = _root_figure(ax)
        self.path = None if path is None else os.fspath(path)
        self.autosave = autosave
        self.report: dict[str, list[str]] = {
            "new": [],
            "moved": [],
            "orphans": [],
            "restyled": [],
        }
        self._inputs = inputs
        self._style = style
        self._anchor_method = anchor
        self._layout = layout
        self._leader = leader
        self._anchor_dot = anchor_dot
        self._look = look
        self._expand = expand_limits
        self._legend_on = legend
        self._legend_kwargs = dict(legend_kwargs or {})
        self._legend = None
        self._legend_keys: list = []
        self._legend_sig: Any = None
        self._orphans: dict[str, dict[str, Any]] = {}
        self._labels_fit = True
        self._size_cache: dict[tuple, tuple[float, float]] = {}

        coords, codes = inputs.coords, inputs.codes
        valid = codes >= 0
        self._fingerprint = _store.fingerprint(coords)
        self._decimals = _store.coord_decimals(coords)
        finite = coords[np.isfinite(coords).all(axis=1)]
        self._span = np.maximum(finite.max(axis=0) - finite.min(axis=0), 1e-12)
        pts = coords[valid]
        if len(pts) > 20000:
            idx = np.unique(np.linspace(0, len(pts) - 1, 20000).round().astype(int))
            pts = pts[idx]
        self._points = pts

        centers = compute_anchors(coords, codes, len(inputs.names), anchor)
        counts = np.bincount(codes[valid], minlength=len(inputs.names))
        numbers = dict(numbers or {})
        self._labels: dict[str, _Label] = {}
        for i, name in enumerate(inputs.names):
            self._labels[name] = _Label(
                name=name,
                index=i,
                number=int(numbers.get(name, i + 1)),
                color=inputs.colors[i],
                count=int(counts[i]),
                center=centers[i],
            )
        self._base_xlim = tuple(ax.get_xlim())
        self._base_ylim = tuple(ax.get_ylim())
        if not hasattr(ax, "_labelpin_sets"):
            ax._labelpin_sets = []
        ax._labelpin_sets.append(self)

    # ------------------------------------------------------------------ basics

    @property
    def names(self) -> list[str]:
        """Cluster names in display order."""
        return list(self._labels)

    @property
    def style(self) -> str:
        """The default label style."""
        return self._style

    @property
    def positions(self) -> dict[str, dict[str, tuple[float, float]]]:
        """Current coordinates of every label, in data units.

        Each entry has ``label`` (the center of the label), ``anchor`` (where
        its leader line points) and ``center`` (the computed cluster anchor).
        """
        out = {}
        for name, lab in self._labels.items():
            if lab.pos is None:
                continue
            a = self._anchor_of(lab)
            out[name] = {
                "label": (float(lab.pos[0]), float(lab.pos[1])),
                "anchor": (float(a[0]), float(a[1])),
                "center": (float(lab.center[0]), float(lab.center[1])),
            }
        return out

    @property
    def pinned(self) -> list[str]:
        """Names of the labels you moved by hand.

        A pinned label keeps its position when the style or layout changes.
        All other labels are placed again in that case. ``reset()`` unpins.
        """
        return [name for name, lab in self._labels.items() if lab.pinned]

    @property
    def legend_artist(self):
        """The numbered legend, or ``None`` when there is none."""
        return self._legend

    def __repr__(self) -> str:
        where = f", positions={self.path!r}" if self.path else ""
        return f"<ClusterLabels: {len(self._labels)} labels, style={self._style!r}{where}>"

    def _get(self, name: str) -> _Label:
        try:
            return self._labels[name]
        except KeyError:
            raise KeyError(
                f"No cluster named {name!r}. Known names are {_short_list(self.names, 8)}."
            ) from None

    def _style_of(self, lab: _Label) -> str:
        return lab.style or self._style

    def _text_of(self, lab: _Label) -> str:
        return lab.name if lab.text is None else lab.text

    def _fontsize_of(self, lab: _Label) -> float:
        return self._look.fontsize if lab.fontsize is None else lab.fontsize

    def _visible_of(self, lab: _Label) -> bool:
        return True if lab.visible is None else lab.visible

    def _anchor_of(self, lab: _Label) -> np.ndarray:
        return lab.center if lab.anchor is None else lab.anchor

    def _layout_of(self, lab: _Label) -> str:
        return self._layout or DEFAULT_LAYOUT[self._style_of(lab)]

    def _ndigits(self) -> int:
        nums = [lab.number for lab in self._labels.values() if self._style_of(lab) == "numbered"]
        return len(str(max(nums))) if nums else 1

    # ---------------------------------------------------------------- geometry

    def _sync(self) -> None:
        """Settle the figure layout so pixel geometry is current.

        Constrained layout can take two passes to settle, so repeat until the
        axes stop moving.
        """
        previous = None
        for _ in range(4):
            self.fig.draw_without_rendering()
            current = np.array(self.ax.get_position().bounds)
            if previous is not None and np.allclose(previous, current, atol=1e-9):
                break
            previous = current

    def _size(self, lab: _Label) -> tuple[float, float]:
        style = self._style_of(lab)
        text = str(lab.number) if style == "numbered" else self._text_of(lab)
        key = (style, text, self._fontsize_of(lab), self._ndigits(), self.fig.dpi)
        if key not in self._size_cache:
            self._size_cache[key] = measure(
                self.fig,
                get_renderer(self.fig),
                style,
                text,
                self._fontsize_of(lab),
                self._look,
                self._ndigits(),
            )
        return self._size_cache[key]

    def _pt(self, points: float) -> float:
        return points * self.fig.dpi / 72.0

    def _needs_leader(self, lab: _Label) -> bool:
        setting = self._leader if self._leader is not None else DEFAULT_LEADER[self._style_of(lab)]
        if setting != "auto":
            return bool(setting)
        pos_px = data_to_px(self.ax, lab.pos)[0]
        anchor_px = data_to_px(self.ax, self._anchor_of(lab))[0]
        pad = self._pt(0.5 * self._fontsize_of(lab))
        return not point_in_box(anchor_px, pos_px, self._size(lab), pad)

    def _shown(self) -> list[_Label]:
        return [
            lab for lab in self._labels.values() if self._visible_of(lab) and lab.pos is not None
        ]

    def _set_limits(self, x, y) -> None:
        """Set the limits from ascending pairs, keeping any axis inversion.

        Limits are rounded to the precision used in the positions file, so a
        figure rebuilt from the file is identical to the one that wrote it.
        """
        digits = self._decimals + 2
        x = [round(float(x[0]), digits), round(float(x[1]), digits)]
        y = [round(float(y[0]), digits), round(float(y[1]), digits)]
        flip_x = self._base_xlim[0] > self._base_xlim[1]
        flip_y = self._base_ylim[0] > self._base_ylim[1]
        self.ax.set_xlim(x[::-1] if flip_x else x)
        self.ax.set_ylim(y[::-1] if flip_y else y)
        self.ax.apply_aspect()

    #: The limits never grow beyond this multiple of the data's own span.
    MAX_GROWTH = 5.0

    @classmethod
    def _solve_axis(cls, base, centers, half_px, axis_px) -> tuple[list[float], bool]:
        """Smallest limits that hold ``base`` and every label box along one axis.

        A box has a fixed size in pixels, so its size in data units grows with
        the span of the axis. The answer is the fixed point of that relation.
        Labels that are too large for the axis have no such point. In that
        case growth stops at ``MAX_GROWTH`` and the second return value is
        ``False``, meaning some labels stick out of the axes.
        """
        base_lo, base_hi = float(base[0]), float(base[1])
        if len(centers) == 0 or axis_px <= 0:
            return [base_lo, base_hi], True
        cap = cls.MAX_GROWTH * max(base_hi - base_lo, 1e-12)
        lo, hi = base_lo, base_hi
        span = hi - lo
        for _ in range(500):
            k = span / axis_px
            want_lo = min(base_lo, float((centers - half_px * k).min()))
            want_hi = max(base_hi, float((centers + half_px * k).max()))
            new_span = want_hi - want_lo
            if new_span > cap:
                # Grow both sides in proportion to what they asked for, up to the cap.
                extra = cap - (base_hi - base_lo)
                ask_lo, ask_hi = base_lo - want_lo, want_hi - base_hi
                total = max(ask_lo + ask_hi, 1e-12)
                return [base_lo - extra * ask_lo / total, base_hi + extra * ask_hi / total], False
            lo, hi = want_lo, want_hi
            if new_span - span <= 1e-10 * new_span:
                break
            span = new_span
        return [lo, hi], True

    def _label_extent(self):
        """Centers and padded half sizes of the visible labels, plus the axes size."""
        shown = self._shown()
        if not shown:
            return None
        pos = np.array([lab.pos for lab in shown])
        half = np.array([self._size(lab) for lab in shown]) / 2 + self._pt(4.0)
        return pos, half, self.ax.get_window_extent()

    def _fit_limits(self, grow_only: bool = False) -> bool:
        """Set the axis limits so every label fits. Returns True when they changed.

        Parameters
        ----------
        grow_only
            Keep the current limits and only widen them if a label would not
            fit. Used for single moves, so the view stays still while labels
            are being arranged. Without it the limits become as tight as the
            data and labels allow, which depends only on where the labels are.
        """
        ax = self.ax
        bx = sorted(self._base_xlim)
        by = sorted(self._base_ylim)
        before = (sorted(ax.get_xlim()), sorted(ax.get_ylim()))
        if grow_only:
            bx = [min(bx[0], before[0][0]), max(bx[1], before[0][1])]
            by = [min(by[0], before[1][0]), max(by[1], before[1][1])]
        new_x, new_y = list(bx), list(by)
        extent = self._label_extent()
        self._labels_fit = True
        if extent is not None:
            pos, half, box = extent
            new_x, fits_x = self._solve_axis(bx, pos[:, 0], half[:, 0], box.width)
            new_y, fits_y = self._solve_axis(by, pos[:, 1], half[:, 1], box.height)
            self._labels_fit = fits_x and fits_y
        self._set_limits(new_x, new_y)
        after = (sorted(ax.get_xlim()), sorted(ax.get_ylim()))
        span_x = max(after[0][1] - after[0][0], 1e-12)
        span_y = max(after[1][1] - after[1][0], 1e-12)
        shift = max(
            abs(after[0][0] - before[0][0]) / span_x,
            abs(after[0][1] - before[0][1]) / span_x,
            abs(after[1][0] - before[1][0]) / span_y,
            abs(after[1][1] - before[1][1]) / span_y,
        )
        return shift > 0.003

    def _view_holds_everything(self, xlim, ylim) -> bool:
        """True when the given limits contain the data and every label box."""
        bx, by = sorted(self._base_xlim), sorted(self._base_ylim)
        x, y = sorted(xlim), sorted(ylim)
        tol_x, tol_y = 0.002 * (x[1] - x[0]), 0.002 * (y[1] - y[0])
        if x[0] > bx[0] + tol_x or x[1] < bx[1] - tol_x:
            return False
        if y[0] > by[0] + tol_y or y[1] < by[1] - tol_y:
            return False
        extent = self._label_extent()
        if extent is None:
            return True
        pos, half, box = extent
        kx, ky = (x[1] - x[0]) / box.width, (y[1] - y[0]) / box.height
        return bool(
            (pos[:, 0] - half[:, 0] * kx >= x[0] - tol_x).all()
            and (pos[:, 0] + half[:, 0] * kx <= x[1] + tol_x).all()
            and (pos[:, 1] - half[:, 1] * ky >= y[0] - tol_y).all()
            and (pos[:, 1] + half[:, 1] * ky <= y[1] + tol_y).all()
        )

    def fit_view(self) -> None:
        """Make the axis limits as tight as the data and the labels allow.

        Moving a label never shrinks the view, so the plot stays still while
        you arrange labels. Call this when you are done to remove any spare
        room. The view is saved in the positions file with the labels.
        """
        if self._expand:
            self._fit_limits()
        self.draw()
        self._autosave()

    def _reserve_ring_room(self, labs: list[_Label]) -> None:
        """Widen the limits up front so a ring of labels has room around the data.

        Placing labels outside the data makes the limits grow, which shrinks
        the data on screen. Starting from limits that already leave a margin
        the size of the largest label keeps that feedback small.
        """
        ax = self.ax
        box = ax.get_window_extent()
        sizes = np.array([self._size(lab) for lab in labs])
        room = self._pt(7.0) + self._pt(4.0)
        frac_x = max(box.width - 2 * (sizes[:, 0].max() + room), 0.3 * box.width) / box.width
        frac_y = max(box.height - 2 * (sizes[:, 1].max() + room), 0.3 * box.height) / box.height
        bx = sorted(self._base_xlim)
        by = sorted(self._base_ylim)
        grow_x = (bx[1] - bx[0]) * (1 / frac_x - 1) / 2
        grow_y = (by[1] - by[0]) * (1 / frac_y - 1) / 2
        cur_x, cur_y = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        self._set_limits(
            [min(cur_x[0], bx[0] - grow_x), max(cur_x[1], bx[1] + grow_x)],
            [min(cur_y[0], by[0] - grow_y), max(cur_y[1], by[1] + grow_y)],
        )

    # --------------------------------------------------------------- placement

    def _place(self, names: list[str]) -> None:
        """Run automatic placement for ``names``. Other labels stay where they are."""
        movers = [self._labels[n] for n in names if self._visible_of(self._labels[n])]
        if not movers:
            return
        moving = {lab.name for lab in movers}
        # Start from the limits that the labels staying put ask for. The result then
        # does not depend on where the moving labels were before.
        for lab in movers:
            lab.pos = None
        if self._expand:
            self._fit_limits()
        groups: dict[str, list[_Label]] = {}
        for lab in movers:
            groups.setdefault(self._layout_of(lab), []).append(lab)
        ax = self.ax
        pad = self._pt(3.0)
        max_ring_level = len(RING_LEVELS) - 1
        if self._expand and groups.get("ring"):
            # A ring needs a margin as wide as the largest label on each side of the
            # data. Check how far out the ring can go before that eats the plot.
            box = ax.get_window_extent()
            ring_sizes = np.array([self._size(lab) for lab in groups["ring"]])
            gap, edge = self._pt(7.0), self._pt(4.0)

            def data_share(level: int) -> float:
                need = 2 * (gap * RING_LEVELS[level] + ring_sizes.max(axis=0) + edge)
                return float(min(1 - need[0] / box.width, 1 - need[1] / box.height))

            if self._layout is None and data_share(0) < 0.4:
                # The labels are too wide for a ring on this figure. Put the text
                # labels next to their clusters instead.
                wide = [lab for lab in groups["ring"] if self._style_of(lab) != "numbered"]
                groups["ring"] = [lab for lab in groups["ring"] if lab not in wide]
                if wide:
                    groups.setdefault("near", []).extend(wide)
            while max_ring_level > 0 and data_share(max_ring_level) < 0.25:
                max_ring_level -= 1
        if self._expand and groups.get("ring"):
            self._reserve_ring_room(groups["ring"])
        # Labels outside the data make the limits grow, which shrinks the data on
        # screen and shifts the layout a little. Repeat until that settles.
        ring_level = 0
        for _ in range(8):
            fixed = [lab for lab in self._shown() if lab.name not in moving]
            fixed_c = [data_to_px(ax, lab.pos)[0] for lab in fixed]
            fixed_s = [np.asarray(self._size(lab)) for lab in fixed]
            points_px = data_to_px(ax, self._points)
            for layout in LAYOUTS:
                labs = groups.get(layout)
                if not labs:
                    continue
                anchors = data_to_px(ax, np.array([self._anchor_of(lab) for lab in labs]))
                sizes = np.array([self._size(lab) for lab in labs])
                texts = [
                    str(lab.number) if self._style_of(lab) == "numbered" else self._text_of(lab)
                    for lab in labs
                ]
                fontsizes = [self._fontsize_of(lab) for lab in labs]
                fc = np.array(fixed_c) if fixed_c else None
                fs = np.array(fixed_s) if fixed_s else None
                if layout == "ring":
                    centers, ring_level = ring_layout(
                        anchors,
                        sizes,
                        points_px,
                        gap=self._pt(7.0),
                        pad=pad,
                        fixed_centers=fc,
                        fixed_sizes=fs,
                        min_level=ring_level,
                        max_level=max_ring_level,
                    )
                elif layout == "anchor":
                    centers = anchor_layout(
                        ax,
                        anchors,
                        sizes,
                        texts,
                        fontsizes,
                        np.array([lab.count for lab in labs]),
                        pad=pad,
                        fixed_centers=fc,
                        fixed_sizes=fs,
                    )
                else:
                    centers = near_layout(
                        ax,
                        anchors,
                        texts,
                        fontsizes,
                        points_px,
                        sizes=sizes,
                        pad=pad,
                        fixed_centers=fc,
                        fixed_sizes=fs,
                    )
                data = px_to_data(ax, centers)
                for lab, xy, c_px in zip(labs, data, centers, strict=False):
                    lab.pos = self._snap(xy)
                    fixed_c.append(np.asarray(c_px))
                    fixed_s.append(np.asarray(self._size(lab)))
            if not self._expand or not self._fit_limits():
                break
        self._warn_about_overlaps(movers)
        self._warn_about_squeezed_data()

    def _warn_about_overlaps(self, movers: list[_Label]) -> None:
        """Say so when automatic placement could not keep labels apart."""
        shown = self._shown()
        if len(shown) < 2:
            return
        centers = data_to_px(self.ax, np.array([lab.pos for lab in shown]))
        sizes = np.array([self._size(lab) for lab in shown])
        ov = overlap_matrix(centers, sizes, centers, sizes)
        np.fill_diagonal(ov, False)
        moving = {lab.name for lab in movers}
        bad = [
            lab.name
            for lab, row in zip(shown, ov, strict=False)
            if row.any() and lab.name in moving
        ]
        if bad:
            warnings.warn(
                f"{len(bad)} label(s) still overlap after automatic placement "
                f"({_short_list(bad)}). Drag them apart with labels.edit(), or try a larger "
                "figure or a smaller font.",
                LabelpinWarning,
                stacklevel=4,
            )

    def _warn_about_squeezed_data(self) -> None:
        """Say so when making room for labels left little space for the data."""
        if not self._expand:
            return
        bx, by = sorted(self._base_xlim), sorted(self._base_ylim)
        cx, cy = sorted(self.ax.get_xlim()), sorted(self.ax.get_ylim())
        share = min(
            (bx[1] - bx[0]) / max(cx[1] - cx[0], 1e-12),
            (by[1] - by[0]) / max(cy[1] - cy[0], 1e-12),
        )
        if share < 0.3:
            warnings.warn(
                "The labels are large compared with the figure, so the data was shrunk to "
                f"{share:.0%} of the plot to make room. Try a larger figure, a smaller font, "
                "shorter label text, style='numbered' or layout='near'.",
                LabelpinWarning,
                stacklevel=4,
            )

    # ----------------------------------------------------------------- drawing

    def _clear_artists(self) -> None:
        for lab in self._labels.values():
            for artist in lab.artists:
                try:
                    artist.remove()
                except (ValueError, NotImplementedError):
                    pass
            lab.artists = []

    def draw(self) -> None:
        """Redraw every label from the current state."""
        self._clear_artists()
        sets = self.ax._labelpin_sets
        if self not in sets:
            # Drawing again after remove() brings the labels and their room back.
            sets.append(self)
            if self._expand:
                self._fit_limits(grow_only=True)
        ndigits = self._ndigits()
        for lab in self._shown():
            style = self._style_of(lab)
            leader = self._needs_leader(lab)
            dot = style in DOT_STYLES if self._anchor_dot is None else bool(self._anchor_dot)
            anchor = self._anchor_of(lab)
            spec = LabelSpec(
                style=style,
                text=self._text_of(lab),
                number=lab.number,
                pos=(float(lab.pos[0]), float(lab.pos[1])),
                anchor=(float(anchor[0]), float(anchor[1])),
                fontsize=self._fontsize_of(lab),
                leader=leader,
                dot=dot,
                color=lab.color,
                ndigits=ndigits,
            )
            lab.artists = draw_label(self.ax, spec, self._look)
            if self._expand and self._labels_fit:
                # The limits already make room for the labels. Keeping them out of
                # the layout engine stops the axes from shifting as labels move.
                for artist in lab.artists:
                    artist.set_in_layout(False)
        self._update_legend()
        self.fig.canvas.draw_idle()

    def _legend_entries(self) -> list[_Label]:
        """Labels listed in the legend.

        By default only numbered labels are listed, because their names
        appear nowhere else. With ``legend=True`` every visible label is.
        """
        if self._legend_on is False:
            return []
        return [
            lab
            for lab in self._labels.values()
            if self._visible_of(lab)
            and (self._legend_on is True or self._style_of(lab) == "numbered")
        ]

    def _update_legend(self, force: bool = False) -> None:
        entries = self._legend_entries()
        sig = (
            tuple(
                (lab.number, self._text_of(lab), lab.color, self._style_of(lab)) for lab in entries
            ),
            tuple(sorted((k, repr(v)) for k, v in self._legend_kwargs.items())),
        )
        if not force and sig == self._legend_sig:
            return
        self._legend_sig = sig
        if self._legend is not None:
            self._legend.remove()
            self._legend = None
        if not entries:
            return
        from matplotlib.legend import Legend

        numbered = [self._style_of(lab) == "numbered" for lab in entries]
        badge = self._look.fill != "white"
        ndigits = self._ndigits()
        handles = []
        for lab, is_numbered in zip(entries, numbered, strict=True):
            colors = resolve_colors(self._look, "numbered", lab.color)
            handles.append(
                NumberHandle(
                    lab.color,
                    lab.number if is_numbered else None,
                    badge=badge,
                    fill=colors["fill"],
                    edge=colors["edge"],
                    text=colors["text"],
                    ndigits=ndigits,
                )
            )
        texts = [self._text_of(lab) for lab in entries]
        kwargs: dict[str, Any] = {
            "loc": "center left",
            "bbox_to_anchor": (1.02, 0.5),
            "ncols": _legend_columns(len(entries)),
            "frameon": False,
            "fontsize": self._look.fontsize,
            "handlelength": legend_handle_length(ndigits, any(numbered), badge),
            "handleheight": 1.0 if badge and any(numbered) else 0.7,
            "handletextpad": 0.6,
            "columnspacing": 1.6,
            "labelspacing": 0.55,
            "borderaxespad": 0.0,
        }
        kwargs.update(self._legend_kwargs)
        legend = Legend(
            self.ax, handles, texts, handler_map={NumberHandle: NumberHandler()}, **kwargs
        )
        self.ax.add_artist(legend)
        legend.set_clip_on(False)
        self._legend = legend
        self._legend_keys = handles

    def legend(self, show: bool = True, **kwargs: Any):
        """Add, restyle or remove the legend beside the plot.

        The legend lists every cluster with its color, and with its number
        in the numbered style.

        Parameters
        ----------
        show
            ``False`` removes the legend.
        **kwargs
            Passed to :class:`matplotlib.legend.Legend`, for example
            ``ncols=2``, ``title="Cell type"`` or ``bbox_to_anchor=(1.05, 0.5)``.

        Returns
        -------
        The legend, or ``None`` when it was removed.
        """
        self._legend_on = bool(show)
        self._legend_kwargs.update(kwargs)
        self._update_legend(force=True)
        self.fig.canvas.draw_idle()
        return self._legend

    # ------------------------------------------------------------- persistence

    def _round(self, xy) -> list[float]:
        return [round(float(xy[0]), self._decimals), round(float(xy[1]), self._decimals)]

    def _snap(self, xy) -> np.ndarray:
        """Round a position to the precision of the positions file.

        Labels are always kept at saved precision, so a figure drawn from a
        freshly written file is identical to the one that wrote it.
        """
        return np.asarray(self._round(np.asarray(xy, dtype=float).reshape(2)), dtype=float)

    def _to_doc(self) -> dict[str, Any]:
        labels: dict[str, Any] = {}
        for name, lab in self._labels.items():
            if lab.pos is None:
                continue
            entry: dict[str, Any] = {
                "center": self._round(lab.center),
                "label": self._round(lab.pos),
            }
            if lab.anchor is not None:
                entry["anchor"] = self._round(lab.anchor)
            if lab.pinned:
                entry["pinned"] = True
            for key in _store.OVERRIDE_KEYS:
                value = getattr(lab, key)
                if value is not None:
                    entry[key] = value
            labels[name] = entry
        for name, entry in self._orphans.items():
            labels[name] = entry
        layout = {} if self._layout is None else {"layout": self._layout}
        return {
            "schema_version": _store.SCHEMA_VERSION,
            "groupby": self._inputs.groupby,
            "basis": self._inputs.basis,
            "anchor": self._anchor_method,
            "style": self._style,
            **layout,
            "fingerprint": self._fingerprint,
            **self._view_doc(),
            "labels": labels,
        }

    def _view_doc(self) -> dict[str, Any]:
        if not self._expand:
            return {}
        digits = self._decimals + 2
        xlim = [round(float(v), digits) for v in self.ax.get_xlim()]
        ylim = [round(float(v), digits) for v in self.ax.get_ylim()]
        return {"view": {"xlim": xlim, "ylim": ylim}}

    def _apply_view(self, doc: dict[str, Any] | None) -> bool:
        """Use the saved view if it still holds the data and all labels.

        Returns True when it was used. The view can stop fitting when the
        figure is smaller than the one the file was saved from.
        """
        view = (doc or {}).get("view")
        try:
            xlim = [float(v) for v in view["xlim"]]
            ylim = [float(v) for v in view["ylim"]]
        except (TypeError, KeyError, ValueError):
            return False
        if len(xlim) != 2 or len(ylim) != 2 or xlim[0] == xlim[1] or ylim[0] == ylim[1]:
            return False
        if not self._view_holds_everything(xlim, ylim):
            return False
        self._set_limits(sorted(xlim), sorted(ylim))
        return True

    def _apply_doc(self, doc: dict[str, Any], on_mismatch: str, tol: float) -> bool:
        """Load saved positions into the labels. Returns True when the file is now stale."""
        inputs = self._inputs
        saved_groupby = doc.get("groupby")
        if saved_groupby and inputs.groupby and saved_groupby != inputs.groupby:
            warnings.warn(
                f"{self.path} was saved for groupby={saved_groupby!r}, "
                f"but the current groupby is {inputs.groupby!r}.",
                LabelpinWarning,
                stacklevel=4,
            )
        saved_method = doc.get("anchor", self._anchor_method)
        if saved_method == self._anchor_method or saved_method not in ANCHOR_METHODS:
            reference = np.array([lab.center for lab in self._labels.values()])
        else:
            reference = compute_anchors(
                inputs.coords, inputs.codes, len(inputs.names), saved_method
            )
        exact = doc.get("fingerprint") == self._fingerprint
        saved_style = doc["style"] if doc.get("style") in STYLES else self._style
        saved_layout = doc["layout"] if doc.get("layout") in LAYOUTS else None
        moved: list[str] = []
        restyled: list[str] = []
        for name, entry in doc["labels"].items():
            lab = self._labels.get(name)
            if lab is None:
                self._orphans[name] = entry
                continue
            old_style = saved_style
            if entry.get("style") in STYLES:
                lab.style = old_style = entry["style"]
            old_layout = saved_layout or DEFAULT_LAYOUT[old_style]
            if isinstance(entry.get("text"), str):
                lab.text = entry["text"]
            if isinstance(entry.get("fontsize"), (int, float)):
                lab.fontsize = float(entry["fontsize"])
            if isinstance(entry.get("visible"), bool):
                lab.visible = entry["visible"]
            saved_center = np.asarray(entry["center"], dtype=float)
            saved_label = np.asarray(entry["label"], dtype=float)
            saved_anchor = entry.get("anchor")
            saved_anchor = None if saved_anchor is None else np.asarray(saved_anchor, dtype=float)
            now = reference[lab.index]
            shift = now - saved_center
            has_moved = (not exact) and float(np.hypot(*(shift / self._span))) > tol
            if has_moved:
                moved.append(name)
            if has_moved and on_mismatch == "reset":
                continue
            if has_moved and on_mismatch == "relative":
                lab.pos = self._snap(saved_label + shift)
                lab.anchor = None if saved_anchor is None else self._snap(saved_anchor + shift)
            else:
                lab.pos = saved_label
                lab.anchor = saved_anchor
            lab.pinned = entry.get("pinned") is True
            # A position found automatically only suits the style and layout it was
            # found for. If those changed, place the label again. A label the user
            # moved by hand stays where it was put.
            same = old_style == self._style_of(lab) and old_layout == self._layout_of(lab)
            if not same and not lab.pinned and self._visible_of(lab):
                lab.pos = None
                restyled.append(name)
        new = [name for name in self._labels if name not in doc["labels"]]
        self.report = {
            "new": new,
            "moved": moved,
            "orphans": list(self._orphans),
            "restyled": restyled,
        }
        if moved and on_mismatch == "warn":
            warnings.warn(
                f"{len(moved)} cluster(s) have moved since {self.path} was saved "
                f"({_short_list(moved)}). Their labels are drawn at the saved positions, which "
                "may now be wrong. Pass on_mismatch='reset' or 'relative', call "
                "labels.reset([...]) for those clusters, or call labels.save() to accept "
                "the positions as they are.",
                LabelpinWarning,
                stacklevel=4,
            )
        if self._orphans:
            warnings.warn(
                f"{len(self._orphans)} saved label(s) in {self.path} have no matching cluster "
                f"in the data ({_short_list(list(self._orphans))}). They are kept in the file. "
                "Call labels.prune() to remove them.",
                LabelpinWarning,
                stacklevel=4,
            )
        return bool(new) or bool(restyled) or (bool(moved) and on_mismatch != "warn")

    def save(self, path: str | os.PathLike | None = None) -> str:
        """Write the positions file and return its path.

        Saving also records the current cluster centers, so a warning about
        moved clusters goes away once you have saved.
        """
        if path is not None:
            self.path = os.fspath(path)
        if self.path is None:
            raise ValueError("No positions file set. Pass a path to save().")
        _store.write(self.path, self._to_doc())
        return self.path

    def _autosave(self) -> None:
        if self.path is not None and self.autosave:
            _store.write(self.path, self._to_doc())

    def prune(self) -> list[str]:
        """Forget saved labels whose cluster is no longer in the data.

        Returns the names that were removed.
        """
        removed = list(self._orphans)
        self._orphans = {}
        self.report["orphans"] = []
        if removed:
            self._autosave()
        return removed

    # ----------------------------------------------------------------- editing

    def reset(self, names: list[str] | str | None = None) -> None:
        """Run automatic placement again.

        Parameters
        ----------
        names
            Clusters to place again. ``None`` means all of them. Labels not
            listed stay where they are and are avoided.
        """
        if names is None:
            targets = self.names
        elif isinstance(names, str):
            targets = [names]
        else:
            targets = list(names)
        labs = [self._get(n) for n in targets]
        self._clear_artists()
        self._sync()
        for lab in labs:
            lab.pos = None
            lab.anchor = None
            lab.pinned = False
        self._place(targets)
        self.draw()
        self._autosave()

    def move(self, name: str, label=None, anchor=None) -> None:
        """Move a label, its anchor, or both. Coordinates are in data units.

        Parameters
        ----------
        name
            Cluster name.
        label
            New ``(x, y)`` for the center of the label.
        anchor
            New ``(x, y)`` for the point the leader line ends at.
        """
        lab = self._get(name)
        if label is not None:
            lab.pos = self._snap(label)
            lab.pinned = True
        if anchor is not None:
            lab.anchor = self._snap(anchor)
        if self._expand:
            self._fit_limits(grow_only=True)
        self.draw()
        self._autosave()

    def set(
        self,
        name: str,
        *,
        style: str | None = _UNSET,
        text: str | None = _UNSET,
        fontsize: float | None = _UNSET,
        visible: bool | None = _UNSET,
    ) -> None:
        """Override how one label looks. The choice is saved with its position.

        Pass ``None`` for an option to go back to the default. A label that
        gets a new style is placed again, unless you moved it by hand.

        Parameters
        ----------
        name
            Cluster name.
        style
            One of ``"text"``, ``"callout"``, ``"numbered"`` or ``"boxed"``.
        text
            Text to show instead of the cluster name.
        fontsize
            Font size in points.
        visible
            ``False`` hides the label.
        """
        lab = self._get(name)
        if style is not _UNSET:
            if style is not None and style not in STYLES:
                raise ValueError(f"style must be one of {STYLES}. Got {style!r}.")
            before = self._style_of(lab)
            lab.style = style
            if self._style_of(lab) != before and not lab.pinned:
                # Its spot was chosen for the old style. Find one for the new style.
                lab.pos = None
        if text is not _UNSET:
            lab.text = None if text is None else str(text)
        if fontsize is not _UNSET:
            lab.fontsize = None if fontsize is None else float(fontsize)
        if visible is not _UNSET:
            lab.visible = None if visible is None else bool(visible)
        if self._visible_of(lab) and lab.pos is None:
            self._sync()
            self._place([name])
        elif self._expand:
            self._fit_limits(grow_only=True)
        self.draw()
        self._autosave()

    def remove(self) -> None:
        """Take all labels and the numbered legend off the axes.

        The axis limits go back to what they were before the labels were added.
        ``draw()`` puts everything back.
        """
        self._clear_artists()
        if self._legend is not None:
            self._legend.remove()
            self._legend = None
            self._legend_sig = None
        if self._expand:
            self.ax.set_xlim(self._base_xlim)
            self.ax.set_ylim(self._base_ylim)
        if self in self.ax._labelpin_sets:
            self.ax._labelpin_sets.remove(self)
        self.fig.canvas.draw_idle()

    def _snapshot(self, names: list[str]) -> dict[str, Any]:
        """Remember where some labels are, and the current view. Used by the editor's undo."""
        entries = []
        for name in names:
            lab = self._get(name)
            entries.append(
                (
                    name,
                    None if lab.pos is None else lab.pos.copy(),
                    None if lab.anchor is None else lab.anchor.copy(),
                    lab.pinned,
                )
            )
        return {
            "labels": entries,
            "xlim": tuple(self.ax.get_xlim()),
            "ylim": tuple(self.ax.get_ylim()),
        }

    def _restore(self, snapshot: dict[str, Any]) -> None:
        """Put labels and the view back to what a snapshot recorded."""
        for name, pos, anchor, pinned in snapshot["labels"]:
            lab = self._get(name)
            lab.pos = None if pos is None else np.asarray(pos, dtype=float)
            lab.anchor = None if anchor is None else np.asarray(anchor, dtype=float)
            lab.pinned = pinned
        if self._expand:
            self.ax.set_xlim(snapshot["xlim"])
            self.ax.set_ylim(snapshot["ylim"])
            self.ax.apply_aspect()
            self._fit_limits(grow_only=True)
        self.draw()
        self._autosave()

    def edit(self, **kwargs: Any):
        """Open the drag editor. Use it as the last line of a notebook cell.

        Drag a label to move it. Its leader line follows. Drag the dot at the
        end of a line to change where the line points. Each change is applied
        to this figure and written to the positions file right away.

        With the inline backend, the static picture of the figure is not shown
        under the editor, because it would be out of date after the first drag.
        Put ``labels.fig`` at the end of a later cell to see the current figure.

        Parameters
        ----------
        width
            Width of the editor in screen pixels. By default the size of the
            figure, but at least 760.
        scale
            How many image pixels to render per figure pixel. Higher is
            sharper and slower. Chosen automatically by default.

        Returns
        -------
        LabelEditor
            The widget. It also has ``undo()`` and ``reset()`` methods.
        """
        try:
            from ._editor import open_editor
        except ImportError as err:
            raise ImportError(
                "The drag editor could not load anywidget and ipywidgets. Install them "
                "with pip install anywidget ipywidgets, then restart the kernel."
            ) from err
        editor = open_editor(self, **kwargs)
        _drop_inline_snapshot(self.fig)
        return editor

    # ------------------------------------------------------------------ export

    def savefig(
        self,
        fname,
        *,
        dpi: float = 300,
        editable_text: bool = True,
        rasterize_points: bool | int = True,
        bbox_inches: str | None = "tight",
        **kwargs: Any,
    ) -> None:
        """Save the figure with settings that suit publication.

        Parameters
        ----------
        fname
            Output path. The extension picks the format.
        dpi
            Resolution for raster output and for rasterized points.
        editable_text
            Keep text as text in PDF and SVG, so it can be edited in
            Illustrator or Inkscape.
        rasterize_points
            Rasterize scatter collections so vector files stay light and open
            quickly. Labels and lines stay vector. An integer sets the smallest collection
            size that gets rasterized. ``True`` means 2000 points.
        bbox_inches
            Passed to :meth:`matplotlib.figure.Figure.savefig`.
        """
        import matplotlib as mpl

        from ._export import rasterize_points as _rasterize

        rc = {}
        if editable_text:
            rc = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
        touched: list = []
        if rasterize_points is not False:
            threshold = 2000 if rasterize_points is True else int(rasterize_points)
            touched = _rasterize(self.ax, min_points=threshold)
        try:
            with mpl.rc_context(rc):
                self.fig.savefig(fname, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
        finally:
            for coll in touched:
                coll.set_rasterized(False)


def _legend_columns(n: int) -> int:
    return max(1, -(-n // 15))


def _default_figsize(names: list[str], style: str, fontsize: float, legend) -> tuple[float, float]:
    """Figure size that leaves the plot roughly square next to a numbered legend."""
    if legend is False or (style != "numbered" and legend is not True):
        return (7.0, 6.0)
    longest = max(len(n) for n in names)
    column = (0.58 * fontsize * (longest + 4)) / 72 + 0.25
    return (6.4 + min(_legend_columns(len(names)) * column, 9.0), 6.0)


def _draw_scatter(ax, inputs: Inputs, **kwargs: Any) -> None:
    coords, codes = inputs.coords, inputs.codes
    finite = np.isfinite(coords).all(axis=1)
    valid = (codes >= 0) & finite
    n = max(int(finite.sum()), 1)
    size = kwargs.pop("s", max(120000 / n, 0.3))
    base = {"linewidths": 0, "rasterized": True}
    base.update(kwargs)
    rest = finite & ~valid
    if rest.any():
        ax.scatter(coords[rest, 0], coords[rest, 1], s=size, c="#d9d9d9", **base)
    rng = np.random.default_rng(0)
    order = rng.permutation(np.flatnonzero(valid))
    colors = np.asarray(inputs.colors, dtype=object)[codes[order]]
    ax.scatter(coords[order, 0], coords[order, 1], s=size, c=list(colors), **base)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def label_clusters(
    data: Any = None,
    *,
    groupby: str | None = None,
    basis: str = "umap",
    coords: Any = None,
    groups: Any = None,
    ax: Any = None,
    style: str | None = None,
    anchor: str | None = None,
    layout: str | None = None,
    leader: bool | None = None,
    anchor_dot: bool | None = None,
    positions: str | os.PathLike | None = None,
    on_mismatch: str = "warn",
    mismatch_tol: float = 0.01,
    autosave: bool = True,
    colors: Any = None,
    numbers: dict[str, int] | None = None,
    exclude: tuple[str, ...] | list[str] = (),
    legend: bool | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    expand_limits: bool = True,
    fontsize: float = 9.0,
    fill: str = "white",
    edge_color: str | None = None,
    text_color: str = "auto",
    line_color: str = "auto",
    line_width: float = 0.6,
    outline: float = 2.0,
    text_kwargs: dict[str, Any] | None = None,
    box_kwargs: dict[str, Any] | None = None,
    scatter: bool | None = None,
    scatter_kwargs: dict[str, Any] | None = None,
    figsize: tuple[float, float] | None = None,
) -> ClusterLabels:
    """Label the clusters of a 2D embedding.

    Labels are placed automatically the first time. When ``positions`` names
    a file, the positions are saved there and reused on the next run, so any
    manual adjustment survives regenerating the figure.

    Parameters
    ----------
    data
        An AnnData object. Leave it out and pass ``coords`` and ``groups``
        to work from plain arrays.
    groupby
        Column of ``data.obs`` that holds the cluster of each cell.
    basis
        Embedding to use, for example ``"umap"`` or ``"X_umap"``.
    coords
        Array with shape ``(n, 2)``. Used when ``data`` is not given.
    groups
        Cluster of each point. Used when ``data`` is not given.
    ax
        Axes to draw on, for example the one returned by
        ``sc.pl.umap(adata, color=..., legend_loc=None, show=False)``.
        When omitted, a new figure is made and the points are drawn too.
        Labels from an earlier call for the same ``groupby`` on this axes
        are replaced, so a cell can be run again safely.
    style
        ``"text"`` (on the cluster), ``"callout"`` (beside the plot with a
        leader line), ``"numbered"`` (numbered circles plus a legend) or
        ``"boxed"`` (text in a box). Defaults to the style stored in the
        positions file, or ``"callout"``. If it differs from the stored
        style, labels you moved by hand keep their place and all others are
        placed again for the new style.
    anchor
        Where a cluster's anchor is. ``"median"``, ``"centroid"`` or
        ``"densest"``, which always lands on real cells. Defaults to the
        method stored in the positions file, or ``"median"``.
    layout
        Automatic placement to use. ``"ring"`` puts labels around the data,
        ``"anchor"`` puts them on the cluster and moves only overlapping
        ones, ``"near"`` puts them next to the cluster. By default text and
        boxed labels use ``"anchor"`` and the other styles use ``"ring"``.
        Callouts fall back to ``"near"`` when the labels are too wide for a
        ring to fit on the figure. A layout you pass is stored in the
        positions file and used again on the next run. Changing it places
        the labels again, except the ones you moved by hand.
    leader
        ``True`` always draws leader lines and ``False`` never does. By
        default callouts always have one, and the other styles get one only
        when the label sits away from its anchor.
    anchor_dot
        Draw a small dot where a leader line ends. On by default.
    positions
        Path of the JSON positions file. Loaded when it exists, created
        when it does not. ``None`` turns persistence off.
    on_mismatch
        What to do with a saved label whose cluster has moved. ``"warn"``
        keeps the saved position and warns. ``"reset"`` places the label
        again. ``"relative"`` keeps its offset from the cluster.
    mismatch_tol
        How far a cluster center may move before it counts as moved, as a
        fraction of the embedding's size.
    autosave
        Write the positions file whenever a label changes.
    colors
        Cluster colors, as a list in cluster order or a dict keyed by name.
        Defaults to ``data.uns[groupby + "_colors"]`` when available.
    numbers
        Numbers to use in the numbered style, keyed by cluster name. By
        default clusters are numbered in their category order.
    exclude
        Cluster names that should not get a label.
    legend
        ``True`` draws a legend beside the plot that lists every cluster
        with its color. ``False`` draws none. By default only the numbered
        style gets one, since it needs it to explain the numbers.
    legend_kwargs
        Extra arguments for the legend, for example ``{"ncols": 2}``.
    expand_limits
        Grow the axis limits so labels outside the data stay in view. The
        resulting view is saved in the positions file. Moving a label later
        only ever widens it. Call ``labels.fit_view()`` to tighten it again.
    fontsize
        Label font size in points.
    fill
        Background of boxes and number circles. ``"cluster"`` uses each
        cluster's own color. Any matplotlib color works too.
    edge_color
        Border of boxes and number circles. ``"cluster"`` uses each
        cluster's own color and ``"none"`` draws no border.
    text_color
        Color of the label text. ``"auto"`` picks black or white, whichever
        reads better on the fill or on the axes background. ``"cluster"``
        uses each cluster's own color.
    line_color
        Color of leader lines and anchor dots. ``"auto"`` is dark gray, or
        light gray on a dark axes. ``"cluster"`` uses each cluster's own
        color.
    line_width
        Width of leader lines in points.
    outline
        Width in points of the outline around text, drawn in the color of
        the axes background. ``0`` turns it off.
    text_kwargs
        Extra arguments for the label text, for example ``{"fontweight": "bold"}``.
    box_kwargs
        Extra arguments for the box of the boxed style, for example
        ``{"boxstyle": "square,pad=0.3"}``.
    scatter
        Draw the points. By default they are drawn when ``ax`` is omitted or
        has nothing plotted on it yet.
    scatter_kwargs
        Extra arguments for the scatter call.
    figsize
        Size of the new figure when ``ax`` is omitted. By default the figure
        is made wide enough for the numbered legend.

    Returns
    -------
    ClusterLabels
        Handle for moving, restyling, resetting and saving the labels.
    """
    if on_mismatch not in ON_MISMATCH:
        raise ValueError(f"on_mismatch must be one of {ON_MISMATCH}. Got {on_mismatch!r}.")
    if style is not None and style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}. Got {style!r}.")
    if anchor is not None and anchor not in ANCHOR_METHODS:
        raise ValueError(f"anchor must be one of {ANCHOR_METHODS}. Got {anchor!r}.")
    if layout is not None and layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}. Got {layout!r}.")

    inputs = resolve_inputs(
        data,
        groupby=groupby,
        basis=basis,
        coords=coords,
        groups=groups,
        colors=colors,
        exclude=exclude,
    )
    doc = _store.load(positions) if positions is not None else None
    if style is None:
        style = doc.get("style") if doc and doc.get("style") in STYLES else "callout"
    if anchor is None:
        anchor = doc.get("anchor") if doc and doc.get("anchor") in ANCHOR_METHODS else "median"
    if layout is None and doc and doc.get("layout") in LAYOUTS:
        layout = doc["layout"]

    if ax is None:
        import matplotlib.pyplot as plt

        if figsize is None:
            figsize = _default_figsize(inputs.names, style, fontsize, legend)
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        # Running a cell again must not stack a second set of labels on the first.
        for old in list(getattr(ax, "_labelpin_sets", [])):
            if old._inputs.groupby == inputs.groupby:
                old.remove()
    if scatter is None:
        scatter = not ax.has_data()
    if scatter:
        _draw_scatter(ax, inputs, **dict(scatter_kwargs or {}))

    look = Look(
        background=_background(ax),
        fontsize=float(fontsize),
        fill=fill,
        edge_color=edge_color,
        text_color=text_color,
        line_color=line_color,
        line_width=float(line_width),
        outline=float(outline),
        text_kwargs=dict(text_kwargs or {}),
        box_kwargs=dict(box_kwargs or {}),
    )
    labels = ClusterLabels(
        ax,
        inputs,
        style=style,
        anchor=anchor,
        layout=layout,
        leader=leader,
        anchor_dot=anchor_dot,
        look=look,
        numbers=numbers,
        path=positions,
        autosave=autosave,
        expand_limits=expand_limits,
        legend=legend,
        legend_kwargs=legend_kwargs,
    )
    stale = doc is None
    if doc is not None:
        stale = labels._apply_doc(doc, on_mismatch, float(mismatch_tol))
    if doc is not None and (doc.get("style") != style or doc.get("layout") != layout):
        stale = True  # record the new style and layout
    labels._update_legend()
    labels._sync()
    missing = [n for n, lab in labels._labels.items() if lab.pos is None]
    if expand_limits and not (not missing and labels._apply_view(doc)):
        labels._fit_limits()
        stale = True
    if missing:
        labels._place(missing)
    labels.draw()
    if stale:
        labels._autosave()
    return labels
