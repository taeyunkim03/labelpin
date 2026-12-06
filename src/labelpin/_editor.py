"""The drag editor. An anywidget that runs inside a notebook.

The browser shows three things stacked on top of each other.

1. A picture of the figure without its labels, rendered once by matplotlib.
2. One small picture per label, also rendered by matplotlib, so every label
   looks exactly as it will in the saved figure.
3. Leader lines and anchor dots drawn by the browser, so they can follow a
   label while it is being dragged.

Dragging happens entirely in the browser. When a label is dropped, its new
position is sent here, applied to the real matplotlib figure, and saved.
"""

from __future__ import annotations

import base64
import io
import pathlib
from typing import Any

import anywidget
import numpy as np
import traitlets
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from ._geometry import data_to_px, get_renderer, px_to_data
from ._styles import (
    DEFAULT_LEADER,
    DOT_STYLES,
    LabelSpec,
    circle_diameter,
    draw_label,
    resolve_colors,
)


class LabelEditor(anywidget.AnyWidget):
    """Interactive editor for a :class:`~labelpin.ClusterLabels` object.

    Create it with :meth:`labelpin.ClusterLabels.edit`. Drag a label to move
    it and drag the dot at the end of a leader line to move the anchor.
    Every change is applied to the matplotlib figure right away and written
    to the positions file.
    """

    _esm = pathlib.Path(__file__).parent / "_editor.js"

    background = traitlets.Bytes().tag(sync=True)
    canvas = traitlets.Dict().tag(sync=True)
    items = traitlets.List().tag(sync=True)
    look = traitlets.Dict().tag(sync=True)
    status = traitlets.Unicode().tag(sync=True)
    can_undo = traitlets.Bool(False).tag(sync=True)

    def __init__(self, labels, *, width: int | None = None, scale: float | None = None):
        super().__init__()
        self._labels = labels
        self._undo: list[dict[str, Any]] = []
        self._sprites: dict[tuple, tuple[str, float, float]] = {}
        self._user_width = width
        self._user_scale = scale
        self._scale = 2.0
        self._extra = (0.0, 0.0, 0.0, 0.0)  # left, bottom, right, top
        self.on_msg(self._on_msg)
        self.refresh()

    # ----------------------------------------------------------------- geometry

    def _measure_extra(self) -> tuple[float, float, float, float]:
        """How far the picture has to reach past each edge of the figure.

        Usually not at all. A figure without a layout engine can have a legend
        that sticks out, which a notebook still shows because it crops figures
        to their content. The editor then shows that part too.
        """
        fig = self._labels.fig
        try:
            tight = fig.get_tightbbox(get_renderer(fig))
        except Exception:  # an exotic artist that cannot report its size
            return (0.0, 0.0, 0.0, 0.0)
        dpi = float(fig.dpi)
        width, height = float(fig.bbox.width), float(fig.bbox.height)
        over = (
            -tight.x0 * dpi,
            -tight.y0 * dpi,
            tight.x1 * dpi - width,
            tight.y1 * dpi - height,
        )
        return tuple(float(np.ceil(v + 6.0)) if v > 1.0 else 0.0 for v in over)

    def _size(self) -> tuple[float, float]:
        """Width and height of the editor picture in figure pixels."""
        left, bottom, right, top = self._extra
        fig = self._labels.fig
        return float(fig.bbox.width) + left + right, float(fig.bbox.height) + bottom + top

    def to_view(self, xy) -> tuple[float, float]:
        """Data coordinates to editor coordinates (figure pixels, y pointing down)."""
        px = data_to_px(self._labels.ax, xy)[0]
        left, _, _, top = self._extra
        return float(px[0] + left), float(self._labels.fig.bbox.height + top - px[1])

    def to_data(self, x: float, y: float) -> np.ndarray:
        """Editor coordinates to data coordinates."""
        left, _, _, top = self._extra
        return px_to_data(self._labels.ax, [x - left, self._labels.fig.bbox.height + top - y])[0]

    # ---------------------------------------------------------------- rendering

    def _render_background(self) -> bytes:
        """The figure without its labels, as PNG bytes."""
        labels = self._labels
        fig = labels.fig
        labels._sync()
        hidden = []
        for lab in labels._labels.values():
            for artist in lab.artists:
                if artist.get_visible():
                    artist.set_visible(False)
                    hidden.append(artist)
        engine = fig.get_layout_engine()
        buf = io.BytesIO()
        dpi = float(fig.dpi)
        left, bottom, right, top = self._extra
        area = Bbox.from_extents(
            -left / dpi,
            -bottom / dpi,
            (fig.bbox.width + right) / dpi,
            (fig.bbox.height + top) / dpi,
        )
        try:
            # Hiding artists must not let the layout engine move the axes.
            fig.set_layout_engine("none")
            fig.savefig(buf, format="png", dpi=dpi * self._scale, bbox_inches=area)
        finally:
            if engine is not None:
                fig.set_layout_engine(engine)
            for artist in hidden:
                artist.set_visible(True)
        return buf.getvalue()

    def _sprite(self, lab) -> tuple[str, float, float]:
        """A picture of one label on its own. Returns a data URL and its size."""
        labels = self._labels
        style = labels._style_of(lab)
        text = labels._text_of(lab)
        fontsize = labels._fontsize_of(lab)
        ndigits = labels._ndigits()
        dpi = float(labels.fig.dpi)
        key = (style, text, lab.number, fontsize, ndigits, lab.color, dpi, self._scale)
        if key in self._sprites:
            return self._sprites[key]
        w, h = labels._size(lab)
        margin = 4.0
        width = float(np.ceil(w + 2 * margin))
        height = float(np.ceil(h + 2 * margin))
        fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")
        spec = LabelSpec(
            style=style,
            text=text,
            number=lab.number,
            pos=(width / 2, height / 2),
            anchor=(width / 2, height / 2),
            fontsize=fontsize,
            leader=False,
            dot=False,
            color=lab.color,
            ndigits=ndigits,
        )
        draw_label(ax, spec, labels._look)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi * self._scale, transparent=True)
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        self._sprites[key] = (url, width, height)
        return self._sprites[key]

    def _build_items(self) -> list[dict[str, Any]]:
        labels = self._labels
        out = []
        for lab in labels._shown():
            style = labels._style_of(lab)
            x, y = self.to_view(lab.pos)
            ax_, ay_ = self.to_view(labels._anchor_of(lab))
            w, h = labels._size(lab)
            url, sw, sh = self._sprite(lab)
            leader = labels._leader if labels._leader is not None else DEFAULT_LEADER[style]
            dot = style in DOT_STYLES if labels._anchor_dot is None else bool(labels._anchor_dot)
            colors = resolve_colors(labels._look, style, lab.color)
            item = {
                "name": lab.name,
                "title": labels._text_of(lab),
                "x": x,
                "y": y,
                "w": float(w),
                "h": float(h),
                "ax": ax_,
                "ay": ay_,
                "leader": leader,
                "dot": dot,
                "shape": "circle" if style == "numbered" else "rect",
                "pad": labels._pt(0.5 * labels._fontsize_of(lab)),
                "clip": 0.0 if style in ("numbered", "boxed") else labels._pt(0.5),
                "sprite": url,
                "sw": sw,
                "sh": sh,
                "line_color": to_hex(colors["line"]),
                "halo": to_hex(colors["halo"]),
            }
            if style == "numbered":
                diam = circle_diameter(labels._fontsize_of(lab), labels._ndigits())
                item["w"] = item["h"] = labels._pt(diam)
            out.append(item)
        return out

    def _build_look(self) -> dict[str, Any]:
        labels = self._labels
        look = labels._look
        return {
            "line_width": labels._pt(look.line_width),
            "dot_radius": labels._pt(look.dot_size) / 2,
            "dot_edge": labels._pt(0.4),
        }

    def refresh(self, background: bool = True) -> None:
        """Send the current state of the labels to the browser.

        Parameters
        ----------
        background
            Render the figure again. Needed when the axis limits or anything
            other than the labels changed.
        """
        labels = self._labels
        if background:
            labels._sync()
            self._extra = self._measure_extra()
            width, height = self._size()
            shown = self._user_width or int(max(width, 760))
            self._scale = float(self._user_scale or np.clip(2.0 * shown / width, 1.0, 4.0))
            self.canvas = {"width": width, "height": height, "display_width": shown}
            self.background = self._render_background()
        self.look = self._build_look()
        self.items = self._build_items()
        self.can_undo = bool(self._undo)
        if labels.path is None:
            self.status = "Not saved. Pass positions= to label_clusters to keep these positions."
        elif labels.autosave:
            self.status = f"Saved to {labels.path}"
        else:
            self.status = "Autosave is off. Call labels.save() to write the positions file."

    # ------------------------------------------------------------------ actions

    def _limits(self) -> tuple:
        ax = self._labels.ax
        return (tuple(ax.get_xlim()), tuple(ax.get_ylim()))

    def move(self, name: str, kind: str, x: float, y: float) -> None:
        """Apply a drop from the browser. ``x`` and ``y`` are editor coordinates."""
        labels = self._labels
        if kind not in ("label", "anchor"):
            raise ValueError(f"Unknown thing to move: {kind!r}.")
        before = self._limits()
        self._undo.append(labels._snapshot([name]))
        target = self.to_data(float(x), float(y))
        if kind == "label":
            labels.move(name, label=target)
        else:
            labels.move(name, anchor=target)
        self.refresh(background=self._limits() != before)

    def reset(self, names: list[str] | None = None) -> None:
        """Run automatic placement again for ``names``, or for every label."""
        labels = self._labels
        targets = labels.names if names is None else list(names)
        self._undo.append(labels._snapshot(targets))
        labels.reset(targets)
        self.refresh(background=True)

    def fit_view(self) -> None:
        """Tighten the view around the data and the labels."""
        labels = self._labels
        self._undo.append(labels._snapshot([]))
        labels.fit_view()
        self.refresh(background=True)

    def undo(self) -> bool:
        """Take back the last change. Returns ``False`` when there is nothing to undo."""
        if not self._undo:
            return False
        labels = self._labels
        before = self._limits()
        labels._restore(self._undo.pop())
        self.refresh(background=self._limits() != before)
        return True

    def _on_msg(self, _widget, content, _buffers) -> None:
        try:
            kind = content.get("type") if isinstance(content, dict) else None
            if kind == "move":
                self.move(content["name"], content["kind"], content["x"], content["y"])
            elif kind == "reset":
                self.reset(content.get("names"))
            elif kind == "fit":
                self.fit_view()
            elif kind == "undo":
                self.undo()
        except Exception as err:  # show the problem in the editor instead of hiding it
            self.refresh(background=False)
            self.status = f"Error. {type(err).__name__}: {err}"
        finally:
            # Tell the browser this request is finished, whatever changed.
            self.send({"type": "done"})


def open_editor(labels, **kwargs: Any) -> LabelEditor:
    """Create the editor for ``labels``."""
    return LabelEditor(labels, **kwargs)
