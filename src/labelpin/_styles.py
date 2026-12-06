"""How each label style is measured and drawn."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.transforms import IdentityTransform

STYLES = ("text", "callout", "numbered", "boxed")

#: Layout used when the caller does not choose one.
DEFAULT_LAYOUT = {"text": "anchor", "boxed": "anchor", "callout": "ring", "numbered": "ring"}

#: Leader line behavior when the caller does not choose. "auto" draws a line
#: only when the label has been moved off its anchor.
DEFAULT_LEADER = {"text": "auto", "boxed": "auto", "callout": True, "numbered": "auto"}

#: Styles that mark the anchor end of a leader line with a small dot by default.
DOT_STYLES = ("text", "callout", "numbered", "boxed")


@dataclass
class Look:
    """Visual settings shared by all labels."""

    fontsize: float = 9.0
    text_color: str = "auto"
    line_color: str = "auto"
    line_width: float = 0.6
    fill: str = "white"
    edge_color: str | None = None
    outline: float = 2.0
    outline_color: str = "auto"
    background: str = "white"
    circle_width: float = 0.8
    dot_size: float = 2.4
    zorder: float = 10.0
    text_kwargs: dict[str, Any] = field(default_factory=dict)
    box_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class LabelSpec:
    """Everything needed to draw one label."""

    style: str
    text: str
    number: int
    pos: tuple[float, float]
    anchor: tuple[float, float]
    fontsize: float
    leader: bool
    dot: bool
    color: str
    ndigits: int


def contrast_color(color) -> str:
    """Black or white, whichever reads better on ``color``."""

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = to_rgb(color)
    luminance = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
    on_black = (luminance + 0.05) / 0.05
    on_white = 1.05 / (luminance + 0.05)
    return "black" if on_black >= on_white else "white"


def resolve_colors(look: Look, style: str, cluster: str) -> dict[str, str]:
    """Work out the colors of one label. ``"cluster"`` means the cluster's own color."""
    filled = style in ("boxed", "numbered")
    fill = cluster if look.fill == "cluster" else look.fill
    if look.edge_color is None:
        edge = "0.25" if style == "boxed" else "black"
    else:
        edge = cluster if look.edge_color == "cluster" else look.edge_color
    # Text and lines that sit straight on the axes have to stand out from it.
    dark = contrast_color(look.background) == "white"
    if look.text_color == "auto":
        if filled and fill != "none":
            text = contrast_color(fill)
        else:
            text = "white" if dark else "black"
    else:
        text = cluster if look.text_color == "cluster" else look.text_color
    if look.line_color == "auto":
        line = "0.85" if dark else "0.2"
    else:
        line = cluster if look.line_color == "cluster" else look.line_color
    halo = look.background if look.outline_color == "auto" else look.outline_color
    return {"fill": fill, "edge": edge, "text": text, "line": line, "halo": halo}


def circle_diameter(fontsize: float, ndigits: int) -> float:
    """Diameter in points of the circle around a number."""
    return fontsize * (1.15 + 0.42 * max(1, ndigits))


def _box_props(look: Look, color: str) -> dict[str, Any]:
    colors = resolve_colors(look, "boxed", color)
    props: dict[str, Any] = {
        "boxstyle": "round,pad=0.3",
        "fc": colors["fill"],
        "ec": colors["edge"],
        "lw": 0.8,
        "alpha": 0.95,
    }
    props.update(look.box_kwargs)
    for key in ("fc", "ec", "facecolor", "edgecolor"):
        if props.get(key) == "cluster":
            props[key] = color
    return props


def _text_kwargs(look: Look, fontsize: float, color: str = "black") -> dict[str, Any]:
    kw: dict[str, Any] = {"fontsize": fontsize, "color": color}
    kw.update(look.text_kwargs)
    return kw


def measure(fig, renderer, style: str, text: str, fontsize: float, look: Look, ndigits: int):
    """Width and height in pixels of a label drawn in ``style``."""
    scale = fig.dpi / 72.0
    if style == "numbered":
        d = (circle_diameter(fontsize, ndigits) + look.circle_width) * scale
        return d, d
    probe = Text(0, 0, text, **_text_kwargs(look, fontsize))
    probe.set_figure(fig)
    bb = probe.get_window_extent(renderer)
    w, h = bb.width, bb.height
    if style == "boxed":
        props = _box_props(look, "black")
        pad = 0.3
        for part in str(props.get("boxstyle", "")).split(","):
            if part.strip().startswith("pad="):
                pad = float(part.split("=")[1])
        extra = (2 * pad * fontsize + props.get("lw", 0.8)) * scale
        return w + extra, h + extra
    extra = look.outline * scale if look.outline else 0.0
    return w + extra, h + extra


class Leader(Annotation):
    """A leader line that stops at the edge of the label it belongs to.

    The line is its own artist so it can sit below every label. Matplotlib
    clips an annotation arrow against ``patchA``. Here that patch is rebuilt
    from the owning label on every draw, so the line stays correct when the
    figure is resized or saved at another resolution.
    """

    def __init__(self, owner: Text | None, pad_pt: float, *args, **kwargs):
        self._lp_owner = owner
        self._lp_pad = pad_pt
        self._lp_rect = Rectangle((0, 0), 1, 1, transform=IdentityTransform(), clip_on=False)
        super().__init__(*args, **kwargs)

    def update_positions(self, renderer):
        owner = self._lp_owner
        if owner is not None and self.arrowprops is not None:
            patch = owner.get_bbox_patch()
            if patch is not None:
                owner.update_bbox_position_size(renderer)
                self.arrowprops["patchA"] = patch
            else:
                bb = owner.get_window_extent(renderer)
                pad = renderer.points_to_pixels(self._lp_pad)
                self._lp_rect.set_bounds(
                    bb.x0 - pad, bb.y0 - pad, bb.width + 2 * pad, bb.height + 2 * pad
                )
                self.arrowprops["patchA"] = self._lp_rect
        super().update_positions(renderer)


def _add(ax, artist):
    ax.add_artist(artist)
    artist.set_clip_on(False)
    return artist


def _leader(ax, owner, spec: LabelSpec, look: Look, shrink_a: float, pad_pt: float = 1.5):
    color = resolve_colors(look, spec.style, spec.color)["line"]
    line = Leader(
        owner,
        pad_pt,
        "",
        xy=spec.anchor,
        xytext=spec.pos,
        xycoords="data",
        textcoords="data",
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "lw": look.line_width,
            "shrinkA": shrink_a,
            "shrinkB": 0.0,
        },
        annotation_clip=False,
        zorder=look.zorder,
    )
    line.set_transform(IdentityTransform())
    line.set_gid("labelpin-leader")
    return _add(ax, line)


def draw_label(ax, spec: LabelSpec, look: Look) -> list:
    """Draw one label and return the artists that make it up."""
    artists: list = []
    x, y = spec.pos
    z = look.zorder
    colors = resolve_colors(look, spec.style, spec.color)

    if spec.style == "numbered":
        diam = circle_diameter(spec.fontsize, spec.ndigits)
        if spec.leader:
            artists.append(_leader(ax, None, spec, look, shrink_a=diam / 2))
        circle = Line2D(
            [x],
            [y],
            marker="o",
            markersize=diam,
            markerfacecolor=colors["fill"],
            markeredgecolor=colors["edge"],
            markeredgewidth=look.circle_width,
            linestyle="none",
            zorder=z + 2,
        )
        circle.set_gid("labelpin-circle")
        artists.append(_add(ax, circle))
        kw = _text_kwargs(look, spec.fontsize, colors["text"])
        kw.pop("fontweight", None)
        num = Text(x, y, str(spec.number), ha="center", va="center_baseline", zorder=z + 3, **kw)
        num.set_gid("labelpin-label")
        artists.append(_add(ax, num))
    else:
        kw = _text_kwargs(look, spec.fontsize, colors["text"])
        label = Text(x, y, spec.text, ha="center", va="center", zorder=z + 3, **kw)
        if spec.style == "boxed":
            label.set_bbox(_box_props(look, spec.color))
        elif look.outline:
            # The outline is a second copy of the text underneath. Path effects turn
            # text into shapes in PDF and SVG, so keeping them off the real label
            # leaves it editable.
            halo = Text(x, y, spec.text, ha="center", va="center", zorder=z + 2.5, **kw)
            halo.set_path_effects(
                [patheffects.Stroke(linewidth=look.outline, foreground=colors["halo"])]
            )
            halo.set_gid("labelpin-halo")
            artists.append(_add(ax, halo))
        label.set_gid("labelpin-label")
        _add(ax, label)
        if spec.leader:
            artists.append(_leader(ax, label, spec, look, shrink_a=0.0))
        artists.append(label)

    if spec.leader and spec.dot:
        dot = Line2D(
            [spec.anchor[0]],
            [spec.anchor[1]],
            marker="o",
            markersize=look.dot_size,
            markerfacecolor=colors["line"],
            markeredgecolor=colors["halo"],
            markeredgewidth=0.4,
            linestyle="none",
            zorder=z + 1,
        )
        dot.set_gid("labelpin-anchor")
        artists.append(_add(ax, dot))
    return artists


class NumberHandle:
    """Legend key for one cluster.

    With ``badge`` set it is drawn as the same filled circle that marks the
    cluster on the plot. Otherwise it is a colored dot, followed by the
    number when there is one.
    """

    def __init__(
        self,
        color: str,
        number: int | None,
        *,
        badge: bool = False,
        fill: str = "white",
        edge: str = "black",
        text: str = "black",
        ndigits: int = 1,
    ):
        self.color = color
        self.number = number
        self.badge = badge
        self.fill = fill
        self.edge = edge
        self.text = text
        self.ndigits = ndigits


class NumberHandler(HandlerBase):
    """Draws a :class:`NumberHandle` inside a legend."""

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        cy = -ydescent + height / 2
        if orig_handle.badge and orig_handle.number is not None:
            cx = -xdescent + width / 2
            circle = Line2D(
                [cx],
                [cy],
                marker="o",
                markersize=circle_diameter(fontsize, orig_handle.ndigits) * 0.92,
                markerfacecolor=orig_handle.fill,
                markeredgecolor=orig_handle.edge,
                markeredgewidth=0.6,
                linestyle="none",
                transform=trans,
            )
            num = Text(
                cx,
                cy,
                str(orig_handle.number),
                ha="center",
                va="center_baseline",
                fontsize=fontsize * 0.92,
                color=orig_handle.text,
                transform=trans,
            )
            return [circle, num]
        dot = Line2D(
            [-xdescent + 0.4 * fontsize],
            [cy],
            marker="o",
            markersize=0.8 * fontsize,
            markerfacecolor=orig_handle.color,
            markeredgecolor="none",
            linestyle="none",
            transform=trans,
        )
        if orig_handle.number is None:
            return [dot]
        # y = 0 is the baseline that the legend aligns the entry text to.
        num = Text(
            -xdescent + width,
            0.0,
            str(orig_handle.number),
            ha="right",
            va="baseline",
            fontsize=fontsize,
            transform=trans,
        )
        return [dot, num]


def legend_handle_length(ndigits: int, numbered: bool = True, badge: bool = False) -> float:
    """Legend handle length, in font-size units, that fits the key."""
    if not numbered:
        return 0.8
    if badge:
        return circle_diameter(1.0, ndigits)
    return 1.15 + 0.62 * max(1, ndigits)
