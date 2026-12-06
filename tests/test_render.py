"""Drawing. Styles, leader lines, the numbered legend, overrides and export."""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import pytest

import labelpin as lp
from conftest import artists_with_gid, label_boxes, render
from labelpin._geometry import data_to_px
from labelpin._styles import Leader

STYLES = ["text", "callout", "numbered", "boxed"]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("leader", [None, True, False])
def test_every_style_renders_in_every_format(blobs, style, leader):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style=style, leader=leader)
    k = len(labels.names)
    assert len(artists_with_gid(labels, "labelpin-label")) == k
    leaders = artists_with_gid(labels, "labelpin-leader")
    if leader is True:
        assert len(leaders) == k
        assert len(artists_with_gid(labels, "labelpin-anchor")) == k
    elif leader is False:
        assert len(leaders) == 0
        assert len(artists_with_gid(labels, "labelpin-anchor")) == 0
    assert len(artists_with_gid(labels, "labelpin-circle")) == (k if style == "numbered" else 0)
    assert render(labels, "png").startswith(b"\x89PNG")
    assert render(labels, "pdf").startswith(b"%PDF")
    assert b"<svg" in render(labels, "svg")


def test_default_leaders_per_style(spread):
    coords, groups = spread
    callout = lp.label_clusters(coords=coords, groups=groups, style="callout")
    assert len(artists_with_gid(callout, "labelpin-leader")) == 6
    numbered = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    assert len(artists_with_gid(numbered, "labelpin-leader")) == 6
    for style in ("text", "boxed"):
        on_cluster = lp.label_clusters(coords=coords, groups=groups, style=style)
        assert len(artists_with_gid(on_cluster, "labelpin-leader")) == 0
        for name, entry in on_cluster.positions.items():
            assert np.allclose(entry["label"], entry["anchor"], atol=1e-3), name


def test_leader_appears_when_a_label_leaves_its_anchor(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="text")
    home = labels.positions["alpha"]["label"]
    assert len(artists_with_gid(labels, "labelpin-leader")) == 0
    labels.move("alpha", label=(home[0] + 4.0, home[1] + 4.0))
    assert len(artists_with_gid(labels, "labelpin-leader")) == 1
    assert len(artists_with_gid(labels, "labelpin-anchor")) == 1
    labels.move("alpha", label=home)
    assert len(artists_with_gid(labels, "labelpin-leader")) == 0


def test_anchor_dot_can_be_turned_off(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout", anchor_dot=False)
    assert len(artists_with_gid(labels, "labelpin-leader")) == 6
    assert len(artists_with_gid(labels, "labelpin-anchor")) == 0


def test_leader_line_stops_at_the_label_edge(spread):
    coords, groups = spread
    for style in ("callout", "boxed"):
        labels = lp.label_clusters(coords=coords, groups=groups, style=style, leader=True)
        labels.move("alpha", label=(5.0, 5.0))
        labels.fig.canvas.draw()
        renderer = labels.fig.canvas.get_renderer()
        owner = next(a for a in labels._labels["alpha"].artists if a.get_gid() == "labelpin-label")
        line = next(a for a in labels._labels["alpha"].artists if isinstance(a, Leader))
        box = owner.get_window_extent(renderer)
        path = line.arrow_patch.get_path()
        verts = line.arrow_patch.get_transform().transform(path.vertices)
        start = verts[0]
        center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
        assert not np.allclose(start, center, atol=1.0), "the line must not start at the center"
        inside = box.x0 + 0.5 < start[0] < box.x1 - 0.5 and box.y0 + 0.5 < start[1] < box.y1 - 0.5
        assert not inside, f"{style}: the line starts inside the label"


def test_numbered_circles_share_one_size(blobs):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    sizes = {c.get_markersize() for c in artists_with_gid(labels, "labelpin-circle")}
    assert len(sizes) == 1
    _, _, boxes = label_boxes(labels)
    assert np.allclose(boxes, boxes[0])


# --------------------------------------------------------------------- legend


def test_numbered_legend_lists_every_cluster(blobs):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    legend = labels.legend_artist
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == labels.names
    assert legend._ncols == 2
    shown = sorted(int(t.get_text()) for t in artists_with_gid(labels, "labelpin-label"))
    assert shown == list(range(1, 28))


def test_other_styles_have_no_legend(spread):
    coords, groups = spread
    for style in ("text", "callout", "boxed"):
        labels = lp.label_clusters(coords=coords, groups=groups, style=style)
        assert labels.legend_artist is None


def test_legend_options(spread):
    coords, groups = spread
    off = lp.label_clusters(coords=coords, groups=groups, style="numbered", legend=False)
    assert off.legend_artist is None
    on = off.legend(ncols=3, title="Cell type")
    assert on is off.legend_artist
    assert on._ncols == 3
    assert on.get_title().get_text() == "Cell type"
    custom = lp.label_clusters(
        coords=coords, groups=groups, style="numbered", legend_kwargs={"ncols": 2}
    )
    assert custom.legend_artist._ncols == 2


def test_legend_does_not_replace_an_existing_one(spread):
    coords, groups = spread
    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=2, label="cells")
    mine = ax.legend()
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered")
    assert ax.get_legend() is mine
    assert labels.legend_artist is not mine


def test_number_overrides(spread):
    coords, groups = spread
    labels = lp.label_clusters(
        coords=coords, groups=groups, style="numbered", numbers={"alpha": 42}
    )
    shown = sorted(int(t.get_text()) for t in artists_with_gid(labels, "labelpin-label"))
    assert shown == [2, 3, 4, 5, 6, 42]


# ------------------------------------------------------------------ overrides


def test_set_overrides_and_restores(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")

    labels.set("alpha", style="boxed", text="Alpha cells", fontsize=12)
    art = next(a for a in labels._labels["alpha"].artists if a.get_gid() == "labelpin-label")
    assert art.get_text() == "Alpha cells"
    assert art.get_fontsize() == 12
    assert art.get_bbox_patch() is not None
    assert "alpha" not in [t.get_text() for t in labels.legend_artist.get_texts()]
    assert len(artists_with_gid(labels, "labelpin-circle")) == 5

    labels.set("beta", visible=False)
    assert labels._labels["beta"].artists == []
    assert "beta" not in [t.get_text() for t in labels.legend_artist.get_texts()]

    labels.set("alpha", style=None, text=None, fontsize=None)
    labels.set("beta", visible=None)
    assert len(artists_with_gid(labels, "labelpin-circle")) == 6
    assert [t.get_text() for t in labels.legend_artist.get_texts()] == labels.names


def test_text_override_shows_in_the_numbered_legend(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    labels.set("alpha", text="Alpha cells")
    assert "Alpha cells" in [t.get_text() for t in labels.legend_artist.get_texts()]


def test_set_and_move_reject_bad_input(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups)
    with pytest.raises(KeyError, match="No cluster named 'nope'"):
        labels.set("nope", text="x")
    with pytest.raises(KeyError):
        labels.move("nope", label=(0, 0))
    with pytest.raises(KeyError):
        labels.reset(["nope"])
    with pytest.raises(ValueError, match="style must be one of"):
        labels.set("alpha", style="sparkly")


def test_draw_is_idempotent_and_remove_cleans_up(blobs):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    before = len(labels.ax.get_children())
    labels.draw()
    labels.draw()
    assert len(labels.ax.get_children()) == before
    labels.remove()
    for gid in ("labelpin-label", "labelpin-leader", "labelpin-anchor", "labelpin-circle"):
        assert artists_with_gid(labels, gid) == []
    assert labels.legend_artist is None
    labels.draw()
    assert len(labels.ax.get_children()) == before


def test_repr_and_positions(spread, tmp_path):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, positions=tmp_path / "p.json")
    assert "6 labels" in repr(labels)
    assert "p.json" in repr(labels)
    pos = labels.positions
    assert set(pos) == set(labels.names)
    assert set(pos["alpha"]) == {"label", "anchor", "center"}


# ----------------------------------------------------------------------- axes


def test_own_axes_draw_the_points_and_given_axes_do_not(spread):
    coords, groups = spread
    own = lp.label_clusters(coords=coords, groups=groups)
    assert len(own.ax.collections) == 1
    assert len(own.ax.collections[0].get_offsets()) == len(coords)

    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    given = lp.label_clusters(coords=coords, groups=groups, ax=ax)
    assert given.ax is ax and given.fig is fig
    assert len(ax.collections) == 1

    fig2, ax2 = plt.subplots()
    forced = lp.label_clusters(coords=coords, groups=groups, ax=ax2, scatter=True)
    assert len(forced.ax.collections) == 1

    fig3, ax3 = plt.subplots()
    ax3.scatter(coords[:, 0], coords[:, 1], s=2)
    off = lp.label_clusters(coords=coords, groups=groups, ax=ax3, scatter=False)
    assert len(off.ax.collections) == 1


def test_an_empty_axes_gets_the_points(spread):
    coords, groups = spread
    fig, ax = plt.subplots()
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered")
    assert len(ax.collections) == 1
    assert len(ax.collections[0].get_offsets()) == len(coords)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    assert xlim[0] < coords[:, 0].min() and xlim[1] > coords[:, 0].max()
    assert ylim[0] < coords[:, 1].min() and ylim[1] > coords[:, 1].max()
    for pos in labels.positions.values():
        assert xlim[0] < pos["label"][0] < xlim[1] and ylim[0] < pos["label"][1] < ylim[1]


@pytest.mark.parametrize("style", ["numbered", "callout", "text"])
def test_a_second_call_on_the_same_axes_replaces_the_labels(spread, style):
    coords, groups = spread
    fig, ax = plt.subplots(layout="constrained")
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    first = lp.label_clusters(coords=coords, groups=groups, ax=ax, style=style)
    children = len(ax.get_children())
    limits = (ax.get_xlim(), ax.get_ylim())
    positions = first.positions

    for _ in range(2):
        again = lp.label_clusters(coords=coords, groups=groups, ax=ax, style=style)
        assert len(ax.get_children()) == children, "no second set of labels"
        assert len(artists_with_gid(again, "labelpin-label")) == 6
        assert (ax.get_xlim(), ax.get_ylim()) == limits, "the view does not creep"
        assert again.positions == positions
    assert first.legend_artist is None
    assert len(ax._labelpin_sets) == 1


def test_replacing_works_across_styles(spread):
    coords, groups = spread
    fig, ax = plt.subplots(layout="constrained")
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered")
    boxed = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="boxed")
    assert artists_with_gid(boxed, "labelpin-circle") == []
    assert len(artists_with_gid(boxed, "labelpin-label")) == 6
    assert ax.get_legend() is None and not ax.artists


def test_labels_for_another_groupby_are_kept(fake_adata):
    fake_adata.obs["lineage"] = [
        "left" if x < 5 else "right" for x in fake_adata.obsm["X_umap"][:, 0]
    ]
    fig, ax = plt.subplots()
    xy = fake_adata.obsm["X_umap"]
    ax.scatter(xy[:, 0], xy[:, 1], s=2)
    fine = lp.label_clusters(fake_adata, groupby="cell_type", ax=ax, style="text")
    coarse = lp.label_clusters(fake_adata, groupby="lineage", ax=ax, style="boxed")
    assert len(artists_with_gid(fine, "labelpin-label")) == 6 + len(coarse.names)
    assert len(ax._labelpin_sets) == 2


def test_remove_gives_the_view_back_and_draw_restores(blobs):
    coords, groups = blobs
    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    before = (ax.get_xlim(), ax.get_ylim())
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered")
    grown = (ax.get_xlim(), ax.get_ylim())
    assert grown != before
    labels.remove()
    assert (ax.get_xlim(), ax.get_ylim()) == before
    labels.draw()
    assert (ax.get_xlim(), ax.get_ylim()) == grown
    assert len(artists_with_gid(labels, "labelpin-label")) == len(labels.names)


def test_dark_axes_get_light_lines_and_text(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    fig, ax = plt.subplots()
    ax.set_facecolor("#101418")
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout")
    line = next(a for a in labels._labels["alpha"].artists if isinstance(a, Leader))
    assert to_hex(line.arrow_patch.get_edgecolor()) == to_hex("0.85")
    assert to_hex(_label_art(labels, "alpha").get_color()) == "#ffffff"
    halo = artists_with_gid(labels, "labelpin-halo")[0]
    assert to_hex(halo.get_path_effects()[0]._gc["foreground"]) == "#101418"
    dot = next(a for a in labels._labels["alpha"].artists if a.get_gid() == "labelpin-anchor")
    assert to_hex(dot.get_markeredgecolor()) == "#101418"

    # Text on a white box or circle stays dark.
    boxed = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="boxed")
    assert to_hex(_label_art(boxed, "alpha").get_color()) == "#000000"

    # An explicit color always wins.
    red = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout", line_color="red")
    line = next(a for a in red._labels["alpha"].artists if isinstance(a, Leader))
    assert to_hex(line.arrow_patch.get_edgecolor()) == "#ff0000"


def test_a_see_through_axes_uses_the_figure_color(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    fig, ax = plt.subplots(facecolor="black")
    ax.set_facecolor("none")
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout")
    assert to_hex(_label_art(labels, "alpha").get_color()) == "#ffffff"


def test_light_axes_look_as_before(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout")
    line = next(a for a in labels._labels["alpha"].artists if isinstance(a, Leader))
    assert to_hex(line.arrow_patch.get_edgecolor()) == to_hex("0.2")
    assert to_hex(_label_art(labels, "alpha").get_color()) == "#000000"


def test_excluded_cells_are_drawn_gray(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, exclude=["beta"])
    assert "beta" not in labels.names
    assert len(labels.ax.collections) == 2
    assert len(labels.ax.collections[0].get_offsets()) == 200


@pytest.mark.parametrize("style", ["callout", "numbered"])
def test_limits_grow_to_hold_the_labels(blobs, style):
    coords, groups = blobs
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    labels.fig.canvas.draw()
    box = labels.ax.get_window_extent()
    _, centers, sizes = label_boxes(labels)
    assert (centers[:, 0] - sizes[:, 0] / 2 >= box.x0 - 1).all()
    assert (centers[:, 0] + sizes[:, 0] / 2 <= box.x1 + 1).all()
    assert (centers[:, 1] - sizes[:, 1] / 2 >= box.y0 - 1).all()
    assert (centers[:, 1] + sizes[:, 1] / 2 <= box.y1 + 1).all()


def test_limits_can_be_left_alone(blobs):
    coords, groups = blobs
    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=1)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered", expand_limits=False)
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim


def test_moving_a_label_only_ever_widens_the_view(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="text")
    xlim, ylim = labels.ax.get_xlim(), labels.ax.get_ylim()
    home = labels.positions["alpha"]["label"]

    labels.move("beta", label=(11.0, 1.0))
    assert labels.ax.get_xlim() == xlim, "a move inside the view must not change it"
    assert labels.ax.get_ylim() == ylim

    labels.move("alpha", label=(-40.0, 0.0))
    wide = labels.ax.get_xlim()
    assert wide[0] < -40
    labels.move("alpha", label=home)
    assert labels.ax.get_xlim() == wide, "the view must not shrink on its own"

    labels.reset("beta")
    labels.fit_view()
    assert np.allclose(labels.ax.get_xlim(), xlim)
    assert np.allclose(labels.ax.get_ylim(), ylim)


def test_inverted_axes_stay_inverted(spread):
    coords, groups = spread
    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    ax.invert_yaxis()
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout")
    lo, hi = ax.get_ylim()
    assert lo > hi
    labels.fig.canvas.draw()
    px = data_to_px(ax, [labels.positions["alpha"]["label"]])[0]
    assert np.isfinite(px).all()


def test_styling_options_reach_the_artists(spread):
    coords, groups = spread
    labels = lp.label_clusters(
        coords=coords,
        groups=groups,
        style="boxed",
        leader=True,
        fontsize=12,
        text_color="navy",
        line_color="red",
        line_width=2.0,
        fill="#eeeeee",
        edge_color="cluster",
        text_kwargs={"fontweight": "bold"},
        colors={"alpha": "#123456"},
    )
    art = next(a for a in labels._labels["alpha"].artists if a.get_gid() == "labelpin-label")
    assert art.get_fontsize() == 12
    assert art.get_color() == "navy"
    assert art.get_fontweight() == "bold"
    from matplotlib.colors import to_hex

    assert to_hex(art.get_bbox_patch().get_edgecolor()) == "#123456"
    assert to_hex(art.get_bbox_patch().get_facecolor()) == "#eeeeee"
    line = next(a for a in labels._labels["alpha"].artists if isinstance(a, Leader))
    assert to_hex(line.arrow_patch.get_edgecolor()) == "#ff0000"
    assert line.arrow_patch.get_linewidth() == 2.0


def test_text_outline_can_be_turned_off(spread):
    coords, groups = spread
    on = lp.label_clusters(coords=coords, groups=groups, style="text")
    off = lp.label_clusters(coords=coords, groups=groups, style="text", outline=0)
    assert len(artists_with_gid(on, "labelpin-halo")) == 6
    assert len(artists_with_gid(off, "labelpin-halo")) == 0
    for art in artists_with_gid(on, "labelpin-label"):
        assert not art.get_path_effects(), "path effects would turn the label into shapes"


# --------------------------------------------------------------------- export


def test_savefig_keeps_text_editable_and_rasterizes_points(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    coords, groups = lp.datasets.blobs(27, 60000, seed=3)
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout")
    scatter = labels.ax.collections[0]
    scatter.set_rasterized(False)

    plain = io.BytesIO()
    labels.fig.savefig(plain, format="pdf")
    out = tmp_path / "figure.pdf"
    labels.savefig(out)
    assert scatter.get_rasterized() is False, "savefig must restore the collection"
    assert out.stat().st_size < len(plain.getvalue())

    page = pypdf.PdfReader(str(out)).pages[0]
    text = page.extract_text()
    assert "Cell type 12" in text
    fonts = page["/Resources"]["/Font"]
    subtypes = {fonts[k].get_object()["/Subtype"] for k in fonts}
    assert "/Type3" not in subtypes, "text must stay editable, not become Type 3 outlines"
    assert len(page["/Resources"]["/XObject"]) >= 1, "the points should be an embedded image"


def test_savefig_writes_svg_text_and_png(tmp_path, spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout")
    labels.savefig(tmp_path / "f.svg")
    svg = (tmp_path / "f.svg").read_text()
    assert "<text" in svg and "alpha" in svg
    labels.savefig(tmp_path / "f.png", dpi=60, rasterize_points=False)
    assert (tmp_path / "f.png").read_bytes().startswith(b"\x89PNG")


def test_rasterize_points_helper(blobs):
    coords, groups = blobs
    fig, ax = plt.subplots()
    big = ax.scatter(coords[:, 0], coords[:, 1], s=1)
    small = ax.scatter(coords[:10, 0], coords[:10, 1], s=1)
    touched = lp.rasterize_points(ax, min_points=1000)
    assert touched == [big]
    assert big.get_rasterized() and not small.get_rasterized()
    assert lp.rasterize_points(ax, min_points=1000) == []


def test_edit_explains_a_broken_widget_install(spread, monkeypatch):
    import builtins

    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.endswith("_editor") or name in ("anywidget", "ipywidgets"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="pip install anywidget ipywidgets"):
        labels.edit()


# ------------------------------------------------------- colors and the legend


def _label_art(labels, name):
    return next(a for a in labels._labels[name].artists if a.get_gid() == "labelpin-label")


def test_fill_can_match_the_cluster_color(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    colors = {"alpha": "#1f2a60", "beta": "#ffe680"}
    boxed = lp.label_clusters(
        coords=coords, groups=groups, style="boxed", fill="cluster", colors=colors
    )
    assert to_hex(_label_art(boxed, "alpha").get_bbox_patch().get_facecolor()) == "#1f2a60"
    assert to_hex(_label_art(boxed, "beta").get_bbox_patch().get_facecolor()) == "#ffe680"
    assert _label_art(boxed, "alpha").get_color() == "white", "light text on a dark fill"
    assert _label_art(boxed, "beta").get_color() == "black", "dark text on a light fill"

    numbered = lp.label_clusters(
        coords=coords, groups=groups, style="numbered", fill="cluster", colors=colors
    )
    circle = next(a for a in numbered._labels["alpha"].artists if a.get_gid() == "labelpin-circle")
    assert to_hex(circle.get_markerfacecolor()) == "#1f2a60"
    assert _label_art(numbered, "alpha").get_color() == "white"


def test_fill_is_white_by_default_and_takes_any_color(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    plain = lp.label_clusters(coords=coords, groups=groups, style="boxed")
    assert to_hex(_label_art(plain, "alpha").get_bbox_patch().get_facecolor()) == "#ffffff"
    assert _label_art(plain, "alpha").get_color() == "black"
    custom = lp.label_clusters(coords=coords, groups=groups, style="numbered", fill="#222222")
    circle = artists_with_gid(custom, "labelpin-circle")[0]
    assert to_hex(circle.get_markerfacecolor()) == "#222222"
    assert artists_with_gid(custom, "labelpin-label")[0].get_color() == "white"


def test_edge_text_and_line_can_match_the_cluster_color(spread):
    from matplotlib.colors import to_hex

    coords, groups = spread
    labels = lp.label_clusters(
        coords=coords,
        groups=groups,
        style="callout",
        text_color="cluster",
        line_color="cluster",
        colors={"alpha": "#aa0000"},
    )
    assert _label_art(labels, "alpha").get_color() == "#aa0000"
    line = next(a for a in labels._labels["alpha"].artists if isinstance(a, Leader))
    assert to_hex(line.arrow_patch.get_edgecolor()) == "#aa0000"
    dot = next(a for a in labels._labels["alpha"].artists if a.get_gid() == "labelpin-anchor")
    assert to_hex(dot.get_markerfacecolor()) == "#aa0000"

    numbered = lp.label_clusters(
        coords=coords,
        groups=groups,
        style="numbered",
        edge_color="cluster",
        colors={"alpha": "#aa0000"},
    )
    circle = next(a for a in numbered._labels["alpha"].artists if a.get_gid() == "labelpin-circle")
    assert to_hex(circle.get_markeredgecolor()) == "#aa0000"
    assert to_hex(circle.get_markerfacecolor()) == "#ffffff"


def test_contrast_color():
    from labelpin._styles import contrast_color

    assert contrast_color("white") == "black"
    assert contrast_color("yellow") == "black"
    assert contrast_color("black") == "white"
    assert contrast_color("navy") == "white"
    assert contrast_color("#1f77b4") in ("black", "white")


@pytest.mark.parametrize("style", ["text", "callout", "boxed"])
def test_any_style_can_have_a_legend(spread, style):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style=style, legend=True)
    legend = labels.legend_artist
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == labels.names
    assert all(h.number is None for h in labels._legend_keys), (
        "only the numbered style shows numbers"
    )
    assert render(labels, "png").startswith(b"\x89PNG")
    assert labels.fig.get_size_inches()[0] > 7.0, "the figure is widened to fit the legend"


def test_legend_can_be_added_and_removed_later(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="boxed")
    assert labels.legend_artist is None
    assert labels.legend() is labels.legend_artist is not None
    assert labels.legend(False) is None
    assert labels.legend_artist is None

    numbered = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    assert numbered.legend_artist is not None
    numbered.legend(False)
    assert numbered.legend_artist is None
    assert len(artists_with_gid(numbered, "labelpin-circle")) == 6
    numbered.legend(True, ncols=2)
    assert numbered.legend_artist._ncols == 2


def test_filled_numbers_use_matching_legend_keys(spread):
    coords, groups = spread
    labels = lp.label_clusters(
        coords=coords, groups=groups, style="numbered", fill="cluster", colors={"alpha": "#1f2a60"}
    )
    handles = labels._legend_keys
    assert all(h.badge for h in handles)
    assert handles[0].fill == "#1f2a60" and handles[0].text == "white"
    assert [h.number for h in handles] == [1, 2, 3, 4, 5, 6]
    assert render(labels, "pdf").startswith(b"%PDF")
    plain = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    assert not any(h.badge for h in plain._legend_keys)
