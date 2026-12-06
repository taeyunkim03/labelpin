"""The Python side of the drag editor. No browser is involved here.

A browser drop arrives as a custom widget message. These tests send the same
messages by hand and check what happens to the labels, the file and the
state that goes back to the browser.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import labelpin as lp
from conftest import artists_with_gid, pixels

pytest.importorskip("anywidget")

PNG = b"\x89PNG\r\n\x1a\n"


def _item(editor, name):
    return next(item for item in editor.items if item["name"] == name)


def _drop(editor, name, dx, dy, kind="label"):
    """Simulate dragging a label, or its anchor, by ``(dx, dy)`` editor pixels."""
    item = _item(editor, name)
    x, y = (item["x"], item["y"]) if kind == "label" else (item["ax"], item["ay"])
    editor._handle_custom_msg(
        {"type": "move", "name": name, "kind": kind, "x": x + dx, "y": y + dy}, []
    )


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def numbered(spread, tmp_path):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    return labels, labels.edit(), path


# ------------------------------------------------------------------- opening


@pytest.mark.parametrize("style", ["text", "callout", "numbered", "boxed"])
def test_editor_opens_for_every_style(spread, style):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style=style)
    editor = labels.edit()
    assert isinstance(editor, lp.LabelEditor)
    assert editor.background.startswith(PNG)
    assert editor.canvas["width"] == pytest.approx(labels.fig.bbox.width)
    assert editor.canvas["height"] == pytest.approx(labels.fig.bbox.height)
    assert [item["name"] for item in editor.items] == labels.names
    for item in editor.items:
        assert item["sprite"].startswith("data:image/png;base64,")
        assert item["sw"] >= item["w"] and item["sh"] >= item["h"]
        assert item["shape"] == ("circle" if style == "numbered" else "rect")
    assert set(editor.look) == {"line_width", "dot_radius", "dot_edge"}
    assert {item["line_color"] for item in editor.items} == {"#333333"}
    assert "Not saved" in editor.status


def test_items_match_the_figure(numbered):
    labels, editor, _ = numbered
    height = labels.fig.bbox.height
    for item in editor.items:
        pos = labels.positions[item["name"]]
        px = labels.ax.transData.transform(pos["label"])
        assert item["x"] == pytest.approx(px[0])
        assert item["y"] == pytest.approx(height - px[1])
        anchor = labels.ax.transData.transform(pos["anchor"])
        assert item["ax"] == pytest.approx(anchor[0])
        assert item["ay"] == pytest.approx(height - anchor[1])
        assert np.allclose(editor.to_data(*editor.to_view(pos["label"])), pos["label"])


def test_background_has_no_labels_but_the_figure_keeps_them(numbered):
    import io

    from PIL import Image

    labels, editor, _ = numbered
    assert len(artists_with_gid(labels, "labelpin-label")) == 6
    for gid in ("labelpin-label", "labelpin-circle", "labelpin-leader", "labelpin-anchor"):
        assert all(a.get_visible() for a in artists_with_gid(labels, gid)), gid
    assert type(labels.fig.get_layout_engine()).__name__ == "ConstrainedLayoutEngine"

    def shot(with_labels: bool) -> np.ndarray:
        if not with_labels:
            return np.asarray(Image.open(io.BytesIO(editor.background)).convert("RGB"), float)
        # Freeze the layout like the editor does, so both pictures share one geometry.
        engine = labels.fig.get_layout_engine()
        labels.fig.set_layout_engine("none")
        buf = io.BytesIO()
        labels.fig.savefig(buf, format="png", dpi=labels.fig.dpi * editor._scale)
        labels.fig.set_layout_engine(engine)
        return np.asarray(Image.open(buf).convert("RGB"), float)

    bare, full = shot(False), shot(True)
    assert bare.shape == full.shape
    changed = np.abs(bare - full).sum(axis=2) > 30
    assert changed.any(), "the labels must be missing from the background"
    # Everything that differs lies where a label, a line or a dot is drawn. The
    # legend on the right is identical, which shows the axes did not shift.
    legend = labels.legend_artist.get_window_extent()
    x0 = int(legend.x0 * editor._scale)
    assert not changed[:, x0:].any()


def test_width_and_scale_options(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups)
    small = labels.edit(width=500, scale=1)
    big = labels.edit(width=500, scale=3)
    assert small.canvas["display_width"] == 500
    assert len(big.background) > len(small.background)


def test_status_reports_where_changes_go(spread, tmp_path):
    coords, groups = spread
    saved = lp.label_clusters(coords=coords, groups=groups, positions=tmp_path / "a.json")
    assert "Saved to" in saved.edit().status and "a.json" in saved.edit().status
    manual = lp.label_clusters(
        coords=coords, groups=groups, positions=tmp_path / "b.json", autosave=False
    )
    assert "Autosave is off" in manual.edit().status


# -------------------------------------------------------------------- moving


def test_dropping_a_label_moves_it_and_saves(numbered):
    labels, editor, path = numbered
    before = labels.positions["alpha"]
    view_before = (labels.ax.get_xlim(), labels.ax.get_ylim())
    background = editor.background
    _drop(editor, "alpha", 25.0, -10.0)

    after = labels.positions["alpha"]
    start = labels.ax.transData.transform(before["label"])
    end = labels.ax.transData.transform(after["label"])
    assert end - start == pytest.approx([25.0, 10.0], abs=0.2), "y is flipped between the two"
    assert after["anchor"] == before["anchor"]
    assert _read(path)["labels"]["alpha"]["label"] == pytest.approx(after["label"])
    assert _item(editor, "alpha")["x"] == pytest.approx(end[0])
    assert editor.can_undo is True
    assert (labels.ax.get_xlim(), labels.ax.get_ylim()) == view_before
    assert editor.background is background, "a move inside the view must not redraw the plot"
    for name in labels.names:
        if name != "alpha":
            assert (
                labels.positions[name]
                == lp.label_clusters(
                    coords=labels._inputs.coords,
                    groups=np.array(labels.names, dtype=object)[labels._inputs.codes],
                    positions=path,
                ).positions[name]
            )


def test_dropping_an_anchor_moves_only_the_anchor(numbered):
    labels, editor, path = numbered
    before = labels.positions["beta"]
    _drop(editor, "beta", 12.0, 8.0, kind="anchor")
    after = labels.positions["beta"]
    assert after["label"] == before["label"]
    assert after["anchor"] != before["anchor"]
    assert after["center"] == before["center"]
    assert _read(path)["labels"]["beta"]["anchor"] == pytest.approx(after["anchor"])
    item = _item(editor, "beta")
    px = labels.ax.transData.transform(after["anchor"])
    assert (item["ax"], item["ay"]) == pytest.approx((px[0], labels.fig.bbox.height - px[1]))


def test_a_drop_updates_the_real_figure(numbered):
    labels, editor, path = numbered
    before = pixels(labels)
    _drop(editor, "gamma", 30.0, 30.0)
    after = pixels(labels)
    assert not np.array_equal(before, after)
    again = lp.label_clusters(
        coords=labels._inputs.coords,
        groups=np.array(labels.names, dtype=object)[labels._inputs.codes],
        positions=path,
    )
    assert np.array_equal(pixels(again), after), "a rerun from the file must match the edit"


def test_leader_setting_is_passed_to_the_browser(spread):
    coords, groups = spread
    text = lp.label_clusters(coords=coords, groups=groups, style="text").edit()
    assert {item["leader"] for item in text.items} == {"auto"}
    assert all(item["pad"] > 0 for item in text.items)
    callout = lp.label_clusters(coords=coords, groups=groups, style="callout").edit()
    assert {item["leader"] for item in callout.items} == {True}
    off = lp.label_clusters(coords=coords, groups=groups, style="callout", leader=False).edit()
    assert {item["leader"] for item in off.items} == {False}
    no_dot = lp.label_clusters(coords=coords, groups=groups, style="callout", anchor_dot=False)
    assert {item["dot"] for item in no_dot.edit().items} == {False}


def test_dragging_a_text_label_away_gives_it_a_line(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="text")
    editor = labels.edit()
    assert artists_with_gid(labels, "labelpin-leader") == []
    _drop(editor, "alpha", 60.0, -40.0)
    assert len(artists_with_gid(labels, "labelpin-leader")) == 1
    editor.undo()
    assert artists_with_gid(labels, "labelpin-leader") == []


def test_dragging_past_the_edge_widens_the_view_and_redraws(numbered):
    labels, editor, _ = numbered
    background = editor.background
    xlim = labels.ax.get_xlim()
    item = _item(editor, "alpha")
    editor._handle_custom_msg(
        {"type": "move", "name": "alpha", "kind": "label", "x": 2.0, "y": item["y"]}, []
    )
    assert labels.ax.get_xlim()[0] < xlim[0]
    assert editor.background is not background
    assert editor.background.startswith(PNG)


# ------------------------------------------------------------ undo and reset


def test_undo_takes_back_moves_in_order(numbered):
    labels, editor, path = numbered
    start = labels.positions
    _drop(editor, "alpha", 20.0, 0.0)
    middle = labels.positions
    _drop(editor, "alpha", 0.0, 20.0, kind="anchor")
    assert labels._labels["alpha"].anchor is not None

    editor._handle_custom_msg({"type": "undo"}, [])
    assert labels.positions == middle
    assert labels._labels["alpha"].anchor is None
    assert "anchor" not in _read(path)["labels"]["alpha"]
    assert editor.can_undo is True

    editor._handle_custom_msg({"type": "undo"}, [])
    assert labels.positions == start
    assert editor.can_undo is False
    assert editor.undo() is False


def test_undo_restores_the_view_too(numbered):
    labels, editor, _ = numbered
    view = (labels.ax.get_xlim(), labels.ax.get_ylim())
    item = _item(editor, "alpha")
    editor._handle_custom_msg(
        {"type": "move", "name": "alpha", "kind": "label", "x": 2.0, "y": item["y"]}, []
    )
    assert (labels.ax.get_xlim(), labels.ax.get_ylim()) != view
    editor.undo()
    assert (labels.ax.get_xlim(), labels.ax.get_ylim()) == view


def test_reset_one_label_and_all_labels(numbered):
    labels, editor, _ = numbered
    start = labels.positions
    _drop(editor, "alpha", 30.0, 10.0)
    _drop(editor, "beta", -15.0, 25.0)
    moved_beta = labels.positions["beta"]

    editor._handle_custom_msg({"type": "reset", "names": ["alpha"]}, [])
    assert labels.positions["beta"] == moved_beta
    assert labels.positions["alpha"]["anchor"] == labels.positions["alpha"]["center"]

    editor._handle_custom_msg({"type": "reset"}, [])
    assert labels.positions == start

    editor.undo()
    assert labels.positions["beta"] == moved_beta


def test_fit_view_tightens_after_moves(numbered):
    labels, editor, path = numbered
    tight = (labels.ax.get_xlim(), labels.ax.get_ylim())
    item = _item(editor, "alpha")
    home = labels.positions["alpha"]["label"]

    editor._handle_custom_msg(
        {"type": "move", "name": "alpha", "kind": "label", "x": 2.0, "y": item["y"]}, []
    )
    wide = labels.ax.get_xlim()
    assert wide[0] < tight[0][0]

    back = editor.to_view(home)
    editor._handle_custom_msg(
        {"type": "move", "name": "alpha", "kind": "label", "x": back[0], "y": back[1]}, []
    )
    assert labels.positions["alpha"]["label"] == pytest.approx(home, abs=2e-3)
    assert labels.ax.get_xlim() == wide, "moving back must not shrink the view by itself"

    editor._handle_custom_msg({"type": "fit"}, [])
    assert np.allclose(labels.ax.get_xlim(), tight[0], atol=0.01)
    assert np.allclose(labels.ax.get_ylim(), tight[1], atol=0.01)
    assert _read(path)["view"]["xlim"] == pytest.approx(list(labels.ax.get_xlim()))
    editor.undo()
    assert labels.ax.get_xlim() == wide


# -------------------------------------------------------------------- errors


def test_bad_messages_do_not_break_the_editor(numbered):
    labels, editor, _ = numbered
    start = labels.positions
    editor._handle_custom_msg({"type": "move", "name": "nope", "kind": "label", "x": 1, "y": 1}, [])
    assert editor.status.startswith("Error")
    assert "nope" in editor.status
    editor._handle_custom_msg({"type": "move", "name": "alpha", "kind": "wing", "x": 1, "y": 1}, [])
    assert editor.status.startswith("Error")
    editor._handle_custom_msg({"type": "dance"}, [])
    editor._handle_custom_msg("not a dict", [])
    assert labels.positions == start
    _drop(editor, "alpha", 10.0, 10.0)
    assert "Saved to" in editor.status


def test_every_request_is_acknowledged(numbered, monkeypatch):
    _, editor, _ = numbered
    sent = []
    monkeypatch.setattr(editor, "send", lambda content, buffers=None: sent.append(content))
    _drop(editor, "alpha", 10.0, 0.0)
    editor._handle_custom_msg({"type": "undo"}, [])
    editor._handle_custom_msg({"type": "move", "name": "nope", "kind": "label", "x": 1, "y": 1}, [])
    assert sent == [{"type": "done"}] * 3


def test_sprites_are_cached_until_a_label_changes(numbered):
    labels, editor, _ = numbered
    first = _item(editor, "alpha")["sprite"]
    _drop(editor, "alpha", 10.0, 0.0)
    assert _item(editor, "alpha")["sprite"] is first
    labels.set("alpha", style="boxed", text="Alpha cells")
    editor.refresh()
    changed = _item(editor, "alpha")
    assert changed["sprite"] != first
    assert changed["shape"] == "rect" and changed["title"] == "Alpha cells"


def test_colored_lines_and_fills_reach_the_browser(spread):
    coords, groups = spread
    labels = lp.label_clusters(
        coords=coords,
        groups=groups,
        style="numbered",
        fill="cluster",
        line_color="cluster",
        colors={"alpha": "#aa0000"},
    )
    editor = labels.edit()
    assert _item(editor, "alpha")["line_color"] == "#aa0000"
    plain = lp.label_clusters(coords=coords, groups=groups, style="numbered").edit()
    assert _item(editor, "alpha")["sprite"] != _item(plain, "alpha")["sprite"]


def test_inline_backend_does_not_get_a_stale_copy(spread, tmp_path, monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt

    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered")
    labels.edit()
    assert plt.fignum_exists(labels.fig.number), "other backends keep their figure open"

    monkeypatch.setattr(
        matplotlib, "get_backend", lambda: "module://matplotlib_inline.backend_inline"
    )
    editor = labels.edit()
    assert not plt.fignum_exists(labels.fig.number)

    # The figure still works after it left pyplot's list.
    before = labels.positions["alpha"]["label"]
    _drop(editor, "alpha", 20, 10)
    assert labels.positions["alpha"]["label"] != before
    labels.savefig(tmp_path / "after.png")
    assert (tmp_path / "after.png").read_bytes().startswith(PNG)
    labels.edit()  # opening it again is fine


def test_dragging_pins_a_label_and_undo_or_reset_unpins_it(numbered):
    labels, editor, path = numbered
    _drop(editor, "alpha", 20.0, 0.0)
    _drop(editor, "beta", 0.0, 15.0, kind="anchor")
    assert labels.pinned == ["alpha"], "only a dragged label is pinned, not a dragged line end"
    assert _read(path)["labels"]["alpha"]["pinned"] is True

    editor._handle_custom_msg({"type": "undo"}, [])  # the anchor drag
    editor._handle_custom_msg({"type": "undo"}, [])  # the label drag
    assert labels.pinned == []
    assert "pinned" not in _read(path)["labels"]["alpha"]

    _drop(editor, "alpha", 20.0, 0.0)
    editor._handle_custom_msg({"type": "reset", "names": ["alpha"]}, [])
    assert labels.pinned == []
    editor._handle_custom_msg({"type": "undo"}, [])
    assert labels.pinned == ["alpha"], "undoing the reset brings the pin back"


def test_dark_axes_reach_the_browser(spread):
    import matplotlib.pyplot as plt

    coords, groups = spread
    fig, ax = plt.subplots()
    ax.set_facecolor("#101418")
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    editor = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="callout").edit()
    item = _item(editor, "alpha")
    assert item["line_color"] == "#d9d9d9"
    assert item["halo"] == "#101418"
    light = lp.label_clusters(coords=coords, groups=groups, style="callout").edit()
    assert _item(light, "alpha")["halo"] == "#ffffff"
    assert _item(light, "alpha")["line_color"] == "#333333"


def test_a_legend_past_the_figure_edge_is_still_shown(spread):
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    coords, groups = spread
    fig, ax = plt.subplots()  # no layout engine, like the axes scanpy returns
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    labels = lp.label_clusters(coords=coords, groups=groups, ax=ax, style="numbered")
    legend = labels.legend_artist.get_window_extent()
    assert legend.x1 > fig.bbox.width, "the legend sticks out on the right"

    editor = labels.edit()
    assert editor.canvas["width"] > legend.x1
    assert editor.canvas["height"] == fig.bbox.height
    image = Image.open(io.BytesIO(editor.background))
    assert image.size[0] == pytest.approx(editor.canvas["width"] * editor._scale, abs=1)
    assert image.size[1] == pytest.approx(editor.canvas["height"] * editor._scale, abs=1)

    # Coordinates still line up, so a drop lands where the mouse let go.
    item = _item(editor, "alpha")
    assert np.allclose(editor.to_data(item["x"], item["y"]), labels.positions["alpha"]["label"])
    before = labels.positions["alpha"]["label"]
    _drop(editor, "alpha", 25.0, 0.0)
    after = labels.positions["alpha"]["label"]
    kx = (ax.get_xlim()[1] - ax.get_xlim()[0]) / ax.get_window_extent().width
    assert after[0] - before[0] == pytest.approx(25.0 * kx, rel=0.02)
    assert after[1] == pytest.approx(before[1], abs=0.01)


def test_a_figure_that_fits_is_shown_as_is(numbered):
    labels, editor, _ = numbered
    assert editor._extra == (0.0, 0.0, 0.0, 0.0)
    assert editor.canvas["width"] == labels.fig.bbox.width
    assert editor.canvas["height"] == labels.fig.bbox.height
