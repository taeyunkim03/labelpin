"""The positions file. Format, round trips and mismatch handling."""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pytest

import labelpin as lp
from conftest import pixels
from labelpin import _store


def _read(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _shift_cluster(coords, groups, name, dx, dy):
    out = coords.copy()
    out[groups == name] += [dx, dy]
    return out


# ------------------------------------------------------------------ low level


def test_fingerprint_is_stable_and_sensitive():
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(300, 2))
    assert _store.fingerprint(xy) == _store.fingerprint(xy.copy())
    assert _store.fingerprint(xy)["n_obs"] == 300
    moved = xy.copy()
    moved[0] += 1.0
    assert _store.fingerprint(moved)["hash"] != _store.fingerprint(xy)["hash"]
    assert _store.fingerprint(xy[:-1]) != _store.fingerprint(xy)
    assert _store.fingerprint(np.full((3, 2), np.nan)) == {"n_obs": 3, "hash": ""}


def test_coord_decimals_scale_with_span():
    assert _store.coord_decimals(np.array([[0.0, 0.0], [20.0, 20.0]])) == 3
    assert _store.coord_decimals(np.array([[0.0, 0.0], [0.5, 0.5]])) == 5
    assert _store.coord_decimals(np.array([[0.0, 0.0], [5000.0, 1.0]])) == 1


def test_dumps_is_valid_json_with_one_label_per_line():
    doc = {
        "schema_version": 1,
        "groupby": "cell_type",
        "fingerprint": {"n_obs": 3, "hash": "abc"},
        "labels": {
            "CD4+ T": {"center": [1.0, 2.0], "label": [3.5, -4.25]},
            'odd "name"': {
                "center": [0.0, 0.0],
                "label": [1.0, 1.0],
                "text": "α/β",
                "visible": False,
            },
        },
    }
    text = _store.dumps(doc)
    assert json.loads(text) == doc
    lines = text.splitlines()
    assert sum('"center"' in line for line in lines) == 2
    assert any(line.strip().startswith('"CD4+ T": {"center": [1.0, 2.0]') for line in lines)
    assert "α/β" in text


def test_write_skips_unchanged_content(tmp_path):
    path = tmp_path / "sub" / "labels.json"
    doc = {"schema_version": 1, "labels": {"a": {"center": [0.0, 0.0], "label": [1.0, 1.0]}}}
    assert _store.write(path, doc) is True
    stamp = os.stat(path).st_mtime_ns
    assert _store.write(path, doc) is False
    assert os.stat(path).st_mtime_ns == stamp
    doc["labels"]["a"]["label"] = [2.0, 2.0]
    assert _store.write(path, doc) is True
    assert not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]


def test_load_missing_file_returns_none(tmp_path):
    assert _store.load(tmp_path / "nope.json") is None


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{not json", "not valid JSON"),
        ('{"schema_version": 1}', "does not look like"),
        ('{"labels": {}}', "no schema_version"),
        ('{"schema_version": 99, "labels": {}}', "upgrade labelpin"),
        ('{"schema_version": 1, "labels": []}', "malformed"),
        ('{"schema_version": 1, "labels": {"a": {"label": [0, 0]}}}', "malformed entry"),
    ],
)
def test_load_rejects_bad_files(tmp_path, content, match):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(lp.PositionsFileError, match=match):
        _store.load(path)
    coords = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(lp.PositionsFileError):
        lp.label_clusters(coords=coords, groups=["a", "a"], positions=path)


# ----------------------------------------------------------------- round trip


@pytest.mark.parametrize("style", ["text", "callout", "numbered", "boxed"])
def test_round_trip_reproduces_the_figure(tmp_path, blobs, style):
    coords, groups = blobs
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style=style, positions=path)
    doc = _read(path)
    assert doc["schema_version"] == lp.SCHEMA_VERSION
    assert doc["style"] == style
    assert doc["anchor"] == "median"
    assert list(doc["labels"]) == first.names

    stamp = os.stat(path).st_mtime_ns
    second = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert second.style == style
    assert second.positions == first.positions
    assert second.report == {"new": [], "moved": [], "orphans": [], "restyled": []}
    assert os.stat(path).st_mtime_ns == stamp, "an unchanged reload must not rewrite the file"
    assert np.array_equal(pixels(first), pixels(second))


def test_no_file_without_positions(tmp_path, spread, monkeypatch):
    monkeypatch.chdir(tmp_path)
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups)
    labels.move("alpha", label=(1.0, 1.0))
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="No positions file"):
        labels.save()
    labels.save(tmp_path / "later.json")
    assert (tmp_path / "later.json").exists()


def test_moves_and_overrides_are_saved(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    labels.move("alpha", label=(3.0, -4.0), anchor=(0.5, 0.25))
    labels.set("beta", style="boxed", text="Beta cells", fontsize=11)
    labels.set("gamma", visible=False)
    doc = _read(path)
    assert doc["labels"]["alpha"]["label"] == [3.0, -4.0]
    assert doc["labels"]["alpha"]["anchor"] == [0.5, 0.25]
    assert doc["labels"]["beta"]["style"] == "boxed"
    assert doc["labels"]["beta"]["text"] == "Beta cells"
    assert doc["labels"]["beta"]["fontsize"] == 11.0
    assert doc["labels"]["gamma"]["visible"] is False
    assert "anchor" not in doc["labels"]["beta"]

    again = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert again.positions["alpha"]["label"] == (3.0, -4.0)
    assert again.positions["alpha"]["anchor"] == (0.5, 0.25)
    assert again._labels["beta"].style == "boxed"
    assert again._labels["beta"].text == "Beta cells"
    assert again._labels["gamma"].visible is False
    assert np.array_equal(pixels(labels), pixels(again))

    again.set("beta", style=None, text=None, fontsize=None)
    assert "style" not in _read(path)["labels"]["beta"]


def test_autosave_off(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, positions=path, autosave=False)
    assert not path.exists()
    labels.move("alpha", label=(1.0, 2.0))
    assert not path.exists()
    labels.save()
    assert _read(path)["labels"]["alpha"]["label"] == [1.0, 2.0]


def test_explicit_arguments_beat_the_file(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    labels = lp.label_clusters(coords=coords, groups=groups, style="text", positions=path)
    assert labels.style == "text"
    assert _read(path)["style"] == "text"


# ------------------------------------------------------ style and layout change


def test_a_new_style_places_untouched_labels_again(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    numbered = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    fresh = lp.label_clusters(coords=coords, groups=groups, style="text")

    switched = lp.label_clusters(coords=coords, groups=groups, style="text", positions=path)
    assert switched.report["restyled"] == switched.names
    assert switched.positions == fresh.positions, "same as a first run with this style"
    assert switched.positions != numbered.positions
    assert pixels(switched).tobytes() == pixels(fresh).tobytes()

    # The file now belongs to the new style, so the next run changes nothing.
    again = lp.label_clusters(coords=coords, groups=groups, style="text", positions=path)
    assert again.report["restyled"] == []
    assert again.positions == switched.positions


def test_hand_placed_labels_survive_a_style_change(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    assert labels.pinned == []
    labels.move("alpha", label=(4.0, 5.0))
    labels.move("beta", anchor=(10.5, 0.5))
    assert labels.pinned == ["alpha"], "moving only the line end does not pin the label"
    saved = _read(path)["labels"]
    assert saved["alpha"]["pinned"] is True
    assert "pinned" not in saved["beta"]
    untouched = labels.positions["gamma"]["label"]

    text = lp.label_clusters(coords=coords, groups=groups, style="text", positions=path)
    assert text.pinned == ["alpha"]
    assert text.positions["alpha"]["label"] == (4.0, 5.0)
    assert text.positions["beta"]["anchor"] == (10.5, 0.5), "a moved line end is kept too"
    assert text.positions["gamma"]["label"] != untouched
    assert sorted(text.report["restyled"]) == ["beta", "delta", "epsilon", "gamma", "zeta"]

    back = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    assert back.positions["alpha"]["label"] == (4.0, 5.0)
    assert back.pinned == ["alpha"]


def test_reset_unpins(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    home = labels.positions["alpha"]["label"]
    labels.move("alpha", label=(4.0, 5.0))
    labels.reset("alpha")
    assert labels.pinned == []
    assert np.allclose(labels.positions["alpha"]["label"], home, atol=0.1), "back by its cluster"
    assert "pinned" not in _read(path)["labels"]["alpha"]


def test_layout_is_remembered_and_a_new_one_places_labels_again(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    assert "layout" not in _read(path), "the default layout is not written down"

    near = lp.label_clusters(
        coords=coords, groups=groups, style="callout", layout="near", positions=path
    )
    assert near.report["restyled"] == near.names
    assert _read(path)["layout"] == "near"
    fresh = lp.label_clusters(coords=coords, groups=groups, style="callout", layout="near")
    assert near.positions == fresh.positions

    again = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert again.report["restyled"] == [], "no layout given, so the stored one is used"
    assert again.positions == near.positions

    ring = lp.label_clusters(coords=coords, groups=groups, layout="ring", positions=path)
    assert ring.report["restyled"] == ring.names
    assert _read(path)["layout"] == "ring"


def test_one_label_with_a_new_style_is_placed_again_unless_pinned(spread):
    coords, groups = spread
    labels = lp.label_clusters(coords=coords, groups=groups, style="text")
    on_cluster = labels.positions["alpha"]["label"]
    labels.set("alpha", style="callout")
    assert labels.positions["alpha"]["label"] != on_cluster, "a callout sits beside the data"
    labels.set("alpha", style=None)
    assert labels.positions["alpha"]["label"] == on_cluster

    labels.move("beta", label=(12.0, 3.0))
    labels.set("beta", style="callout")
    assert labels.positions["beta"]["label"] == (12.0, 3.0)


def test_hidden_labels_keep_their_entry_through_a_style_change(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    labels = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    labels.set("alpha", visible=False)
    text = lp.label_clusters(coords=coords, groups=groups, style="text", positions=path)
    assert "alpha" not in text.report["restyled"]
    assert _read(path)["labels"]["alpha"]["visible"] is False


# ------------------------------------------------------- clusters come and go


def test_new_cluster_is_placed_and_added(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    keep = groups != "zeta"
    first = lp.label_clusters(coords=coords[keep], groups=groups[keep], positions=path)
    assert "zeta" not in _read(path)["labels"]
    second = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert second.report["new"] == ["zeta"]
    assert "zeta" in _read(path)["labels"]
    for name in first.names:
        assert second.positions[name]["label"] == first.positions[name]["label"]


def test_orphans_are_kept_until_pruned(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, positions=path)
    keep = groups != "zeta"
    with pytest.warns(lp.LabelpinWarning, match="no matching cluster"):
        labels = lp.label_clusters(coords=coords[keep], groups=groups[keep], positions=path)
    assert labels.report["orphans"] == ["zeta"]
    assert "zeta" in _read(path)["labels"]
    labels.move("alpha", label=(1.0, 1.0))
    assert "zeta" in _read(path)["labels"], "saving must not drop orphans"
    assert labels.prune() == ["zeta"]
    assert "zeta" not in _read(path)["labels"]
    assert labels.prune() == []


# ------------------------------------------------------------------- mismatch


def test_dropping_a_few_cells_is_not_a_mismatch(tmp_path, blobs):
    coords, groups = blobs
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    keep = np.ones(len(coords), dtype=bool)
    keep[::400] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        second = lp.label_clusters(coords=coords[keep], groups=groups[keep], positions=path)
    assert second.report["moved"] == []
    assert second.positions.keys() == first.positions.keys()
    for name in first.names:
        assert second.positions[name]["label"] == first.positions[name]["label"]


def test_warn_keeps_saved_positions_and_leaves_the_file_alone(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    before = path.read_text()
    moved = _shift_cluster(coords, groups, "beta", 3.0, 4.0)
    with pytest.warns(lp.LabelpinWarning, match="have moved"):
        second = lp.label_clusters(coords=moved, groups=groups, positions=path)
    assert second.report["moved"] == ["beta"]
    assert second.positions["beta"]["label"] == first.positions["beta"]["label"]
    assert path.read_text() == before

    second.save()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        third = lp.label_clusters(coords=moved, groups=groups, positions=path)
    assert third.report["moved"] == []


def test_reset_places_only_the_moved_cluster_again(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    first.move("beta", label=(10.0, 4.0), anchor=(10.5, 0.5))
    moved = _shift_cluster(coords, groups, "beta", 3.0, 4.0)
    second = lp.label_clusters(coords=moved, groups=groups, positions=path, on_mismatch="reset")
    assert second.report["moved"] == ["beta"]
    assert second.positions["beta"]["label"] != (10.0, 4.0)
    assert second._labels["beta"].anchor is None
    for name in first.names:
        if name != "beta":
            assert second.positions[name]["label"] == first.positions[name]["label"]
    doc = _read(path)
    assert "anchor" not in doc["labels"]["beta"]
    assert np.allclose(
        doc["labels"]["beta"]["center"], second.positions["beta"]["center"], atol=1e-3
    )


def test_relative_keeps_the_offset_from_the_cluster(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    first.move("beta", anchor=(10.5, 0.5))
    old = first.positions["beta"]
    moved = _shift_cluster(coords, groups, "beta", 3.0, 4.0)
    second = lp.label_clusters(coords=moved, groups=groups, positions=path, on_mismatch="relative")
    new = second.positions["beta"]
    assert np.allclose(np.subtract(new["label"], old["label"]), [3.0, 4.0], atol=2e-3)
    assert np.allclose(np.subtract(new["anchor"], old["anchor"]), [3.0, 4.0], atol=2e-3)
    assert np.allclose(_read(path)["labels"]["beta"]["label"], new["label"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        third = lp.label_clusters(coords=moved, groups=groups, positions=path)
    assert third.report["moved"] == []


def test_new_embedding_flags_every_cluster(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, positions=path)
    rotated = coords @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [5.0, -3.0]
    with pytest.warns(lp.LabelpinWarning, match=r"6 cluster\(s\) have moved"):
        labels = lp.label_clusters(coords=rotated, groups=groups, positions=path)
    assert sorted(labels.report["moved"]) == sorted(labels.names)


def test_mismatch_tolerance(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, positions=path)
    nudged = _shift_cluster(coords, groups, "beta", 0.6, 0.0)  # about 2.6 percent of the span
    with pytest.warns(lp.LabelpinWarning):
        lp.label_clusters(coords=nudged, groups=groups, positions=path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = lp.label_clusters(coords=nudged, groups=groups, positions=path, mismatch_tol=0.05)
    assert labels.report["moved"] == []


def test_changing_the_anchor_method_is_not_a_mismatch(tmp_path, blobs):
    coords, groups = blobs
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, anchor="median", positions=path)
    keep = np.ones(len(coords), dtype=bool)
    keep[::500] = False  # break the exact fingerprint so centers get compared
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        second = lp.label_clusters(
            coords=coords[keep], groups=groups[keep], anchor="densest", positions=path
        )
    assert second.report["moved"] == []
    assert second.positions["Cell type 1"]["label"] == first.positions["Cell type 1"]["label"]


def test_groupby_mismatch_warns(tmp_path, fake_adata):
    path = tmp_path / "labels.json"
    lp.label_clusters(fake_adata, groupby="cell_type", positions=path)
    assert _read(path)["groupby"] == "cell_type"
    assert _read(path)["basis"] == "X_umap"
    fake_adata.obs["other"] = fake_adata.obs["cell_type"]
    with pytest.warns(lp.LabelpinWarning, match="groupby"):
        lp.label_clusters(fake_adata, groupby="other", positions=path)


# ----------------------------------------------------------------------- view


def test_the_view_is_saved_and_restored(tmp_path, blobs):
    coords, groups = blobs
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="numbered", positions=path)
    view = _read(path)["view"]
    assert view["xlim"] == pytest.approx(list(first.ax.get_xlim()))
    assert view["ylim"] == pytest.approx(list(first.ax.get_ylim()))

    first.move("Cell type 1", label=(-30.0, 0.0))
    wide = first.ax.get_xlim()
    first.move("Cell type 1", label=(-9.0, 2.0))
    assert first.ax.get_xlim() == wide
    assert _read(path)["view"]["xlim"] == pytest.approx(list(wide))

    second = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert second.ax.get_xlim() == wide, "the spare room chosen while editing is kept"
    assert np.array_equal(pixels(first), pixels(second))


def test_a_saved_view_that_no_longer_fits_is_replaced(tmp_path, blobs):
    import matplotlib.pyplot as plt

    coords, groups = blobs
    path = tmp_path / "labels.json"
    lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    saved = _read(path)["view"]

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.scatter(coords[:, 0], coords[:, 1], s=1)
    small = lp.label_clusters(coords=coords, groups=groups, ax=ax, positions=path)
    span_saved = saved["xlim"][1] - saved["xlim"][0]
    span_small = small.ax.get_xlim()[1] - small.ax.get_xlim()[0]
    assert span_small > span_saved, "labels take more room on a smaller figure"
    assert _read(path)["view"]["xlim"] == pytest.approx(list(small.ax.get_xlim()))
    assert small.positions["Cell type 1"]["label"] == pytest.approx(
        _read(path)["labels"]["Cell type 1"]["label"]
    )


def test_no_view_is_stored_when_limits_are_left_alone(tmp_path, spread):
    import matplotlib.pyplot as plt

    coords, groups = spread
    path = tmp_path / "labels.json"
    fig, ax = plt.subplots()
    ax.scatter(coords[:, 0], coords[:, 1], s=2)
    lp.label_clusters(coords=coords, groups=groups, ax=ax, positions=path, expand_limits=False)
    assert "view" not in _read(path)


def test_a_broken_view_entry_is_ignored(tmp_path, spread):
    coords, groups = spread
    path = tmp_path / "labels.json"
    first = lp.label_clusters(coords=coords, groups=groups, style="callout", positions=path)
    doc = _read(path)
    doc["view"] = {"xlim": "wide"}
    path.write_text(json.dumps(doc))
    second = lp.label_clusters(coords=coords, groups=groups, positions=path)
    assert second.ax.get_xlim() == first.ax.get_xlim()
    assert _read(path)["view"]["xlim"] == pytest.approx(list(first.ax.get_xlim()))
