"""Image regression tests.

Run them with ``pytest --mpl``. Without that flag the figures are still built,
which catches errors, but they are not compared with the baselines.

Regenerate the baselines after an intended visual change with
``pytest tests/test_images.py --mpl-generate-path=tests/baseline``.
"""

from __future__ import annotations

import matplotlib
import pytest

import labelpin as lp
from conftest import RC

COMPARE = {
    "baseline_dir": "baseline",
    "style": "default",
    "tolerance": 12,
    "savefig_kwargs": {"dpi": 70},
}


def _data():
    return lp.datasets.blobs(27, 6000, seed=3)


def _figure(**kwargs):
    # The "default" style of pytest-mpl resets rcParams, so pin them again here.
    matplotlib.rcParams.update(RC)
    coords, groups = _data()
    return lp.label_clusters(coords=coords, groups=groups, **kwargs)


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_text():
    return _figure(style="text").fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_callout():
    return _figure(style="callout").fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_numbered():
    return _figure(style="numbered").fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_boxed():
    return _figure(style="boxed").fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_after_edits():
    labels = _figure(style="numbered")
    labels.move("Cell type 5", label=(2.0, -12.0), anchor=(-2.0, 0.6))
    labels.set("Cell type 12", style="boxed", text="Twelve")
    labels.set("Cell type 24", style="callout")
    labels.set("Cell type 16", visible=False)
    return labels.fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_numbered_filled():
    return _figure(style="numbered", fill="cluster").fig


@pytest.mark.mpl_image_compare(**COMPARE)
def test_image_boxed_filled_with_legend():
    return _figure(style="boxed", fill="cluster", legend=True).fig
