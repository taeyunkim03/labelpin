"""Shared fixtures. Every test runs headless with a fixed font."""

from __future__ import annotations

import io
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import labelpin as lp  # noqa: E402
from labelpin._geometry import data_to_px  # noqa: E402

# Settings that change text size or layout. They are pinned so a local matplotlibrc
# cannot change the outcome of a test.
RC = {"font.family": "DejaVu Sans", "figure.dpi": 100, "text.hinting": "default"}


@pytest.fixture(autouse=True)
def _clean_matplotlib():
    with matplotlib.rc_context(RC):
        yield
    plt.close("all")


@pytest.fixture
def blobs():
    """27 clusters, a third of them crowded together."""
    return lp.datasets.blobs(27, 8000, seed=3)


@pytest.fixture
def spread():
    """Six well separated clusters, so labels never collide."""
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [20, 0], [0, 10], [10, 10], [20, 10]], dtype=float)
    codes = np.repeat(np.arange(6), 200)
    coords = centers[codes] + rng.normal(scale=0.6, size=(len(codes), 2))
    names = np.array(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"], dtype=object)
    return coords, names[codes]


class FakeAnnData(SimpleNamespace):
    """The few attributes of AnnData that labelpin reads."""


@pytest.fixture
def fake_adata(spread):
    import pandas as pd

    coords, groups = spread
    order = ["zeta", "alpha", "beta", "gamma", "delta", "epsilon"]
    obs = pd.DataFrame({"cell_type": pd.Categorical(groups, categories=order)})
    colors = ["#111111", "#222222", "#333333", "#444444", "#555555", "#666666"]
    return FakeAnnData(obsm={"X_umap": coords}, obs=obs, uns={"cell_type_colors": colors})


def render(labels, fmt: str = "png", dpi: int = 80) -> bytes:
    """Render the figure of ``labels`` and return the file bytes."""
    buf = io.BytesIO()
    labels.fig.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()


def pixels(labels) -> np.ndarray:
    """Render the figure of ``labels`` to an RGBA pixel array, at its own resolution."""
    labels.fig.canvas.draw()
    return np.asarray(labels.fig.canvas.buffer_rgba()).copy()


def artists_with_gid(labels, gid: str) -> list:
    """All artists on the axes that labelpin tagged with ``gid``."""
    return [a for a in labels.ax.get_children() if a.get_gid() == gid]


def label_boxes(labels):
    """Pixel centers and sizes of every visible label box."""
    shown = labels._shown()
    centers = data_to_px(labels.ax, np.array([lab.pos for lab in shown]))
    sizes = np.array([labels._size(lab) for lab in shown])
    return [lab.name for lab in shown], centers, sizes
