"""Drag labels in a real browser, inside a real JupyterLab.

These tests are slow and need extra tools, so they are opt-in.

    pip install jupyterlab playwright
    playwright install chromium
    pytest -m browser

Each test starts JupyterLab, runs a notebook that opens the editor, drags
with the mouse, and then checks the positions file that the kernel wrote.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

playwright_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("jupyterlab")
pytest.importorskip("anywidget")
nbformat = pytest.importorskip("nbformat")

STYLES = ["text", "callout", "numbered", "boxed"]

NOTEBOOK = """
import json
import matplotlib
matplotlib.rcParams.update({{"font.family": "DejaVu Sans", "text.hinting": "default"}})
import numpy as np
import labelpin as lp

rng = np.random.default_rng(0)
centers = np.array([[0, 0], [10, 0], [20, 0], [0, 10], [10, 10], [20, 10]], dtype=float)
codes = np.repeat(np.arange(6), 300)
coords = centers[codes] + rng.normal(scale=0.7, size=(len(codes), 2))
names = np.array(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"], dtype=object)

labels = lp.label_clusters(
    coords=coords, groups=names[codes], style="{style}", positions="{style}.json"
)
editor = labels.edit()
box = labels.ax.get_window_extent()
xlim, ylim = labels.ax.get_xlim(), labels.ax.get_ylim()
with open("{style}_geometry.json", "w") as fh:
    json.dump(
        {{
            "kx": (xlim[1] - xlim[0]) / box.width,
            "ky": (ylim[1] - ylim[0]) / box.height,
            "backend": matplotlib.get_backend(),
        }},
        fh,
    )
editor
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """A running JupyterLab with one notebook per label style."""
    root = tmp_path_factory.mktemp("lab")
    for style in STYLES:
        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
        }
        nb.cells = [nbformat.v4.new_code_cell(NOTEBOOK.format(style=style))]
        nbformat.write(nb, root / f"{style}.ipynb")
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jupyterlab",
            "--no-browser",
            "--allow-root",
            f"--port={port}",
            "--ServerApp.token=",
            "--ServerApp.password=",
            f"--ServerApp.root_dir={root}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/api/status", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("JupyterLab did not start.")
        yield url, root
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        instance = p.chromium.launch()
        yield instance
        instance.close()


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _wait_for(check, timeout: float = 20.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            value = check()
            if value:
                return value
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.2)
    raise AssertionError("Timed out waiting for the editor to save.")


def _center(locator) -> tuple[float, float]:
    box = locator.bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _drag(page, start, delta, on_the_way=None) -> None:
    page.mouse.move(*start)
    page.mouse.down()
    steps = 8
    for i in range(1, steps + 1):
        page.mouse.move(start[0] + delta[0] * i / steps, start[1] + delta[1] * i / steps)
    if on_the_way is not None:
        on_the_way()
    page.mouse.up()


@pytest.mark.parametrize("style", STYLES)
def test_drag_label_anchor_and_undo(lab, browser, style):
    url, root = lab
    path = root / f"{style}.json"
    page = browser.new_page(viewport={"width": 1500, "height": 1000})
    try:
        # A workspace of its own, so notebooks from other tests are not reopened.
        page.goto(f"{url}/lab/workspaces/{style}/tree/{style}.ipynb")
        page.locator(".jp-Notebook:visible").first.wait_for(timeout=90000)
        page.wait_for_timeout(2500)
        page.get_by_role("menuitem", name="Run", exact=True).click()
        page.get_by_role("menuitem", name="Run All Cells", exact=True).click()

        sprite = page.locator("image.labelpin-sprite[data-name='alpha']")
        sprite.wait_for(timeout=90000)
        assert page.locator("image.labelpin-sprite").count() == 6
        sprite.scroll_into_view_if_needed()
        page.wait_for_timeout(500)

        before = _read(path)["labels"]["alpha"]
        geometry = _read(root / f"{style}_geometry.json")
        assert "inline" in geometry["backend"], "the test should use the notebook's own backend"
        # The cell made the figure and opened the editor. Only the editor may show up,
        # because a static copy of the figure would go stale after the first drag.
        assert page.locator(".jp-Notebook:visible .jp-OutputArea-output img").count() == 0
        svg = page.locator(".labelpin-stage svg")
        view_width = float(svg.get_attribute("viewBox").split()[2])
        zoom = view_width / svg.bounding_box()["width"]  # figure pixels per screen pixel

        # ---- drag the label and watch its line follow while the mouse is still down
        line = page.locator("line.labelpin-leader[data-name='alpha']")
        seen = {}

        def look_at_the_line():
            seen["display"] = line.evaluate("node => node.style.display")
            seen["line"] = [float(line.get_attribute(k)) for k in ("x1", "y1", "x2", "y2")]
            seen["sprite"] = [
                float(sprite.get_attribute("x")) + float(sprite.get_attribute("width")) / 2,
                float(sprite.get_attribute("y")) + float(sprite.get_attribute("height")) / 2,
            ]
            seen["status"] = page.locator(".labelpin-status").inner_text()

        # A label that sits on its cluster is pulled right and up. A label that already
        # has a line is moved sideways, so it cannot land on its own anchor.
        handle = page.locator("circle.labelpin-handle[data-name='alpha']")
        away = [
            float(sprite.get_attribute("x"))
            + float(sprite.get_attribute("width")) / 2
            - float(handle.get_attribute("cx")),
            float(sprite.get_attribute("y"))
            + float(sprite.get_attribute("height")) / 2
            - float(handle.get_attribute("cy")),
        ]
        length = (away[0] ** 2 + away[1] ** 2) ** 0.5
        if length < 5:
            delta = (70.0, -45.0)
        else:
            delta = (-away[1] / length * 55.0, away[0] / length * 55.0)
            # Of the two sideways directions, take the one that stays on the canvas.
            view_box = [
                float(v)
                for v in page.locator(".labelpin-stage svg").get_attribute("viewBox").split()
            ]
            to_middle = (
                view_box[2] / 2 - float(sprite.get_attribute("x")),
                view_box[3] / 2 - float(sprite.get_attribute("y")),
            )
            if delta[0] * to_middle[0] + delta[1] * to_middle[1] < 0:
                delta = (-delta[0], -delta[1])
        _drag(page, _center(sprite), delta, on_the_way=look_at_the_line)

        assert seen["display"] != "none", "the leader line must be visible while dragging"
        x1, y1, x2, y2 = seen["line"]
        cx, cy = seen["sprite"]
        reach = max(float(sprite.get_attribute("width")), float(sprite.get_attribute("height")))
        assert abs(x1 - cx) <= reach / 2 + 1 and abs(y1 - cy) <= reach / 2 + 1, (
            "the line must start at the label where it is right now"
        )
        assert "Saving" not in seen["status"], "nothing is sent before the label is dropped"

        after = _wait_for(
            lambda: (now := _read(path)["labels"]["alpha"])["label"] != before["label"] and now
        )
        moved = [after["label"][0] - before["label"][0], after["label"][1] - before["label"][1]]
        expected = [delta[0] * zoom * geometry["kx"], -delta[1] * zoom * geometry["ky"]]
        assert moved == pytest.approx(expected, rel=0.03, abs=0.02)
        assert after["center"] == before["center"]
        assert "anchor" not in after
        _wait_for(lambda: "Saved to" in page.locator(".labelpin-status").inner_text())

        # The line still ends on the anchor, which did not move.
        assert handle.evaluate("node => node.style.display") != "none"
        assert float(handle.get_attribute("cx")) == pytest.approx(x2, abs=0.5)
        assert float(handle.get_attribute("cy")) == pytest.approx(y2, abs=0.5)

        # ---- drag the anchor
        anchor_delta = (-18.0, 12.0)
        _drag(page, _center(handle), anchor_delta)
        with_anchor = _wait_for(lambda: "anchor" in (now := _read(path)["labels"]["alpha"]) and now)
        shift = [
            with_anchor["anchor"][0] - before["center"][0],
            with_anchor["anchor"][1] - before["center"][1],
        ]
        expected = [
            anchor_delta[0] * zoom * geometry["kx"],
            -anchor_delta[1] * zoom * geometry["ky"],
        ]
        assert shift == pytest.approx(expected, rel=0.05, abs=0.03)
        assert with_anchor["label"] == after["label"]

        shot = os.environ.get("LABELPIN_SCREENSHOTS")
        if shot:
            Path(shot).mkdir(parents=True, exist_ok=True)
            page.locator(".labelpin-editor").screenshot(path=str(Path(shot) / f"{style}.png"))

        # ---- undo twice gets back to the start
        undo = page.get_by_role("button", name="Undo", exact=True)
        undo.click()
        _wait_for(lambda: "anchor" not in _read(path)["labels"]["alpha"])
        _wait_for(lambda: undo.is_enabled())
        undo.click()
        _wait_for(lambda: _read(path)["labels"]["alpha"]["label"] == before["label"])
        _wait_for(lambda: undo.is_disabled())
    finally:
        page.close()
