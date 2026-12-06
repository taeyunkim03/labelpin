"""Make the pictures used in the README.

Run it from the repository root with ``python docs/make_readme_figures.py``.
It needs scanpy, pandas and pillow on top of labelpin.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {"font.family": "DejaVu Sans", "figure.dpi": 100, "text.hinting": "default"}
)

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from PIL import Image  # noqa: E402

import labelpin as lp  # noqa: E402

OUT = Path(__file__).parent / "images"
TMP = OUT / "_parts"
DPI = 110

# Common immune cell type names, as used by public PBMC references. The points
# they are attached to are random.
NAMES = [
    "CD4 Naive", "CD4 TCM", "CD4 TEM", "CD4 CTL", "CD4 Proliferating", "Treg",
    "CD8 Naive", "CD8 TCM", "CD8 TEM", "CD8 Proliferating", "MAIT", "gdT", "dnT",
    "NK", "NK CD56bright", "NK Proliferating", "ILC", "B naive", "B intermediate",
    "B memory", "Plasmablast", "CD14 Mono", "CD16 Mono", "cDC1", "cDC2", "pDC", "HSPC",
]  # fmt: skip


def synthetic_adata() -> ad.AnnData:
    """Random points in 27 clusters, named after common immune cell types."""
    coords, groups = lp.datasets.blobs(27, 40000, seed=3)
    codes = np.array([int(g.split()[-1]) - 1 for g in groups])
    obs = pd.DataFrame({"cell_type": pd.Categorical.from_codes(codes, categories=NAMES)})
    obs.index = obs.index.astype(str)
    adata = ad.AnnData(X=np.zeros((len(codes), 1), dtype=np.float32), obs=obs)
    adata.obsm["X_umap"] = coords
    return adata


def save(fig, name: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def sheet(name: str, files: list[Path], cols: int = 2, gap: int = 24) -> None:
    images = [Image.open(f).convert("RGB") for f in files]
    width = max(im.size[0] for im in images)
    height = max(im.size[1] for im in images)
    rows = -(-len(images) // cols)
    size = (width * cols + gap * (cols + 1), height * rows + gap * (rows + 1))
    out = Image.new("RGB", size, "white")
    for k, im in enumerate(images):
        x = gap + (k % cols) * (width + gap) + (width - im.size[0]) // 2
        y = gap + (k // cols) * (height + gap) + (height - im.size[1]) // 2
        out.paste(im, (x, y))
    out.save(OUT / name, optimize=True)
    print(name, out.size)


def before_after(adata: ad.AnnData) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
        sc.pl.umap(adata, color="cell_type", legend_loc="on data", legend_fontsize=8,
                   ax=ax, show=False, title="")  # fmt: skip
    ax.set_title('scanpy, legend_loc="on data"', fontsize=11, loc="left")
    before = save(fig, "before.png")

    labels = lp.label_clusters(adata, groupby="cell_type", style="numbered", figsize=(8.6, 5.6))
    labels.ax.set_title('labelpin, style="numbered"', fontsize=11, loc="left")
    after = save(labels.fig, "after.png")
    sheet("before_after.png", [before, after])


def styles(adata: ad.AnnData) -> None:
    files = []
    for style in ("text", "callout", "numbered", "boxed"):
        labels = lp.label_clusters(adata, groupby="bulk_labels", style=style)
        labels.ax.set_title(f'style="{style}"', fontsize=11, loc="left")
        files.append(save(labels.fig, f"style_{style}.png"))
    sheet("styles.png", files)


def options(adata: ad.AnnData) -> None:
    cases = [
        ('style="numbered", fill="cluster"', dict(style="numbered", fill="cluster")),
        ('style="boxed", fill="cluster"', dict(style="boxed", fill="cluster")),
        ('style="boxed", edge_color="cluster"', dict(style="boxed", edge_color="cluster")),
        ('style="numbered", legend=False', dict(style="numbered", legend=False)),
    ]
    files = []
    for k, (title, kwargs) in enumerate(cases):
        labels = lp.label_clusters(adata, groupby="bulk_labels", **kwargs)
        labels.ax.set_title(title, fontsize=11, loc="left")
        files.append(save(labels.fig, f"option_{k}.png"))
    sheet("options.png", files)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pbmc = sc.datasets.pbmc68k_reduced()
    before_after(synthetic_adata())
    styles(pbmc)
    options(pbmc)
    for part in TMP.glob("*.png"):
        part.unlink()
    TMP.rmdir()


if __name__ == "__main__":
    main()
