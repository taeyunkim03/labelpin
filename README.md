# labelpin

Cluster labels for single-cell UMAP plots that you can drag in a notebook and that stay where you put them.

![The same embedding labeled by scanpy and by labelpin](https://raw.githubusercontent.com/taeyunkim03/labelpin/main/docs/images/before_after.png)

Both panels show the same made-up embedding with 27 clusters. The points are random and the names are common immune cell type names. The left one uses scanpy's `legend_loc="on data"`. The right one is labelpin with no manual changes.

## Why

Labels on a crowded UMAP overlap. The usual fix is to export a PDF and move them by hand in Illustrator, then do it all again when the figure changes.

labelpin places the labels for you, lets you drag the ones you do not like inside the notebook, and writes every position to a small JSON file. The next run reads that file, so your manual fixes survive a rerun. Positions are stored by cluster name, so they also survive reordering or adding clusters.

## Install

```bash
pip install labelpin
```

That includes the drag editor. labelpin needs Python 3.10 or newer and works with or without scanpy.

## Quick start

```python
import scanpy as sc
import labelpin as lp

adata = sc.datasets.pbmc68k_reduced()

ax = sc.pl.umap(adata, color="bulk_labels", legend_loc=None, show=False)
labels = lp.label_clusters(
    adata,
    groupby="bulk_labels",
    ax=ax,
    style="numbered",
    positions="pbmc_labels.json",
)
```

That draws the labels and creates `pbmc_labels.json`. To adjust them, run this as the last line of a cell.

```python
labels.edit()
```

Then save the figure.

```python
labels.savefig("pbmc_umap.pdf")
```

Run the notebook again tomorrow and the labels come back exactly where you left them.

## Drag editor

![Dragging labels and an anchor in JupyterLab](https://raw.githubusercontent.com/taeyunkim03/labelpin/main/docs/images/drag.gif)

- Drag a label to move it. Its line follows while you drag.
- Drag the small dot at the other end of a line to change where the line points.
- Every drop updates the real matplotlib figure and the positions file.
- The buttons undo the last change, reset one label or all of them, and tighten the view.

The editor is an [anywidget](https://anywidget.dev) widget. Automated tests drive it in JupyterLab with Chromium, and it has been used by hand in VS Code. Other front ends are not tested yet.

## Label styles

![The four label styles on pbmc68k_reduced](https://raw.githubusercontent.com/taeyunkim03/labelpin/main/docs/images/styles.png)

| Style | What you get |
| --- | --- |
| `"text"` | The name on top of the cluster. A label that would overlap another one is moved aside and gets a line. |
| `"callout"` | The name beside the data with a line to the cluster. |
| `"numbered"` | A numbered circle with a line, plus a legend that maps numbers to names. |
| `"boxed"` | The name in a box on top of the cluster. |

All four styles can be dragged, and lines always follow their label. One label can also use a different style from the rest.

```python
labels.set("CD34+", style="callout")
```

To try another style, change `style=` and run the cell again. Labels you moved by hand stay where you put them. All other labels are placed again for the new style.

## Colors and legend

![Fill, border and legend options](https://raw.githubusercontent.com/taeyunkim03/labelpin/main/docs/images/options.png)

Boxes and number circles are white by default. They can take the color of their cluster instead.

```python
lp.label_clusters(adata, groupby="bulk_labels", style="numbered", fill="cluster")
lp.label_clusters(adata, groupby="bulk_labels", style="boxed", edge_color="cluster")
```

`text_color` and `line_color` accept `"cluster"` too. On a dark axes, text and lines switch to light colors on their own. The legend is on by default for the numbered style and off for the others. Pass `legend=True` or `legend=False` to choose, or change it later.

```python
labels.legend(ncols=2, title="Cell type")
labels.legend(False)
```

## The positions file

The file is plain JSON with one line per label, so it reads well in a diff and can go into version control next to the notebook.

```json
{
  "schema_version": 1,
  "groupby": "bulk_labels",
  "basis": "X_umap",
  "anchor": "median",
  "style": "numbered",
  "fingerprint": {"n_obs": 700, "hash": "c3a473e0c2f52710"},
  "view": {"xlim": [-15.59183, 10.55583], "ylim": [-14.29157, 13.25757]},
  "labels": {
    "CD14+ Monocyte": {"center": [-2.745, 8.312], "label": [-2.909, 11.875]},
    "CD19+ B": {"center": [-11.532, -4.884], "label": [-14.0, -1.5], "pinned": true}
  }
}
```

`label` is where the label sits and `center` is where its cluster was when the label was saved. `pinned` marks a label you moved by hand. A label whose line end you moved also has an `anchor` entry.

If you recompute the UMAP and a cluster ends up somewhere else, labelpin notices and tells you which labels are affected. The `on_mismatch` argument decides what happens next.

| `on_mismatch` | Effect on a label whose cluster moved |
| --- | --- |
| `"warn"` | Keep the saved position and warn. This is the default. |
| `"reset"` | Place that label again automatically. |
| `"relative"` | Keep the label's offset from its cluster. |

Clusters that are new get placed automatically. Saved labels whose cluster is gone are kept in the file until you call `labels.prune()`.

## Saving for a paper

`labels.savefig()` wraps matplotlib's `savefig` with settings that suit publication. Text stays editable text in PDF and SVG, the points are rasterized so the file opens quickly, and labels and lines stay vector.

```python
labels.savefig("figure.pdf")
labels.savefig("figure.png", dpi=300)
```

## Without scanpy

Plain arrays work as well. Leave out `ax` and labelpin draws the points too.

```python
import labelpin as lp

coords, groups = lp.datasets.blobs(n_clusters=27)
labels = lp.label_clusters(coords=coords, groups=groups, style="callout")
```

## Changing labels from code

Everything the editor does is also available as a method, which helps in scripts.

```python
labels.move("Dendritic", label=(12.0, 4.5))  # data coordinates
labels.set("CD34+", text="HSPC", fontsize=11)  # rename or resize one label
labels.set("CD19+ B", visible=False)  # hide one label
labels.reset(["Dendritic"])  # place one label again
labels.fit_view()  # tighten the axis limits
```

See `help(lp.label_clusters)` for every option, and [examples/walkthrough.ipynb](https://github.com/taeyunkim03/labelpin/blob/main/examples/walkthrough.ipynb) for a full run from first placement to a rerun.

## How it compares

| Tool | What it does | Difference from labelpin |
| --- | --- | --- |
| [pylustrator](https://github.com/rgerum/pylustrator) | Drag any matplotlib element in a Qt window. Edits are written back into your script as code. | The closest idea. It runs in a separate window and not inside a notebook. Its generated code refers to elements by index, so it can break when clusters change. |
| [adjustText](https://github.com/Phlya/adjustText) and [textalloc](https://github.com/ckjellson/textalloc) | Move text automatically so it does not overlap. | No manual dragging and no saved positions. labelpin uses textalloc for part of its automatic placement. |
| [datamapplot](https://github.com/TutteInstitute/datamapplot) | Makes polished labeled maps of large embeddings, static or interactive. | Built around its own figure style and automatic placement. It is not meant for fixing single labels by hand on a scanpy plot and keeping those fixes. |

This reflects the tools as of December 2026.

## Known limits

- Very crowded regions still need some dragging. Automatic placement gets you most of the way.
- About 60 labels is the practical ceiling for the default figure size. labelpin warns when labels no longer fit.
- The editor has no keyboard nudging and no multi-select.
- A hidden label can only be shown again from code, with `labels.set(name, visible=None)`.
- Axes with a fixed aspect ratio are not tested.
- In a figure with several panels, create it with `layout="constrained"`. Without a layout engine the numbered legend can overlap the next panel.
- The editor is not tested in Colab, Safari or Firefox, or with `%matplotlib widget`.

## Development

```bash
git clone https://github.com/taeyunkim03/labelpin
cd labelpin
pip install -e ".[dev,scanpy]"
pytest
```

[CONTRIBUTING.md](https://github.com/taeyunkim03/labelpin/blob/main/CONTRIBUTING.md) has the details, and [CHANGELOG.md](https://github.com/taeyunkim03/labelpin/blob/main/CHANGELOG.md) lists what changed in each release.

## License

BSD 3-Clause. See [LICENSE](https://github.com/taeyunkim03/labelpin/blob/main/LICENSE).
