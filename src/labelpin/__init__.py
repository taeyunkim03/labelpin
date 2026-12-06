"""labelpin. Draggable, persistent cluster labels for single-cell UMAP plots."""

from . import datasets
from ._anchors import compute_anchors
from ._core import ClusterLabels, label_clusters
from ._export import rasterize_points
from ._store import SCHEMA_VERSION, LabelpinWarning, PositionsFileError

__version__ = "0.1.0"


def __getattr__(name: str):
    # The editor needs the optional widget packages, so it is imported on first use.
    if name == "LabelEditor":
        from ._editor import LabelEditor

        return LabelEditor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LabelEditor",
    "SCHEMA_VERSION",
    "ClusterLabels",
    "LabelpinWarning",
    "PositionsFileError",
    "__version__",
    "compute_anchors",
    "datasets",
    "label_clusters",
    "rasterize_points",
]
