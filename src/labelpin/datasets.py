"""Small synthetic datasets for examples and tests."""

from __future__ import annotations

import numpy as np


def blobs(
    n_clusters: int = 27, n_points: int = 30000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Make a fake embedding that looks roughly like a UMAP.

    Clusters come in very different sizes. About a third of them are packed
    into one crowded region, which is where labels usually collide.

    Parameters
    ----------
    n_clusters
        Number of clusters.
    n_points
        Total number of points.
    seed
        Seed for the random generator.

    Returns
    -------
    coords
        Array with shape ``(n_points, 2)``.
    groups
        Array of cluster names such as ``"Cell type 1"``.
    """
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10, 10, size=(n_clusters, 2))
    crowded = max(1, n_clusters // 3)
    centers[:crowded] = centers[:crowded] * 0.35 + np.array([-4.0, 3.0])
    weights = rng.dirichlet(np.ones(n_clusters) * 0.8) + 0.004
    weights /= weights.sum()
    codes = rng.choice(n_clusters, size=n_points, p=weights)
    scale = rng.uniform(0.4, 1.1, size=n_clusters)
    stretch = rng.uniform(0.6, 1.6, size=(n_clusters, 2))
    noise = rng.normal(size=(n_points, 2)) * scale[codes][:, None] * stretch[codes]
    coords = centers[codes] + noise
    names = np.array([f"Cell type {i + 1}" for i in range(n_clusters)], dtype=object)
    return coords, names[codes]
