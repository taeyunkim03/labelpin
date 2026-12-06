"""Turn AnnData objects or plain arrays into one internal representation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Inputs:
    """Resolved inputs shared by every part of the library."""

    coords: np.ndarray  # (n, 2) float
    codes: np.ndarray  # (n,) int, -1 marks cells without a usable group
    names: list[str]  # group names in display order
    colors: list[str]  # one hex color per name
    groupby: str | None
    basis: str | None


def _natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and v != v)


def categorize(values: Any) -> tuple[list[str], np.ndarray]:
    """Return ``(names, codes)`` for a column of group labels.

    Categorical inputs (pandas) keep their category order. Anything else is
    sorted naturally, so ``"2"`` comes before ``"10"``. Missing values get
    code ``-1``.
    """
    cat = getattr(values, "cat", None)
    if cat is not None and hasattr(cat, "categories") and hasattr(cat, "codes"):
        return [str(c) for c in cat.categories], np.asarray(cat.codes, dtype=int)
    if hasattr(values, "categories") and hasattr(values, "codes"):
        return [str(c) for c in values.categories], np.asarray(values.codes, dtype=int)

    arr = np.asarray(values, dtype=object).ravel()
    missing = np.fromiter((_is_missing(v) for v in arr), dtype=bool, count=len(arr))
    codes = np.full(len(arr), -1, dtype=int)
    if missing.all():
        return [], codes
    uniq, inv = np.unique(arr[~missing].astype(str), return_inverse=True)
    order = sorted(range(len(uniq)), key=lambda i: _natural_key(str(uniq[i])))
    rank = np.empty(len(uniq), dtype=int)
    rank[order] = np.arange(len(uniq))
    codes[~missing] = rank[inv]
    return [str(uniq[i]) for i in order], codes


def default_palette(k: int) -> list[str]:
    """A categorical palette with ``k`` colors."""
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    if k <= 10:
        base = list(mpl.colormaps["tab10"].colors)
    elif k <= 20:
        base = list(mpl.colormaps["tab20"].colors)
    else:
        base = (
            list(mpl.colormaps["tab20"].colors)
            + list(mpl.colormaps["tab20b"].colors)
            + list(mpl.colormaps["tab20c"].colors)
        )
    return [to_hex(base[i % len(base)]) for i in range(k)]


def resolve_inputs(
    data: Any = None,
    *,
    groupby: str | None = None,
    basis: str = "umap",
    coords: Any = None,
    groups: Any = None,
    colors: Any = None,
    exclude: tuple[str, ...] | list[str] = (),
) -> Inputs:
    """Validate the user's inputs and return an :class:`Inputs` bundle."""
    from matplotlib.colors import to_hex

    uns_colors = None
    basis_key: str | None = None
    if data is not None:
        if coords is not None or groups is not None:
            raise ValueError("Pass either an AnnData object or coords and groups, not both.")
        if groupby is None:
            raise ValueError("groupby is required when an AnnData object is given.")
        obsm = data.obsm
        for key in (basis, f"X_{basis}"):
            if key in obsm:
                basis_key = key
                break
        else:
            raise KeyError(
                f"Could not find basis {basis!r} in .obsm. Available keys are {list(obsm.keys())}."
            )
        if groupby not in data.obs:
            raise KeyError(f"Could not find {groupby!r} in .obs.")
        xy = np.asarray(obsm[basis_key])
        column = data.obs[groupby]
        uns_colors = data.uns.get(f"{groupby}_colors") if hasattr(data, "uns") else None
    else:
        if coords is None or groups is None:
            raise ValueError("Pass an AnnData object, or both coords and groups.")
        xy = np.asarray(coords)
        column = groups

    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"The embedding must have shape (n, 2). Got {xy.shape}.")
    xy = np.asarray(xy[:, :2], dtype=float)

    all_names, codes = categorize(column)
    if len(codes) != len(xy):
        raise ValueError(
            f"The embedding has {len(xy)} rows but the groups have {len(codes)} entries."
        )
    codes = codes.copy()
    codes[~np.isfinite(xy).all(axis=1)] = -1

    excluded = {str(e) for e in exclude}
    counts = np.bincount(codes[codes >= 0], minlength=len(all_names))
    keep = [i for i, n in enumerate(all_names) if counts[i] > 0 and n not in excluded]
    remap = np.full(len(all_names) + 1, -1, dtype=int)
    remap[keep] = np.arange(len(keep))
    codes = remap[codes]  # code -1 indexes the last slot, which stays -1
    names = [all_names[i] for i in keep]
    if not names:
        raise ValueError("No groups left to label.")

    palette: list[str] | None = None
    if colors is not None:
        if isinstance(colors, dict):
            fallback = default_palette(len(names))
            palette = [to_hex(colors.get(n, fallback[i])) for i, n in enumerate(names)]
        else:
            colors = list(colors)
            if len(colors) == len(all_names):
                palette = [to_hex(colors[i]) for i in keep]
            elif len(colors) == len(names):
                palette = [to_hex(c) for c in colors]
            else:
                raise ValueError(
                    f"Got {len(colors)} colors for {len(names)} groups. "
                    "Pass one color per group, or a dict keyed by group name."
                )
    elif uns_colors is not None and len(uns_colors) == len(all_names):
        palette = [to_hex(uns_colors[i]) for i in keep]
    if palette is None:
        palette = default_palette(len(names))

    return Inputs(
        coords=xy,
        codes=codes,
        names=names,
        colors=palette,
        groupby=groupby,
        basis=basis_key,
    )
