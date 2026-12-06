"""The positions file. Plain JSON, keyed by cluster name, meant to be committed to git."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1

#: Keys a label entry may carry besides its coordinates.
OVERRIDE_KEYS = ("style", "text", "fontsize", "visible")


class LabelpinWarning(UserWarning):
    """Warning category used by labelpin."""


class PositionsFileError(ValueError):
    """Raised when a positions file cannot be used."""


def fingerprint(coords: np.ndarray) -> dict[str, Any]:
    """A cheap identity check for an embedding.

    The hash covers the coordinates, rounded to one part in ten thousand of
    the embedding's span, in their given order. An exact match means the
    saved positions can be trusted without looking at each cluster.
    """
    finite = np.isfinite(coords).all(axis=1)
    xy = coords[finite]
    if len(xy) == 0:
        return {"n_obs": int(len(coords)), "hash": ""}
    lo = xy.min(axis=0)
    span = np.maximum(xy.max(axis=0) - lo, 1e-12)
    q = np.round((xy - lo) / span * 1e4).astype(np.int32)
    digest = hashlib.sha1(np.ascontiguousarray(q).tobytes()).hexdigest()[:16]
    return {"n_obs": int(len(coords)), "hash": digest}


def coord_decimals(coords: np.ndarray) -> int:
    """How many decimals to keep so stored positions are precise but tidy."""
    finite = coords[np.isfinite(coords).all(axis=1)]
    if len(finite) == 0:
        return 4
    span = float(np.max(finite.max(axis=0) - finite.min(axis=0)))
    if span <= 0:
        return 4
    return int(np.clip(5 - math.ceil(math.log10(span)), 0, 10))


def _migrate(doc: dict[str, Any]) -> dict[str, Any]:
    """Bring an older document up to the current schema. Only version 1 exists so far."""
    return doc


def load(path: str | os.PathLike) -> dict[str, Any] | None:
    """Read a positions file. Returns ``None`` when the file does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise PositionsFileError(f"{p} is not valid JSON ({err}).") from err
    if not isinstance(doc, dict) or "labels" not in doc:
        raise PositionsFileError(f"{p} does not look like a labelpin positions file.")
    version = doc.get("schema_version")
    if not isinstance(version, int):
        raise PositionsFileError(f"{p} has no schema_version.")
    if version > SCHEMA_VERSION:
        raise PositionsFileError(
            f"{p} uses schema version {version}, but this labelpin only understands up to "
            f"version {SCHEMA_VERSION}. Please upgrade labelpin."
        )
    if version < SCHEMA_VERSION:
        doc = _migrate(doc)
    if not isinstance(doc["labels"], dict):
        raise PositionsFileError(f"{p} has a malformed 'labels' section.")
    for name, entry in doc["labels"].items():
        if not isinstance(entry, dict) or "label" not in entry or "center" not in entry:
            raise PositionsFileError(f"{p} has a malformed entry for {name!r}.")
    return doc


def _fmt_value(v: Any) -> str:
    if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v):
        return "[" + ", ".join(json.dumps(x) for x in v) + "]"
    return json.dumps(v, ensure_ascii=False)


def dumps(doc: dict[str, Any]) -> str:
    """Serialize a document with one label per line, so diffs stay readable."""
    lines = ["{"]
    head = [(k, v) for k, v in doc.items() if k != "labels"]
    for k, v in head:
        if isinstance(v, dict):
            inner = ", ".join(f"{json.dumps(a)}: {_fmt_value(b)}" for a, b in v.items())
            lines.append(f"  {json.dumps(k)}: {{{inner}}},")
        else:
            lines.append(f"  {json.dumps(k)}: {_fmt_value(v)},")
    lines.append('  "labels": {')
    entries = list(doc.get("labels", {}).items())
    for i, (name, entry) in enumerate(entries):
        inner = ", ".join(f"{json.dumps(a)}: {_fmt_value(b)}" for a, b in entry.items())
        comma = "," if i < len(entries) - 1 else ""
        lines.append(f"    {json.dumps(name, ensure_ascii=False)}: {{{inner}}}{comma}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write(path: str | os.PathLike, doc: dict[str, Any]) -> bool:
    """Write ``doc`` to ``path``. Returns ``False`` when the file already had that content."""
    p = Path(path)
    text = dumps(doc)
    if p.exists():
        try:
            if p.read_text(encoding="utf-8") == text:
                return False
        except OSError:
            pass
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return True
