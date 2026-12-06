# Changelog

All notable changes to labelpin are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-06

First release.

### Added

- `label_clusters()` labels the clusters of a 2D embedding from an AnnData object or from plain arrays, on an existing axes or on a new figure.
- Four label styles. `text`, `callout`, `numbered` and `boxed`. A single label can use a different style from the rest.
- Three automatic layouts. `ring` puts labels around the data, `anchor` puts them on the cluster, `near` puts them next to it.
- Three anchor methods. `median`, `centroid` and `densest`.
- A JSON positions file keyed by cluster name. It is loaded on the next run, so manual changes survive regenerating the figure.
- Labels moved by hand are pinned. When the style or layout changes, pinned labels stay and all others are placed again.
- Detection of clusters that moved since the file was saved, with `on_mismatch` set to `warn`, `reset` or `relative`.
- A drag editor for Jupyter, opened with `labels.edit()`. Labels and line ends can be dragged, lines follow live, and there are buttons for undo, reset and fit view.
- Color options. `fill`, `edge_color`, `text_color` and `line_color` accept `"cluster"` to use each cluster's own color.
- A legend that can be turned on or off for every style and restyled with `labels.legend()`.
- `labels.savefig()` with editable text and rasterized points for PDF and SVG.
- Methods to change labels from code. `move`, `set`, `reset`, `fit_view`, `prune`, `save` and `remove`.
- Text and line colors that adapt to dark axes.
- Calling `label_clusters()` again on the same axes replaces the earlier labels, so a cell can be rerun safely.
- `labelpin.datasets.blobs()` for examples and tests.
