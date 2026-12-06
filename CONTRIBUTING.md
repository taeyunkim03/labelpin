# Contributing

Bug reports, ideas and pull requests are welcome. For anything larger than a small fix, please open an issue first so we can agree on the approach.

## Set up

```bash
git clone https://github.com/taeyunkim03/labelpin
cd labelpin
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,scanpy]"
```

## Run the checks

```bash
ruff check .
ruff format --check .
pytest
```

`pytest` runs the unit tests. Two more groups are opt-in.

Image tests compare rendered figures with the baselines in `tests/baseline`. Text rendering changes between matplotlib versions, so run them with the version the baselines were made with.

```bash
pip install "matplotlib==3.11.2"
pytest --mpl
```

Browser tests start JupyterLab and drag labels in headless Chromium.

```bash
pip install -e ".[browser]"
playwright install chromium
pytest -m browser
```

## Changing how figures look

If a change alters the rendering on purpose, regenerate the baselines and look at every image before you commit them.

```bash
pytest tests/test_images.py --mpl-generate-path=tests/baseline
```

The README pictures come from `python docs/make_readme_figures.py`.

## Guidelines

- Keep the positions file backward compatible. A change to its shape needs a new `schema_version` and a migration in `_store.py`.
- Add a test with every fix or feature.
- Add a line to `CHANGELOG.md`.
- Public functions need a docstring in the numpydoc style.

## Reporting a bug

Please include the labelpin, matplotlib and Python versions, where the notebook runs (JupyterLab, VS Code or something else), and the smallest example that shows the problem. `lp.datasets.blobs()` is handy for that.
