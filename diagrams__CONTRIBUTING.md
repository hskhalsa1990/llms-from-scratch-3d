# Contributing to the diagrams

1. `pip install -r requirements.txt pytest ruff` (or `make install`).
2. Add your chart function to a gallery module and list it in that module's `CHARTS` (see [ARCHITECTURE.md](diagrams__ARCHITECTURE.md)).
3. `make check test lint` must pass. Charts must be deterministic (fixed seed) and use a dark theme.
4. Regenerate the affected gallery with `python viz.py render -g <gallery> -j 4` and commit the GIFs (keep each under 1.5 MB; lower `--frames` if needed).
5. Add a line to [CHANGELOG.md](diagrams__CHANGELOG.md).

Viewer changes (`interactive_viewer.html`) must stay a single dependency-free file and work with touch input.
