# Diagrams: architecture

```
diagrams/
  viz.py                          unified CLI (list / render / check), gallery registry, parallel rendering
  generate_rotating_diagrams.py   10 LLM-concept diagrams        -> gifs/
  generate_cinematic_gallery.py   24 cinematic charts + themes   -> cinematic/   (shared setup/render_gif/THEMES)
  generate_mesh_contour_gallery.py 20 meshes and contours        -> mesh_contour/
  generate_chart_types_gallery.py 21 classic chart types in 3D   -> chart_types/
  generate_graph_gallery.py       6 solid-colour 3D network graphs -> graphs/
  generate_flowchart_gallery.py   9 solid-colour 3D flow charts   -> flowcharts/
  generate_framework_pies.py      library-usage pies scanned from this repo -> framework_pies/
  generate_tf_params_pie.py       parameters-per-layer donut (Keras, or GPT-2 fallback)
  interactive_viewer.html         dependency-free viewer (surfaces, 14 chart types, flow charts (incl. text-to-flow builder), graphs, pies, CSV loader, PNG export)
  tests/test_viz.py               unit + smoke tests (every chart renders)
```

## Conventions

* A chart is a function `name(theme) -> (fig, ax)` that returns a matplotlib 3D axes. It never saves or rotates;
  `render_gif` rotates the camera 360 degrees and writes a looping GIF.
* Charts are deterministic (fixed seeds), so regenerated GIFs only change when the code changes.
* Every theme must be dark (`bg` luminance < 70); `tests/test_viz.py` enforces this.
* Add a chart: write the function, append it to the gallery's list, run `python viz.py check -g <gallery>`.
* Add a gallery: create the module (reuse `generate_cinematic_gallery.setup/render_gif`), add one entry to `GALLERIES` in `viz.py`.

## Common commands

```bash
python viz.py list
python viz.py check -j 4                        # smoke test, ~10 s
python viz.py render -g chart_types -j 4        # regenerate one gallery in parallel
python viz.py render -o pie -t neon-noir -f 48  # one chart, forced theme, smoother rotation
python -m unittest discover -s tests            # or: pytest tests
```

## Viewer design (interactive_viewer.html)

Single file, no dependencies, 2D canvas with a software 3D projection (painter's algorithm).
Scene kinds: `grid` (surfaces), `line`, `points`, `poly` (arbitrary coloured faces: bars, pies, funnels).
Input: pointer events (drag = rotate, two-finger pinch / wheel = zoom). User data: CSV `label,value` per line.
