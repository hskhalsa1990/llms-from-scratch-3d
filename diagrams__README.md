# Rotating 3D Diagrams

Start here: `python viz.py list`, `python viz.py render -j 4`, `python viz.py check` (see [ARCHITECTURE.md](diagrams__ARCHITECTURE.md) and [CHANGELOG.md](diagrams__CHANGELOG.md)).
Install: `pip install -r requirements.txt`. Tests: `python -m unittest discover -s tests`.

`generate_rotating_diagrams.py` renders ten dark-themed, 360° rotating GIFs into `gifs/`. See the main README for the gallery. Options: output directory (first argument) and `--frames N` (default 36).

`generate_cinematic_gallery.py` renders 24 additional cinematic-themed 3D charts, graphs, and diagrams into `cinematic/`; see [CINEMATIC_GALLERY.md](diagrams__CINEMATIC_GALLERY.md).

`generate_mesh_contour_gallery.py` renders 20 rotating 3D meshes and 3D contour plots into `mesh_contour/`; see [MESH_CONTOUR_GALLERY.md](diagrams__MESH_CONTOUR_GALLERY.md).

`interactive_viewer.html` is a self-contained, mouse/touch-rotatable 3D viewer (14 surfaces/curves plus 23 chart types: 3D bar, stacked bar, histogram, pie, donut, funnel, candlestick, treemap and more; 8 dark themes, no dependencies). Open it directly in a browser.

`generate_chart_types_gallery.py` renders 21 classic chart types (3D pie, donut, histogram, scatter, line, area, radar, heatmap, candlestick, violin, polar, stacked bar, ribbon, bubble, treemap, Sankey, funnel, gauge, PCA, attention) into `chart_types/`; see [CHART_TYPES_GALLERY.md](diagrams__CHART_TYPES_GALLERY.md).

`generate_flowchart_gallery.py` renders 9 solid-colour 3D flow charts of the LLM workflows (GPT forward pass, transformer block, attention, pretraining loop, fine-tuning, BPE, KV cache, reasoning RL, MoE) into `flowcharts/`; see [FLOWCHART_GALLERY.md](diagrams__FLOWCHART_GALLERY.md).

`generate_graph_gallery.py` renders 6 solid-colour 3D network graphs into `graphs/`; see [GRAPH_GALLERY.md](diagrams__GRAPH_GALLERY.md).

`generate_framework_pies.py` scans the repo's `.py`/`.ipynb` imports and renders rotating 3D pie/donut charts of library usage (torch, tiktoken, numpy, matplotlib, transformers, pandas, tqdm, TensorFlow) and of TensorFlow files per chapter into `framework_pies/`. The same three pies are also in `interactive_viewer.html`.

The viewer also has a **Save PNG** button and a **Your CSV** loader: pick a `.csv` with `label,value` lines to get your own rotating 3D bars, pie, or donut.
`generate_tf_params_pie.py` makes a rotating donut of parameters per layer: real Keras layer counts when TensorFlow is installed, otherwise the GPT-2 small (124M) breakdown (output: `framework_pies/04_model_params_donut.gif`).

Shrink heavy GIFs with `python viz.py optimize gifs --max-kb 700`; export MP4 with `python viz.py render --format mp4` (needs ffmpeg).

Viewer tips: tap the title to open/close the menu on a phone; keys: space spin, N/P next/previous shape, T theme, A axes, M mesh, R reset, F fullscreen, arrows rotate. The address bar (`#s=...&t=...`) remembers the current shape and theme, so you can bookmark or share a view.
