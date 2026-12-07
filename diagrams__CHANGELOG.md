# Changelog (diagrams)

## v30
* Viewer: embedding k-NN graph (4 clusters, 2 nearest neighbours each) added, 52 scenes in total (9 flow charts, 6 graphs). Graph edges now use a brighter colour so they stay visible on every dark theme.

## v29
* Viewer: 2 more labelled graphs (model family tree, data pipeline DAG), so the viewer now has 51 scenes (9 flow charts, 5 graphs). Scene count in the root README corrected from the earlier estimate of 30.

## v28
* Root `README.md`: new section for the flow-chart and graph galleries with four preview GIFs; viewer description updated. `make flowcharts` renders both new galleries.

## v27
* Viewer: your own flow chart is shareable. The text is stored in the link (`#s=Your+flow&t=<theme>&f=<flow text>`), so pasting the link or reloading rebuilds the same chart. The Your flow dialog reopens with your last flow for quick edits.

## v26
* Viewer: **Your flow** button builds a labelled 3D flow chart from text, e.g. `Data > Tokenize > Model > Loss > Update; Update > Model` (chains joined by `>`, separated by `;` or new lines). Steps are laid out by depth, branches spread sideways, and links back to an earlier step become loop arcs.

## v25
* Viewer: loop-back arrows in the flow charts (pretraining loop, BPE merges, reasoning RL loop) are drawn as arcs over the top of the blocks; edges are `[from, to, 1]` for a loop. Thin segments now stay visible when vertical.

## v24
* Viewer: 5 more labelled 3D flow charts (pretraining loop, BPE tokenizer, KV-cache decoding, MoE routing, reasoning RL loop), matching the `flowcharts/` GIF gallery; layer labels on the layered network graph. 14 flow/graph scenes in total.

## v23
* Viewer: text labels on flow-chart blocks and graph vertices (Tokens, Embed, Attention, ch01..., The/cat/sat...), thicker arrows. Scenes can now carry `L: [{p:[x,y,z], t:"text"}]` labels, normalised with the shape and drawn in `draw()`.

## v22
* Viewer: 7 new scenes, 4 solid-block 3D flow charts (GPT forward pass, transformer block, attention Q/K/V, fine-tuning branches) with arrows, and 3 node/edge graphs (chapter dependencies, causal attention, layered network). Drag to rotate, all dark themes apply.

## v21
* New gallery `generate_graph_gallery.py` (`graphs/`): 6 rotating 3D network graphs (chapter dependencies, causal attention, layered network, model family, data pipeline DAG, embedding k-NN), solid colours on dark themes. 90 charts across 6 galleries; docs in `GRAPH_GALLERY.md`.

## v20
* New gallery `generate_flowchart_gallery.py` (`flowcharts/`): 9 rotating 3D flow charts (GPT forward pass, transformer block with skip connections, self-attention data flow, pretraining loop, fine-tuning pipeline, BPE tokenizer, KV-cache decoding, reasoning RL loop, MoE routing) in dark themes with solid flat-shaded colours.
* Registered in `viz.py` (now 84 charts across 5 galleries); tests updated; docs in `FLOWCHART_GALLERY.md`.

## v19
* Viewer: x/y/z direction arrows and chart title overlay (Axes button), shareable state in the URL (`#s=<shape>&t=<theme>`),
  keyboard shortcuts (space, N/P, T, A, M, R, F, arrows), Fullscreen button, collapsible menu (starts collapsed on phones).

## v18
* Viewer: 6 more chart types (radar, gauge, Sankey flow, violin, rose surface, bubble with real sizes) and a rotation-speed slider.

## v17
* `viz.py optimize`: shrink GIFs in place (fewer colours, then every 2nd frame above `--max-kb`); applied to the heavy v10-v16 GIFs.
* `viz.py render --format mp4|both` (needs ffmpeg).
* Tests for both (14 total).

## v15
* `viz.py` unified CLI with parallel rendering, chart filter, theme override and `check` smoke test.
* Unit/smoke tests (`tests/test_viz.py`), `requirements.txt`, CI workflow `diagrams-tests.yml` (Python 3.10 and 3.12, ruff + pytest).
* `ARCHITECTURE.md`, cleanup of dead code in the chart-types generator.

## v14
* Viewer: Save PNG button and CSV loader (3D bars / pie / donut from your own data).
* `generate_tf_params_pie.py`: parameters-per-layer donut (Keras or GPT-2 small fallback).

## v13
* `generate_framework_pies.py`: library-usage 3D pies scanned from the repo, including TensorFlow; three pies in the viewer.

## v12
* Viewer: 14 chart types (bar, stacked bar, histogram, heatmap, pie, donut, polar area, funnel, line, area, candlestick, treemap, attention, scatter).

## v11
* `generate_chart_types_gallery.py`: 21 classic chart types as dark 360-degree GIFs.

## v10 and earlier
* Rotating diagrams, cinematic gallery, mesh/contour gallery, first interactive viewer.
