# 3D network graphs for the LLM book (rotating 360-degree dark-theme GIFs, solid colours).
# Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_graph_gallery.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from generate_cinematic_gallery import (  # noqa: E402, F401  (THEMES is re-exported for viz.py and tests)
    SEED, THEME_ORDER, THEMES, equal, render_gif, setup,
)
from generate_flowchart_gallery import palette  # noqa: E402


def graph(th, title, pos, edges, groups, labels=None, weights=None, lim=1.0):
    """Draw solid-colour nodes (sphere markers) and edges; groups gives each node a palette index."""
    fig, ax, t = setup(th, title, axes=False)
    pal = palette(t)
    pos = np.asarray(pos, float)
    for k, (i, j) in enumerate(edges):
        w = 1.0 if weights is None else weights[k]
        ax.plot(*zip(pos[i], pos[j]), color=t["grid"] if w < 0.3 else t["accent"], lw=0.5 + 1.6 * w, alpha=0.35 + 0.6 * w)
    ax.scatter(*pos.T, s=90, c=[pal[g % len(pal)] for g in groups], edgecolors=t["bg"], linewidths=0.6,
               depthshade=False)
    if labels:
        for p, lab in zip(pos, labels):
            ax.text(p[0], p[1], p[2] + 0.09 * lim, lab, color=t["fg"], fontsize=6, ha="center", fontweight="bold")
    equal(ax, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.6)
    return fig, ax


def c_chapter_deps(th):
    L = ["ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "appA", "appD", "appE"]
    ang = np.linspace(0, 2 * np.pi, len(L), endpoint=False)
    pos = [(0.8 * np.cos(a), 0.8 * np.sin(a), -0.6 + 1.2 * k / (len(L) - 1)) for k, a in enumerate(ang)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (7, 4), (8, 4), (9, 6), (5, 6)]
    return graph(th, "Chapter dependency graph", pos, edges, [0, 1, 2, 3, 4, 5, 5, 6, 6, 6], L)


def c_attention_graph(th):
    toks = ["The", "cat", "sat", "on", "the", "mat"]
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    pos = [(0.8 * np.cos(a), 0.8 * np.sin(a), 0.0) for a in ang]
    rng = np.random.default_rng(SEED)
    edges, w = [], []
    for i in range(6):
        for j in range(i + 1):  # causal mask
            if i != j:
                edges.append((i, j)); w.append(rng.random())  # noqa: E702
    return graph(th, "Causal attention graph", pos, edges, range(6), toks, w)


def c_layer_graph(th):
    layers, width = 5, 4
    pos, groups, edges = [], [], []
    for l in range(layers):
        for k in range(width):
            a = 2 * np.pi * k / width
            pos.append((0.6 * np.cos(a), 0.6 * np.sin(a), -0.9 + 1.8 * l / (layers - 1)))
            groups.append(l)
    for l in range(layers - 1):
        for a in range(width):
            for b in range(width):
                edges.append((l * width + a, (l + 1) * width + b))
    return graph(th, "Layered network graph", pos, edges, groups, weights=[0.25] * len(edges))


def c_model_family(th):
    names = ["GPT-2", "124M", "355M", "774M", "1558M", "Llama", "Qwen", "Gemma"]
    pos = [(0, 0, 0.8), (-0.8, -0.6, 0.2), (-0.3, -0.8, 0.2), (0.3, -0.8, 0.2), (0.8, -0.6, 0.2),
           (-0.8, 0.8, -0.5), (0, 0.9, -0.5), (0.8, 0.8, -0.5)]
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7)]
    return graph(th, "Model family tree", pos, edges, [0, 1, 1, 1, 1, 2, 2, 2], names)


def c_data_dag(th):
    L = ["download", "clean", "dedupe", "tokenize", "shard", "train", "val", "test"]
    pos = [(-1, 0, 0), (-0.6, 0.3, 0.3), (-0.2, -0.3, -0.3), (0.2, 0.3, 0.3), (0.5, -0.2, 0), (0.9, 0.6, 0.5),
           (0.9, 0, 0), (0.9, -0.6, -0.5)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (4, 7)]
    return graph(th, "Data pipeline DAG", pos, edges, [0, 1, 1, 2, 3, 4, 5, 5], L)


def c_embedding_knn(th):
    rng = np.random.default_rng(SEED)
    centers = rng.normal(0, 0.7, (4, 3))
    pts = np.vstack([c + rng.normal(0, 0.18, (14, 3)) for c in centers])
    groups = np.repeat(range(4), 14)
    edges = []
    for i in range(len(pts)):
        d = np.linalg.norm(pts - pts[i], axis=1)
        for j in np.argsort(d)[1:3]:
            edges.append((i, int(j)))
    return graph(th, "Embedding k-NN graph", pts, edges, groups, weights=[0.2] * len(edges), lim=1.6)


CHARTS = [c_chapter_deps, c_attention_graph, c_layer_graph, c_model_family, c_data_dag, c_embedding_knn]


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames")
        frames = int(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0]) if args else Path("graphs")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(CHARTS):
        theme = THEME_ORDER[(i + 2) % len(THEME_ORDER)]
        path = out / f"{i + 1:02d}_{b.__name__[2:]}.gif"
        render_gif(b, theme, path, frames)
        print("wrote", path, f"({path.stat().st_size // 1024} KB, {theme})", flush=True)


if __name__ == "__main__":
    main()
