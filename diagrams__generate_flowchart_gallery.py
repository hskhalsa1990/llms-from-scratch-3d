# 3D flow charts of the LLM workflows in this repo (rotating 360-degree dark-theme GIFs).
# Solid, flat-shaded colours (no gradients), one palette per theme. Reuses the themes and renderer
# of generate_cinematic_gallery.py.
# Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_flowchart_gallery.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from generate_cinematic_gallery import (  # noqa: E402, F401  (THEMES is re-exported for viz.py and tests)
    THEME_ORDER, THEMES, render_gif, setup,
)


def palette(t, n=6):
    """Solid colours for a theme: n evenly spaced picks from the bright end of its colour map."""
    return [to_hex(t["cmap"](0.38 + 0.62 * k / max(n - 1, 1))) for k in range(n)]


def shade(color, f):
    r, g, b = to_rgb(color)
    if f >= 1:
        return to_hex((r + (1 - r) * (f - 1), g + (1 - g) * (f - 1), b + (1 - b) * (f - 1)))
    return to_hex((r * f, g * f, b * f))


def box(ax, c, s, color, edge):
    """Flat-shaded cuboid centred at c with size s; top face lighter, sides darker, all solid."""
    x, y, z = c
    dx, dy, dz = (v / 2 for v in s)
    p = [(x + a * dx, y + b * dy, z + d * dz) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
    idx = {"top": (1, 3, 7, 5), "bot": (0, 2, 6, 4), "x0": (0, 1, 3, 2), "x1": (4, 5, 7, 6),
           "y0": (0, 1, 5, 4), "y1": (2, 3, 7, 6)}
    tone = {"top": 1.35, "bot": 0.45, "x0": 0.7, "x1": 0.85, "y0": 0.6, "y1": 1.0}
    faces = [[p[i] for i in idx[k]] for k in idx]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=[shade(color, tone[k]) for k in idx],
                                         edgecolor=edge, linewidths=0.5, alpha=1.0))


def flow(th, title, nodes, edges, loops=(), size=(0.8, 0.5, 0.3), lift=0.9):
    """nodes: (label, (x, y, z), colour index[, (w, d, h)]); edges: (i, j); loops: (i, j) routed over the top."""
    fig, ax, t = setup(th, title, axes=False)
    pal = palette(t)
    pts = np.array([n[1] for n in nodes], float) * 1.45  # spread nodes so arrows and labels stay readable
    nodes = [(n[0], tuple(pts[k]), *n[2:]) for k, n in enumerate(nodes)]
    sizes = [np.array(n[3] if len(n) > 3 else size, float) for n in nodes]
    lo, hi = (pts - np.array(size) / 2).min(0) - 0.9, (pts + np.array(size) / 2).max(0) + 0.9 + [0, 0, lift * (1 if loops else 0.3)]
    # floor plate and grid
    fz = lo[2] - 0.05
    ax.add_collection3d(Poly3DCollection([[(lo[0], lo[1], fz), (hi[0], lo[1], fz), (hi[0], hi[1], fz), (lo[0], hi[1], fz)]],
                                         facecolor=shade(t["bg"], 1.0) if False else t["grid"], edgecolor=t["grid"], alpha=0.55))
    for gx in np.linspace(lo[0], hi[0], 8):
        ax.plot([gx, gx], [lo[1], hi[1]], [fz, fz], color=t["bg"], lw=0.5)
    for gy in np.linspace(lo[1], hi[1], 6):
        ax.plot([lo[0], hi[0]], [gy, gy], [fz, fz], color=t["bg"], lw=0.5)
    for k, n in enumerate(nodes):
        box(ax, n[1], sizes[k], pal[n[2] % len(pal)], t["bg"])
        ax.text(n[1][0], n[1][1], n[1][2] + sizes[k][2] / 2 + 0.12, n[0], color=t["fg"], fontsize=6.5,
                ha="center", va="bottom", fontweight="bold")
    for i, j in edges:
        a, b = pts[i].copy(), pts[j].copy()
        d = b - a
        k = int(np.argmax(np.abs(d)))
        sg = np.sign(d[k])
        a[k] += sg * sizes[i][k] / 2
        b[k] -= sg * sizes[j][k] / 2
        ax.quiver(*a, *(b - a), color=t["accent"], lw=2.0, arrow_length_ratio=0.28, normalize=False)
    for i, j in loops:
        a, b = pts[i].copy(), pts[j].copy()
        a[2] += sizes[i][2] / 2
        b[2] += sizes[j][2] / 2
        top = max(a[2], b[2]) + lift
        ax.plot([a[0], a[0], b[0]], [a[1], a[1], b[1]], [a[2], top, top], color=t["accent"], lw=1.4, ls="--")
        ax.quiver(b[0], b[1], top, 0, 0, b[2] - top, color=t["accent"], lw=1.4, arrow_length_ratio=0.3, normalize=False)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])  # noqa: E702
    ax.set_box_aspect(tuple(hi - lo), zoom=1.75)
    return fig, ax


def snake(n, dx=1.3, dy=0.0, dz=0.0, wave=0.0):
    """n positions along a line with optional rise (dz) and sideways wave in y."""
    return [(k * dx, dy * k + wave * np.sin(k * 1.1), dz * k) for k in range(n)]


def chain(labels, colors, pos, **kw):
    nodes = [(lab, p, c) for lab, p, c in zip(labels, pos, colors)]
    return nodes, [(i, i + 1) for i in range(len(nodes) - 1)]


# ----- flow charts ---------------------------------------------------------

def c_gpt_forward(th):
    labels = ["Tokens", "Token emb", "Pos emb", "Block x N", "LayerNorm", "Linear head", "Softmax"]
    nodes, edges = chain(labels, [0, 1, 2, 3, 4, 5, 5], snake(7, 1.25, 0.0, 0.18, 0.5))
    nodes[3] = (nodes[3][0], nodes[3][1], 3, (1.0, 0.8, 0.8))
    return flow(th, "GPT forward pass", nodes, edges)


def c_transformer_block(th):
    L = ["Input", "LayerNorm 1", "Multi-head attn", "Add (skip)", "LayerNorm 2", "Feed-forward", "Add (skip)", "Output"]
    pos = [(0.5 * (-1) ** k, 0.3 * (-1) ** k, k * 0.8) for k in range(8)]
    nodes = [(l, p, [0, 1, 2, 4, 1, 3, 4, 0][k], (1.0, 0.6, 0.35)) for k, (l, p) in enumerate(zip(L, pos))]
    edges = [(k, k + 1) for k in range(7)]
    # skip connections are drawn as side-stepping loops
    nodes += [("residual", (1.8, 0.0, 0.8 * 3.0), 5, (0.5, 0.5, 0.3))]
    return flow(th, "Transformer block", nodes, edges, loops=[(0, 3), (3, 6)], size=(1.1, 0.7, 0.4), lift=0.9)


def c_attention_pipeline(th):
    nodes = [("X", (0, 0, 0), 0), ("Wq", (1.4, -1.0, 0.5), 1), ("Wk", (1.4, 0.0, 0.5), 2), ("Wv", (1.4, 1.0, 0.5), 3),
             ("Q K^T", (2.8, -0.5, 1.0), 4), ("scale + mask", (4.1, -0.5, 1.0), 1), ("softmax", (5.4, -0.5, 1.0), 2),
             ("weights x V", (6.7, 0.2, 1.0), 4), ("context", (8.0, 0.2, 0.6), 0)]
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (4, 5), (5, 6), (6, 7), (3, 7), (7, 8)]
    return flow(th, "Self-attention data flow", nodes, edges, size=(1.0, 0.55, 0.3))


def c_pretrain_loop(th):
    L = ["Raw text", "Tokenize", "Batch", "Forward", "Loss", "Backward", "AdamW step"]
    pos = [(0, 0, 0), (1.3, 0.3, 0.1), (2.6, 0.6, 0.2), (3.9, 1.2, 0.5), (5.2, 0.6, 0.2), (3.9, -0.2, -0.1), (2.6, -0.5, -0.2)]
    nodes = [(l, p, [0, 1, 2, 3, 4, 5, 1][k]) for k, (l, p) in enumerate(zip(L, pos))]
    edges = [(i, i + 1) for i in range(6)]
    return flow(th, "Pretraining loop", nodes, edges, loops=[(6, 2)], size=(0.9, 0.5, 0.3), lift=0.7)


def c_finetune_pipeline(th):
    nodes = [("Pretrained GPT", (0, 0, 0), 0, (1.1, 0.7, 0.4)),
             ("Cls head", (1.8, -1.0, 0.3), 1), ("Instruction fmt", (1.8, 1.0, -0.3), 2),
             ("Spam data", (3.2, -1.0, 0.3), 3), ("Alpaca data", (3.2, 1.0, -0.3), 4),
             ("Train", (4.6, 0.0, 0.0), 1), ("Evaluate", (5.9, 0.0, 0.0), 2), ("Deploy", (7.2, 0.0, 0.0), 5)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5), (5, 6), (6, 7)]
    return flow(th, "Fine-tuning pipeline (branching)", nodes, edges)


def c_bpe_tokenizer(th):
    L = ["Text", "Bytes", "Count pairs", "Merge top", "Vocab +1", "Encode"]
    nodes, edges = chain(L, [0, 1, 2, 3, 4, 5], snake(6, 1.3, 0.0, 0.0, 0.7))
    return flow(th, "BPE tokenizer", nodes, edges, loops=[(3, 2)], lift=0.6)


def c_kv_cache_decode(th):
    nodes = [("Prompt", (0, 0, 0), 0), ("Prefill", (1.4, 0, 0), 1), ("KV cache", (2.8, 0, -0.6), 3, (1.1, 1.1, 0.6)),
             ("Next token", (2.8, 1.4, 0.4), 2), ("Attend", (4.2, 0.7, 0.2), 4), ("Logits", (5.6, 0.7, 0.2), 1),
             ("Sample", (7.0, 0.7, 0.2), 5)]
    edges = [(0, 1), (1, 2), (2, 4), (3, 4), (4, 5), (5, 6)]
    return flow(th, "KV-cache decoding", nodes, edges, loops=[(6, 3)], size=(0.9, 0.55, 0.3), lift=0.8)


def c_reasoning_rl(th):
    L = ["Prompt", "Sample N", "Verifier", "Reward", "Advantage", "Policy update"]
    pos = [(0, 0, 0), (1.3, 0.5, 0.2), (2.6, 1.0, 0.4), (3.9, 1.0, 0.0), (5.2, 0.5, -0.2), (6.5, 0.0, -0.4)]
    nodes = [(l, p, k) for k, (l, p) in enumerate(zip(L, pos))]
    edges = [(i, i + 1) for i in range(5)]
    return flow(th, "Reasoning RL loop", nodes, edges, loops=[(5, 1)], lift=0.9)


def c_moe_routing(th):
    nodes = [("Token", (0, 0, 0), 0), ("Router", (1.4, 0, 0), 1)]
    for k in range(4):
        nodes.append((f"Expert {k + 1}", (3.0, -1.5 + k, 0.35 * (k % 2)), 2 + k % 3))
    nodes.append(("Weighted sum", (4.6, 0, 0), 4))
    edges = [(0, 1)] + [(1, 2 + k) for k in range(4)] + [(2 + k, 6) for k in range(4)]
    return flow(th, "Mixture-of-experts routing", nodes, edges, size=(0.9, 0.55, 0.3))


CHARTS = [c_gpt_forward, c_transformer_block, c_attention_pipeline, c_pretrain_loop, c_finetune_pipeline,
          c_bpe_tokenizer, c_kv_cache_decode, c_reasoning_rl, c_moe_routing]


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames")
        frames = int(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0]) if args else Path("flowcharts")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(CHARTS):
        theme = THEME_ORDER[(i + 5) % len(THEME_ORDER)]
        path = out / f"{i + 1:02d}_{b.__name__[2:]}.gif"
        render_gif(b, theme, path, frames)
        print("wrote", path, f"({path.stat().st_size // 1024} KB, {theme})", flush=True)


if __name__ == "__main__":
    main()
