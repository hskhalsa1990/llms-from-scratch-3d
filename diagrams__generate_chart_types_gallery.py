# 3D versions of classic chart / graph types (rotating 360-degree dark-theme GIFs).
# Reuses the themes and renderer of generate_cinematic_gallery.py.
# Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_chart_types_gallery.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from generate_cinematic_gallery import (  # noqa: E402, F401  (THEMES is re-exported for viz.py and tests)
    SEED, THEME_ORDER, THEMES, equal, render_gif, setup,
)


def col(t, k, n):
    return t["cmap"](0.25 + 0.75 * k / max(n - 1, 1))


def _wedge(ax, a0, a1, r0, r1, z0, z1, color):
    th = np.linspace(a0, a1, 24)
    faces = []
    top = [(r1 * np.cos(a), r1 * np.sin(a), z1) for a in th] + \
          [(r0 * np.cos(a), r0 * np.sin(a), z1) for a in th[::-1]]
    bot = [(r1 * np.cos(a), r1 * np.sin(a), z0) for a in th] + \
          [(r0 * np.cos(a), r0 * np.sin(a), z0) for a in th[::-1]]
    faces += [top, bot]
    for a, rr in ((th, r1), (th[::-1], r0)):
        faces.append([(rr * np.cos(x), rr * np.sin(x), z0) for x in a] +
                     [(rr * np.cos(x), rr * np.sin(x), z1) for x in a[::-1]])
    for a in (a0, a1):
        faces.append([(r0 * np.cos(a), r0 * np.sin(a), z0), (r1 * np.cos(a), r1 * np.sin(a), z0),
                      (r1 * np.cos(a), r1 * np.sin(a), z1), (r0 * np.cos(a), r0 * np.sin(a), z1)])
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor="#000000", linewidths=0.3, alpha=0.95))


def _pie(th, title, r0):
    fig, ax, t = setup(th, title, axes=False)
    vals = np.array([32, 24, 18, 14, 8, 4], float)
    ang = np.concatenate([[0], np.cumsum(vals / vals.sum() * 2 * np.pi)])
    for k in range(len(vals)):
        _wedge(ax, ang[k], ang[k + 1], r0, 1.0, 0, 0.35 + 0.05 * k, col(t, k, len(vals)))
    equal(ax, 1.0); ax.set_zlim(0, 1)  # noqa: E702
    ax.set_box_aspect((1, 1, 0.45))
    return fig, ax


def c_pie3d(th):
    return _pie(th, "3D pie chart", 0.0)


def c_donut3d(th):
    return _pie(th, "3D donut chart", 0.5)


def c_histogram3d(th):
    fig, ax, t = setup(th, "3D histogram", ("x", "y", "count"))
    rng = np.random.default_rng(SEED)
    x, y = rng.normal(0, 1, 4000), rng.normal(0, 1.4, 4000)
    h, xe, ye = np.histogram2d(x, y, bins=10, range=[[-3, 3], [-4, 4]])
    xs, ys = np.meshgrid(xe[:-1], ye[:-1], indexing="ij")
    ax.bar3d(xs.ravel(), ys.ravel(), 0, 0.5, 0.7, h.ravel(),
             color=t["cmap"](h.ravel() / h.max()), shade=True)
    return fig, ax


def c_scatter3d(th):
    fig, ax, t = setup(th, "3D scatter (3 clusters)")
    rng = np.random.default_rng(SEED)
    for k, c in enumerate([(-1, -1, -1), (1.2, 1, 0.5), (0, 1.5, -1.2)]):
        p = rng.normal(c, 0.45, (150, 3))
        ax.scatter(*p.T, s=14, color=col(t, k, 3), depthshade=True)
    return fig, ax


def c_line3d(th):
    fig, ax, t = setup(th, "3D line chart (series)", ("time", "series", "value"))
    x = np.linspace(0, 10, 100)
    for k in range(6):
        ax.plot(x, np.full_like(x, k), np.sin(x + k * 0.8) + 0.1 * k * x / 3,
                color=col(t, k, 6), lw=2)
    return fig, ax


def c_area3d(th):
    fig, ax, t = setup(th, "3D area chart", ("x", "series", "value"))
    x = np.linspace(0, 10, 60)
    for k in range(5):
        z = 1.2 + np.sin(x * 0.8 + k) * 0.6
        verts = [(x[0], k, 0)] + list(zip(x, np.full_like(x, k), z)) + [(x[-1], k, 0)]
        ax.add_collection3d(Poly3DCollection([verts], facecolor=col(t, k, 5), alpha=0.75, edgecolor=t["fg"], linewidths=0.4))
    ax.set_xlim(0, 10); ax.set_ylim(-0.5, 4.5); ax.set_zlim(0, 2)  # noqa: E702
    return fig, ax


def c_radar3d(th):
    fig, ax, t = setup(th, "3D radar (stacked layers)", axes=False)
    n = 7
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for r in (0.33, 0.66, 1.0):
        ax.plot(np.append(r * np.cos(a), r * np.cos(a[0])), np.append(r * np.sin(a), r * np.sin(a[0])),
                0, color=t["grid"], lw=1)
    for i in range(n):
        ax.plot([0, np.cos(a[i])], [0, np.sin(a[i])], [0, 0], color=t["grid"], lw=1)
    rng = np.random.default_rng(SEED)
    for k in range(4):
        v = rng.uniform(0.4, 1, n)
        px, py = v * np.cos(a), v * np.sin(a)
        px, py = np.append(px, px[0]), np.append(py, py[0])
        z = 0.25 * (k + 1)
        ax.plot(px, py, z, color=col(t, k, 4), lw=2)
        ax.add_collection3d(Poly3DCollection([list(zip(px, py, np.full_like(px, z)))],
                                             facecolor=col(t, k, 4), alpha=0.3))
    equal(ax, 1.0); ax.set_zlim(0, 1.2)  # noqa: E702
    ax.set_box_aspect((1, 1, 0.6))
    return fig, ax


def c_heatmap3d(th):
    fig, ax, t = setup(th, "3D heatmap (correlation)", ("feature", "feature", "corr"))
    rng = np.random.default_rng(SEED)
    m = rng.normal(size=(10, 10)); m = np.corrcoef(m @ m.T + np.eye(10) * 4)  # noqa: E702
    X, Y = np.meshgrid(range(10), range(10))
    ax.bar3d(X.ravel(), Y.ravel(), 0, 0.9, 0.9, m.ravel() - m.min(),
             color=t["cmap"]((m.ravel() - m.min()) / np.ptp(m)), shade=False)
    return fig, ax


def c_candlestick3d(th):
    fig, ax, t = setup(th, "3D candlestick (3 assets)", ("day", "asset", "price"))
    rng = np.random.default_rng(SEED)
    for k in range(3):
        p = 10 + np.cumsum(rng.normal(0, 0.6, 30))
        for d in range(30):
            o, c = p[d], p[d] + rng.normal(0, 0.5)
            h, lo = max(o, c) + abs(rng.normal(0, 0.3)), min(o, c) - abs(rng.normal(0, 0.3))
            color = t["accent"] if c >= o else t["fg"]
            ax.plot([d, d], [k, k], [lo, h], color=color, lw=0.8)
            ax.plot([d, d], [k, k], [o, c], color=color, lw=3.5)
    return fig, ax


def c_violin3d(th):
    fig, ax, t = setup(th, "3D violin plots", ("group", "", "value"))
    rng = np.random.default_rng(SEED)
    for k in range(5):
        d = rng.normal(k * 0.6, 0.6 + 0.15 * k, 400)
        h, e = np.histogram(d, bins=30, density=True)
        c = (e[:-1] + e[1:]) / 2
        w = h / h.max() * 0.4
        ring = np.linspace(0, 2 * np.pi, 20)
        for j in range(len(c) - 1):
            X = np.outer(w[j] * np.cos(ring), [1, 1]) + k
            Y = np.outer(w[j] * np.sin(ring), [1, 1])
            Z = np.outer(np.ones_like(ring), [c[j], c[j + 1]])
            ax.plot_surface(X, Y, Z, color=col(t, k, 5), linewidth=0, alpha=0.9)
    ax.set_ylim(-1, 1); ax.set_box_aspect((2, 1, 1.2))  # noqa: E702
    return fig, ax


def c_polar_rose(th):
    fig, ax, t = setup(th, "Rose curve surface", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 160), np.linspace(0, 1, 30))
    r = np.cos(5 * u) * v
    ax.plot_surface(r * np.cos(u), r * np.sin(u), v * 0.8, cmap=t["cmap"], linewidth=0)
    equal(ax, 1.0); ax.set_box_aspect((1, 1, 0.6))  # noqa: E702
    return fig, ax


def c_polar_area(th):
    fig, ax, t = setup(th, "Nightingale polar-area chart", axes=False)
    n = 12
    rng = np.random.default_rng(SEED)
    v = rng.uniform(0.3, 1, n)
    for k in range(n):
        _wedge(ax, 2 * np.pi * k / n, 2 * np.pi * (k + 0.9) / n, 0, v[k], 0, 0.15, col(t, k, n))
    equal(ax, 1.0); ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 0.3))  # noqa: E702
    return fig, ax


def c_stacked_bar3d(th):
    fig, ax, t = setup(th, "3D stacked bar chart", ("quarter", "region", "revenue"))
    rng = np.random.default_rng(SEED)
    for xi in range(5):
        for yi in range(4):
            base = 0
            for k in range(3):
                h = rng.uniform(0.3, 1.2)
                ax.bar3d(xi, yi, base, 0.7, 0.7, h, color=col(t, k, 3), shade=True)
                base += h
    return fig, ax


def c_ribbon3d(th):
    fig, ax, t = setup(th, "3D ribbon / spline chart", ("x", "series", "value"))
    x = np.linspace(0, 10, 80)
    for k in range(5):
        z = np.sin(x * 0.7 + k) + 0.3 * k
        X = np.vstack([x, x]); Y = np.vstack([np.full_like(x, k - 0.3), np.full_like(x, k + 0.3)])  # noqa: E702
        Z = np.vstack([z, z])
        ax.plot_surface(X, Y, Z, color=col(t, k, 5), linewidth=0, alpha=0.95)
    return fig, ax


def c_bubble_pack(th):
    fig, ax, t = setup(th, "3D bubble chart (size = value)", ("x", "y", "z"))
    rng = np.random.default_rng(SEED)
    p = rng.uniform(-1, 1, (40, 3)); s = rng.uniform(30, 400, 40)  # noqa: E702
    ax.scatter(*p.T, s=s, c=s, cmap=t["cmap"], alpha=0.75, edgecolors=t["fg"], linewidths=0.4, depthshade=False)
    equal(ax, 1.2)
    return fig, ax


def c_treemap3d(th):
    fig, ax, t = setup(th, "3D treemap", axes=False)
    vals = [40, 25, 15, 10, 6, 4]
    rects, x0, y0, w, h, horiz = [], 0.0, 0.0, 1.0, 1.0, True
    for k, v in enumerate(vals):
        f = v / sum(vals[k:])
        if horiz:
            rects.append((x0, y0, w * f, h, v)); x0 += w * f; w -= w * f  # noqa: E702
        else:
            rects.append((x0, y0, w, h * f, v)); y0 += h * f; h -= h * f  # noqa: E702
        horiz = not horiz
    for k, (x, y, rw, rh, v) in enumerate(rects):
        ax.bar3d(x, y, 0, rw * 0.96, rh * 0.96, v / 20, color=col(t, k, len(rects)), shade=True)
    ax.set_box_aspect((1, 1, 0.5))
    return fig, ax


def c_sankey_flow(th):
    fig, ax, t = setup(th, "3D flow / Sankey ribbons", axes=False)
    s = np.linspace(0, 1, 40)
    srcs, dsts = [0, 1, 2, 0, 1], [1, 0, 2, 2, 1]
    for k, (a, b) in enumerate(zip(srcs, dsts)):
        x = s * 4
        y = a + (b - a) * (3 * s**2 - 2 * s**3)
        z = 0.15 * k
        X = np.vstack([x, x]); Y = np.vstack([y, y + 0.35]); Z = np.full_like(X, z)  # noqa: E702
        ax.plot_surface(X, Y, Z + 0.0, color=col(t, k, 5), linewidth=0, alpha=0.85)
        ax.plot_surface(X, Y, Z + 0.1, color=col(t, k, 5), linewidth=0, alpha=0.85)
    ax.set_box_aspect((2, 1, 0.5))
    return fig, ax


def c_funnel3d(th):
    fig, ax, t = setup(th, "3D funnel chart", axes=False)
    vals = [100, 78, 55, 35, 18]
    ring = np.linspace(0, 2 * np.pi, 48)
    for k, v in enumerate(vals):
        r0 = v / 100; r1 = (vals[k + 1] / 100) if k + 1 < len(vals) else r0 * 0.7  # noqa: E702
        R = np.outer([r0, r1], np.ones_like(ring))
        Z = np.outer([-k, -k - 0.9], np.ones_like(ring))
        ax.plot_surface(R * np.cos(ring), R * np.sin(ring), Z, color=col(t, k, 5), linewidth=0)
    equal(ax, 1.0); ax.set_zlim(-5, 0.2); ax.set_box_aspect((1, 1, 1.6))  # noqa: E702
    return fig, ax


def c_gauge_spiral(th):
    fig, ax, t = setup(th, "Radial bar (gauge) chart", axes=False)
    vals = [0.9, 0.75, 0.6, 0.45, 0.3]
    for k, v in enumerate(vals):
        r = 1.0 - 0.17 * k
        _wedge(ax, 0, 1.5 * np.pi * v, r - 0.13, r, 0, 0.12, col(t, k, 5))
        _wedge(ax, 1.5 * np.pi * v, 1.5 * np.pi, r - 0.13, r, 0, 0.05, t["grid"])
    equal(ax, 1.0); ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 0.25))  # noqa: E702
    return fig, ax


def c_pca_embed(th):
    fig, ax, t = setup(th, "PCA of token embeddings (3 PCs)", ("PC1", "PC2", "PC3"))
    rng = np.random.default_rng(SEED)
    for k in range(5):
        c = rng.normal(0, 1.2, 3)
        p = rng.normal(c, 0.35, (60, 3))
        ax.scatter(*p.T, s=10, color=col(t, k, 5))
        ax.text(*c, f"cluster {k + 1}", color=t["fg"], fontsize=6)
    return fig, ax


def c_attention3d(th):
    fig, ax, t = setup(th, "Attention weights (head x query x key)", ("key", "query", "head"))
    rng = np.random.default_rng(SEED)
    n = 10
    for hd in range(4):
        a = np.tril(rng.random((n, n))) ** 3
        a /= a.sum(1, keepdims=True)
        X, Y = np.meshgrid(range(n), range(n))
        ax.bar3d(X.ravel(), Y.ravel(), hd * 1.6, 0.8, 0.8, a.ravel() * 1.4,
                 color=t["cmap"](a.ravel() / a.max()), shade=False)
    return fig, ax


CHARTS = [c_pie3d, c_donut3d, c_histogram3d, c_scatter3d, c_line3d, c_area3d, c_radar3d,
          c_heatmap3d, c_candlestick3d, c_violin3d, c_polar_rose, c_polar_area,
          c_stacked_bar3d, c_ribbon3d, c_bubble_pack, c_treemap3d, c_sankey_flow,
          c_funnel3d, c_gauge_spiral, c_pca_embed, c_attention3d]


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]  # noqa: E702
    out = Path(args[0]) if args else Path("chart_types")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(CHARTS):
        theme = THEME_ORDER[i % len(THEME_ORDER)]
        path = out / f"{i + 1:02d}_{b.__name__[2:]}.gif"
        render_gif(b, theme, path, frames)
        print("wrote", path, f"({path.stat().st_size // 1024} KB, {theme})", flush=True)


if __name__ == "__main__":
    main()
