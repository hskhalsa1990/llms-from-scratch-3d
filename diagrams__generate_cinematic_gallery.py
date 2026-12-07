# Cinematic 3D chart / diagram / graph gallery (rotating 360-degree GIFs).
# Gallery added by Harpreet Singh. Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_cinematic_gallery.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from PIL import Image  # noqa: E402


def cm(name, colors):
    return LinearSegmentedColormap.from_list(name, colors)


THEMES = {
    "neon-noir": dict(bg="#0a0612", fg="#f5e9ff", grid="#2a1740", accent="#ff2e97",
                      cmap=cm("neon", ["#0a0612", "#3a0ca3", "#7209b7", "#f72585", "#4cc9f0"])),
    "green-terminal": dict(bg="#010a03", fg="#b8ffcb", grid="#0b2a14", accent="#00ff66",
                           cmap=cm("term", ["#010a03", "#023d12", "#08a63a", "#00ff66", "#d9ffe6"])),
    "grid-runner": dict(bg="#02070f", fg="#d6f6ff", grid="#0c2a3d", accent="#00e5ff",
                        cmap=cm("grid", ["#02070f", "#07335c", "#0b7bbf", "#00e5ff", "#ffffff"])),
    "desert-dune": dict(bg="#1a0f08", fg="#ffe9c7", grid="#3d2512", accent="#ff9d2e",
                        cmap=cm("dune", ["#1a0f08", "#5a2e12", "#b5651d", "#f2a65a", "#ffe9c7"])),
    "deep-space": dict(bg="#03040d", fg="#e8ecff", grid="#161a3a", accent="#ffb347",
                       cmap=cm("space", ["#03040d", "#14206b", "#3d5afe", "#ffb347", "#fff4d6"])),
    "cyberpunk-rain": dict(bg="#06141a", fg="#e0fbff", grid="#12404d", accent="#ff7a00",
                           cmap=cm("rain", ["#06141a", "#0b5563", "#18a5b5", "#ff7a00", "#ffe0b3"])),
    "wasteland": dict(bg="#120a06", fg="#ffd9b0", grid="#35200f", accent="#ff4500",
                      cmap=cm("waste", ["#120a06", "#5c1a05", "#c2410c", "#ff4500", "#ffd24a"])),
    "silver-screen": dict(bg="#0c0c0e", fg="#ececec", grid="#2a2a30", accent="#d4af37",
                          cmap=cm("silver", ["#0c0c0e", "#3a3a44", "#8d8d99", "#d4af37", "#ffffff"])),
}
THEME_ORDER = list(THEMES)
SEED = 7


def setup(theme, title, labels=("x", "y", "z"), axes=True):
    t = THEMES[theme]
    fig = plt.figure(figsize=(6.0, 4.6), dpi=80, facecolor=t["bg"])
    ax = fig.add_subplot(111, projection="3d", facecolor=t["bg"])
    if axes:
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color(to_rgba(t["bg"]))
            axis._axinfo["grid"]["color"] = t["grid"]
            axis.line.set_color(t["grid"])
        ax.tick_params(colors=t["fg"], labelsize=6, pad=0)
        ax.set_xlabel(labels[0], color=t["fg"], fontsize=7, labelpad=-4)
        ax.set_ylabel(labels[1], color=t["fg"], fontsize=7, labelpad=-4)
        ax.set_zlabel(labels[2], color=t["fg"], fontsize=7, labelpad=-4)
    else:
        ax.set_axis_off()
    fig.text(0.5, 0.93, title.upper(), color=t["fg"], ha="center", fontsize=10, fontweight="bold")
    fig.text(0.5, 0.03, theme.replace("-", " ").upper(), color=t["accent"], ha="center", fontsize=6.5)
    return fig, ax, t


def equal(ax, lim=1.0):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)  # noqa: E702
    ax.set_box_aspect((1, 1, 1))


# ----- charts --------------------------------------------------------------

def c_surface(th):
    fig, ax, t = setup(th, "Surface: ripple")
    x = np.linspace(-6, 6, 80); X, Y = np.meshgrid(x, x)  # noqa: E702
    R = np.hypot(X, Y) + 1e-9
    ax.plot_surface(X, Y, np.sin(R) / R, cmap=t["cmap"], linewidth=0, antialiased=True)
    return fig, ax


def c_wireframe(th):
    fig, ax, t = setup(th, "Wireframe: saddle")
    x = np.linspace(-2, 2, 30); X, Y = np.meshgrid(x, x)  # noqa: E702
    ax.plot_wireframe(X, Y, X**2 - Y**2, color=t["accent"], linewidth=0.6, rstride=1, cstride=1)
    return fig, ax


def c_contour3d(th):
    fig, ax, t = setup(th, "Contour 3D")
    x = np.linspace(-3, 3, 80); X, Y = np.meshgrid(x, x)  # noqa: E702
    Z = np.sin(X) * np.cos(Y) + 0.2 * X
    ax.contour3D(X, Y, Z, 28, cmap=t["cmap"])
    return fig, ax


def c_contourf_proj(th):
    fig, ax, t = setup(th, "Surface + projected contours")
    x = np.linspace(-3, 3, 70); X, Y = np.meshgrid(x, x)  # noqa: E702
    Z = np.exp(-(X**2 + Y**2)) * np.cos(2 * X) + 0.4 * np.exp(-((X - 1.5)**2 + (Y + 1)**2))
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], alpha=0.9, linewidth=0)
    ax.contourf(X, Y, Z, zdir="z", offset=Z.min() - 0.3, cmap=t["cmap"])
    ax.set_zlim(Z.min() - 0.3, Z.max())
    return fig, ax


def c_trisurf(th):
    fig, ax, t = setup(th, "Triangulated surface")
    rng = np.random.default_rng(SEED)
    x, y = rng.uniform(-2, 2, 400), rng.uniform(-2, 2, 400)
    ax.plot_trisurf(x, y, np.sin(x * 1.5) * np.cos(y * 1.5), cmap=t["cmap"], linewidth=0.1, edgecolor=t["grid"])
    return fig, ax


def c_bubble(th):
    fig, ax, t = setup(th, "Bubble scatter")
    rng = np.random.default_rng(SEED)
    p = rng.normal(size=(160, 3))
    s = 10 + 160 * rng.random(160)
    ax.scatter(*p.T, s=s, c=p[:, 2], cmap=t["cmap"], alpha=0.85, edgecolors="none", depthshade=True)
    return fig, ax


def c_bar3d(th):
    fig, ax, t = setup(th, "3D histogram")
    rng = np.random.default_rng(SEED)
    h, xe, ye = np.histogram2d(rng.normal(size=4000), rng.normal(size=4000) * 0.8, bins=12)
    xp, yp = np.meshgrid(xe[:-1], ye[:-1], indexing="ij")
    z = h.ravel()
    ax.bar3d(xp.ravel(), yp.ravel(), 0, 0.35, 0.3, z, color=t["cmap"](z / z.max()), shade=True)
    return fig, ax


def c_stem(th):
    fig, ax, t = setup(th, "3D stem")
    th_ = np.linspace(0, 4 * np.pi, 45)
    z = np.sin(th_) + 1.2
    ml, sl, bl = ax.stem(np.cos(th_), np.sin(th_), z, bottom=0)
    plt.setp(ml, color=t["accent"], markersize=4)
    plt.setp(sl, color=t["fg"], linewidth=0.8)
    plt.setp(bl, color=t["grid"])
    return fig, ax


def c_helix(th):
    fig, ax, t = setup(th, "Helix + spiral")
    u = np.linspace(0, 8 * np.pi, 600)
    for k in range(len(u) - 1):
        ax.plot(np.cos(u[k:k + 2]), np.sin(u[k:k + 2]), u[k:k + 2] / 8, color=t["cmap"](k / 600), lw=2)
    ax.plot(u / 25 * np.cos(u), u / 25 * np.sin(u), np.zeros_like(u) - 0.3, color=t["accent"], lw=1.2)
    return fig, ax


def c_quiver(th):
    fig, ax, t = setup(th, "Vector field (quiver)")
    g = np.linspace(-1, 1, 6); X, Y, Z = np.meshgrid(g, g, g)  # noqa: E702
    U, V, W = -Y, X, 0.4 * np.sin(np.pi * Z)
    mag = np.sqrt(U**2 + V**2 + W**2)
    ax.quiver(X, Y, Z, U, V, W, length=0.35, normalize=True, colors=t["cmap"](mag.ravel() / mag.max()))
    return fig, ax


def c_waterfall(th):
    fig, ax, t = setup(th, "Waterfall / ridgeline")
    x = np.linspace(0, 10, 100)
    for i, y in enumerate(np.linspace(0, 9, 10)):
        z = np.exp(-((x - 5 + 0.5 * y - 2) ** 2) / (1 + 0.15 * y)) * (1.2 + 0.1 * y)
        verts = [list(zip(x, np.full_like(x, y), z))]
        verts[0] += [(x[-1], y, 0), (x[0], y, 0)]
        ax.add_collection3d(Poly3DCollection(verts, facecolor=t["cmap"](i / 9), edgecolor=t["fg"], alpha=0.85, linewidths=0.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 9); ax.set_zlim(0, 2.6)  # noqa: E702
    return fig, ax


def c_voxels(th):
    fig, ax, t = setup(th, "Voxel sphere + cube")
    n = 14
    x, y, z = np.indices((n, n, n))
    sph = (x - 5)**2 + (y - 5)**2 + (z - 5)**2 < 20
    cube = (x >= 9) & (x < 13) & (y >= 9) & (y < 13) & (z >= 2) & (z < 6)
    filled = sph | cube
    colors = np.empty(filled.shape + (4,))
    d = (z / n)
    for i in np.ndindex(filled.shape):
        colors[i] = t["cmap"](0.2 + 0.8 * d[i])
    ax.voxels(filled, facecolors=colors, edgecolor=t["bg"], linewidth=0.2)
    return fig, ax


def _param(ax, X, Y, Z, t, color_by=None):
    c = (Z - Z.min()) / (np.ptp(Z) + 1e-9) if color_by is None else color_by
    ax.plot_surface(X, Y, Z, facecolors=t["cmap"](c), linewidth=0, antialiased=True, shade=False)


def c_torus(th):
    fig, ax, t = setup(th, "Torus", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 80), np.linspace(0, 2 * np.pi, 40))
    R, r = 1.0, 0.4
    X, Y, Z = (R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)
    _param(ax, X, Y, Z, t, color_by=(np.sin(3 * u) + 1) / 2)
    equal(ax, 1.0)
    return fig, ax


def c_mobius(th):
    fig, ax, t = setup(th, "Mobius strip", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 120), np.linspace(-0.4, 0.4, 14))
    X = (1 + v * np.cos(u / 2)) * np.cos(u)
    Y = (1 + v * np.cos(u / 2)) * np.sin(u)
    Z = v * np.sin(u / 2)
    _param(ax, X, Y, Z, t, color_by=u / (2 * np.pi))
    equal(ax, 1.0)
    return fig, ax


def c_globe(th):
    fig, ax, t = setup(th, "Sphere / globe", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 72), np.linspace(0, np.pi, 36))
    X, Y, Z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    _param(ax, X, Y, Z, t, color_by=(np.sin(4 * u) * np.sin(3 * v) + 1) / 2)
    ax.plot_wireframe(X * 1.01, Y * 1.01, Z * 1.01, color=t["grid"], linewidth=0.3, rstride=3, cstride=3)
    equal(ax, 1.0)
    return fig, ax


def c_lorenz(th):
    fig, ax, t = setup(th, "Lorenz attractor", axes=False)
    n, dt = 6000, 0.008
    p = np.empty((n, 3)); p[0] = (1, 1, 1)  # noqa: E702
    for i in range(n - 1):
        x, y, z = p[i]
        p[i + 1] = p[i] + dt * np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])
    seg = 15
    for k in range(0, n - seg, seg):
        ax.plot(*p[k:k + seg + 1].T, color=t["cmap"](k / n), lw=0.9)
    ax.set_box_aspect((1, 1, 1))
    return fig, ax


def c_network(th):
    fig, ax, t = setup(th, "3D network graph", axes=False)
    rng = np.random.default_rng(SEED)
    n = 40
    pos = rng.normal(size=(n, 3))
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if np.linalg.norm(pos[i] - pos[j]) < 1.3]
    for i, j in edges:
        ax.plot(*zip(pos[i], pos[j]), color=t["fg"], lw=0.6, alpha=0.3)
    deg = np.zeros(n)
    for i, j in edges:
        deg[i] += 1; deg[j] += 1  # noqa: E702
    ax.scatter(*pos.T, s=20 + 25 * deg, c=deg, cmap=t["cmap"], edgecolors=t["fg"], linewidths=0.3, depthshade=False)
    ax.set_box_aspect((1, 1, 1))
    return fig, ax


def c_slices(th):
    fig, ax, t = setup(th, "Stacked heatmap slices", axes=False)
    g = np.linspace(-1, 1, 40); X, Y = np.meshgrid(g, g)  # noqa: E702
    for i, z in enumerate(np.linspace(-0.9, 0.9, 6)):
        f = np.sin(3 * X + i) * np.cos(3 * Y - i) * np.exp(-(X**2 + Y**2))
        c = (f - f.min()) / np.ptp(f)
        ax.plot_surface(X, Y, np.full_like(X, z), facecolors=t["cmap"](c), alpha=0.55, linewidth=0, shade=False)
    equal(ax, 1.0)
    return fig, ax


def c_vortex(th):
    fig, ax, t = setup(th, "Streamlines (vortex)", axes=False)
    for r0 in np.linspace(0.15, 1.0, 9):
        for ph in (0, np.pi):
            s = np.linspace(0, 5 * np.pi, 300)
            x = r0 * np.cos(s + ph) * (1 - s / 25)
            y = r0 * np.sin(s + ph) * (1 - s / 25)
            z = -1 + 2 * s / (5 * np.pi)
            ax.plot(x, y, z, color=t["cmap"](r0), lw=1.2)
    equal(ax, 1.0)
    return fig, ax


def c_interference(th):
    fig, ax, t = setup(th, "Wave interference")
    x = np.linspace(-6, 6, 90); X, Y = np.meshgrid(x, x)  # noqa: E702
    Z = np.sin(np.hypot(X - 2, Y) * 2) / (1 + np.hypot(X - 2, Y)) + np.sin(np.hypot(X + 2, Y) * 2) / (1 + np.hypot(X + 2, Y))
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], linewidth=0, antialiased=True)
    return fig, ax


def c_neural_net(th):
    fig, ax, t = setup(th, "Neural network (3D diagram)", axes=False)
    layers = [(4, 4), (3, 3), (3, 3), (2, 2)]
    rng = np.random.default_rng(SEED)
    nodes = []
    for li, (a, b) in enumerate(layers):
        pts = [(li * 1.5, i - (a - 1) / 2, j - (b - 1) / 2) for i in range(a) for j in range(b)]
        nodes.append(np.array(pts))
    for L in range(len(nodes) - 1):
        for p in nodes[L]:
            for q in nodes[L + 1]:
                if rng.random() < 0.35:
                    ax.plot(*zip(p, q), color=t["fg"], lw=0.6, alpha=0.28)
    for li, pts in enumerate(nodes):
        ax.scatter(*pts.T, s=60, color=t["cmap"](0.25 + 0.75 * li / (len(nodes) - 1)),
                   edgecolors=t["fg"], linewidths=0.4, depthshade=False)
    ax.set_box_aspect((2, 1, 1))
    ax.set_xlim(-0.2, 4.7); ax.set_ylim(-2, 2); ax.set_zlim(-2, 2)  # noqa: E702
    return fig, ax


def c_dna(th):
    fig, ax, t = setup(th, "Double helix (DNA)", axes=False)
    s = np.linspace(0, 6 * np.pi, 400)
    for ph, c in ((0, t["accent"]), (np.pi, t["fg"])):
        ax.plot(np.cos(s + ph), np.sin(s + ph), s / 6, color=c, lw=2)
    for k in np.linspace(0, 6 * np.pi, 48):
        ax.plot([np.cos(k), -np.cos(k)], [np.sin(k), -np.sin(k)], [k / 6, k / 6], color=t["cmap"](k / (6 * np.pi)), lw=1.2)
    ax.set_box_aspect((1, 1, 2.2))
    return fig, ax


def c_galaxy(th):
    fig, ax, t = setup(th, "Spiral galaxy", axes=False)
    rng = np.random.default_rng(SEED)
    n = 2500
    r = rng.random(n) ** 0.7 * 3
    arm = rng.integers(0, 3, n) * 2 * np.pi / 3
    ang = arm + r * 1.4 + rng.normal(0, 0.25, n)
    z = rng.normal(0, 0.12, n) * np.exp(-r / 2)
    ax.scatter(r * np.cos(ang), r * np.sin(ang), z, s=2, c=r, cmap=t["cmap"].reversed(), alpha=0.9, depthshade=False)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-1.5, 1.5)  # noqa: E702
    ax.set_box_aspect((1, 1, 0.5))
    return fig, ax


def c_gaussian_mix(th):
    fig, ax, t = setup(th, "Gaussian mixture density")
    g = np.linspace(-4, 4, 90); X, Y = np.meshgrid(g, g)  # noqa: E702
    Z = sum(w * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s**2))
            for w, cx, cy, s in [(1, -1.5, -1, 0.7), (0.8, 1.8, 1.2, 0.9), (0.6, 0, 2.2, 0.6), (0.7, 2, -1.8, 0.5)])
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], linewidth=0, antialiased=True)
    return fig, ax


CHARTS = [c_surface, c_wireframe, c_contour3d, c_contourf_proj, c_trisurf, c_bubble,
          c_bar3d, c_stem, c_helix, c_quiver, c_waterfall, c_voxels, c_torus, c_mobius,
          c_globe, c_lorenz, c_network, c_slices, c_vortex, c_interference,
          c_neural_net, c_dna, c_galaxy, c_gaussian_mix]


def render_gif(builder, theme, path, frames=24, elev=22):
    fig, ax = builder(theme)
    imgs = []
    for i in range(frames):
        ax.view_init(elev=elev, azim=360.0 * i / frames - 60)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=96, method=Image.Quantize.MEDIANCUT))
    plt.close(fig)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0, optimize=True)


def main():
    args = [a for a in sys.argv[1:]]
    frames = 24
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]  # noqa: E702
    out = Path(args[0]) if args else Path("cinematic")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(CHARTS):
        theme = THEME_ORDER[i % len(THEME_ORDER)]
        path = out / f"{i + 1:02d}_{b.__name__[2:]}.gif"
        render_gif(b, theme, path, frames)
        print("wrote", path, f"({path.stat().st_size // 1024} KB, {theme})", flush=True)


if __name__ == "__main__":
    main()
