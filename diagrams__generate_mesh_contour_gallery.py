# 3D mesh and 3D contour gallery (rotating 360-degree GIFs, cinematic themes).
# Gallery added by Harpreet Singh. Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_mesh_contour_gallery.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow  (reuses helpers from generate_cinematic_gallery.py)

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from generate_cinematic_gallery import THEME_ORDER, THEMES, equal, render_gif, setup  # noqa: E402

SEED = 11


def norm01(a):
    return (a - a.min()) / (np.ptp(a) + 1e-12)


def mesh_surface(ax, X, Y, Z, t, c=None, edge=0.35):
    c = norm01(Z) if c is None else c
    ax.plot_surface(X, Y, Z, facecolors=t["cmap"](c), edgecolor=t["bg"], linewidth=edge,
                    antialiased=True, shade=False, rstride=1, cstride=1)


# ----- meshes ----------------------------------------------------------------

def icosphere(levels=2):
    p = (1 + 5 ** 0.5) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
         (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    v = [np.array(a, float) / np.linalg.norm(a) for a in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(levels):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (v[a] + v[b]) / 2
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f)


def m_icosphere(th):
    fig, ax, t = setup(th, "Mesh: icosphere", axes=False)
    v, f = icosphere(2)
    tri = v[f]
    z = tri[:, :, 2].mean(1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=t["cmap"](norm01(z)), edgecolor=t["bg"], linewidths=0.5))
    equal(ax, 1.0)
    return fig, ax


def m_terrain(th):
    fig, ax, t = setup(th, "Mesh: terrain triangulation", axes=False)
    rng = np.random.default_rng(SEED)
    x, y = rng.uniform(-3, 3, 600), rng.uniform(-3, 3, 600)
    z = np.sin(x) * np.cos(y) + 0.5 * np.sin(2.3 * x + 1) * np.cos(1.7 * y) + 0.15 * np.sin(5 * x)
    tri = mtri.Triangulation(x, y)
    ax.plot_trisurf(tri, z, cmap=t["cmap"], edgecolor=t["bg"], linewidth=0.25)
    ax.set_box_aspect((1, 1, 0.5))
    return fig, ax


def m_delaunay_ring(th):
    fig, ax, t = setup(th, "Mesh: Delaunay disk", axes=False)
    r = np.repeat(np.linspace(0.1, 1, 9), 18)
    a = np.concatenate([np.linspace(0, 2 * np.pi, 18, endpoint=False) + 0.2 * i for i in range(9)])
    x, y = np.append(r * np.cos(a), 0), np.append(r * np.sin(a), 0)
    z = np.cos(4 * np.hypot(x, y)) * np.exp(-np.hypot(x, y))
    ax.plot_trisurf(mtri.Triangulation(x, y), z, cmap=t["cmap"], edgecolor=t["fg"], linewidth=0.3, alpha=0.95)
    ax.set_box_aspect((1, 1, 0.5))
    return fig, ax


def m_cylinder(th):
    fig, ax, t = setup(th, "Mesh: cylinder", axes=False)
    u, z = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(-1, 1, 16))
    mesh_surface(ax, np.cos(u), np.sin(u), z, t, c=(np.sin(3 * u) + 1) / 2)
    equal(ax, 1.0)
    return fig, ax


def m_cone(th):
    fig, ax, t = setup(th, "Mesh: cone", axes=False)
    u, h = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, 1, 14))
    mesh_surface(ax, (1 - h) * np.cos(u), (1 - h) * np.sin(u), 2 * h - 1, t, c=h)
    equal(ax, 1.0)
    return fig, ax


def m_trefoil(th):
    fig, ax, t = setup(th, "Mesh: trefoil knot tube", axes=False)
    s = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    c = np.stack([np.sin(s) + 2 * np.sin(2 * s), np.cos(s) - 2 * np.cos(2 * s), -np.sin(3 * s)], 1)
    d1 = np.stack([np.cos(s) + 4 * np.cos(2 * s), -np.sin(s) + 4 * np.sin(2 * s), -3 * np.cos(3 * s)], 1)
    d2 = np.stack([-np.sin(s) - 8 * np.sin(2 * s), -np.cos(s) + 8 * np.cos(2 * s), 9 * np.sin(3 * s)], 1)
    T = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
    B = np.cross(d1, d2); B /= np.linalg.norm(B, axis=1, keepdims=True)  # noqa: E702
    N = np.cross(B, T)
    ph = np.linspace(0, 2 * np.pi, 14)
    r = 0.35
    X = c[:, None, 0] + r * (np.cos(ph)[None] * N[:, None, 0] + np.sin(ph)[None] * B[:, None, 0])
    Y = c[:, None, 1] + r * (np.cos(ph)[None] * N[:, None, 1] + np.sin(ph)[None] * B[:, None, 1])
    Z = c[:, None, 2] + r * (np.cos(ph)[None] * N[:, None, 2] + np.sin(ph)[None] * B[:, None, 2])
    cc = np.repeat((np.arange(len(s)) / len(s))[:, None], len(ph), 1)
    mesh_surface(ax, X, Y, Z, t, c=cc, edge=0.2)
    ax.set_box_aspect((1, 1, 0.6)); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_zlim(-2, 2)  # noqa: E702
    return fig, ax


def m_klein(th):
    fig, ax, t = setup(th, "Mesh: Klein bottle (figure-8)", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 70), np.linspace(0, 2 * np.pi, 30))
    a = 2.0
    w = a + np.cos(u / 2) * np.sin(v) - np.sin(u / 2) * np.sin(2 * v)
    X, Y, Z = w * np.cos(u), w * np.sin(u), np.sin(u / 2) * np.sin(v) + np.cos(u / 2) * np.sin(2 * v)
    mesh_surface(ax, X, Y, Z, t, c=u / (2 * np.pi), edge=0.2)
    ax.set_box_aspect((1, 1, 0.5)); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_zlim(-2, 2)  # noqa: E702
    return fig, ax


def m_enneper(th):
    fig, ax, t = setup(th, "Mesh: Enneper surface", axes=False)
    u, v = np.meshgrid(np.linspace(-1.4, 1.4, 40), np.linspace(-1.4, 1.4, 40))
    mesh_surface(ax, u - u**3 / 3 + u * v**2, v - v**3 / 3 + v * u**2, u**2 - v**2, t, edge=0.25)
    ax.set_box_aspect((1, 1, 0.8))
    return fig, ax


def m_catenoid(th):
    fig, ax, t = setup(th, "Mesh: catenoid", axes=False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 48), np.linspace(-1.6, 1.6, 22))
    mesh_surface(ax, np.cosh(v) * np.cos(u), np.cosh(v) * np.sin(u), v, t, c=(v + 1.6) / 3.2)
    ax.set_box_aspect((1, 1, 1)); ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_zlim(-1.6, 1.6)  # noqa: E702
    return fig, ax


def m_seashell(th):
    fig, ax, t = setup(th, "Mesh: seashell", axes=False)
    u, v = np.meshgrid(np.linspace(0, 6 * np.pi, 90), np.linspace(0, 2 * np.pi, 26))
    e1, e2 = np.exp(u / (6 * np.pi)), np.exp(u / (3 * np.pi))
    X = 2 * (1 - e1) * np.cos(u) * np.cos(v / 2) ** 2
    Y = 2 * (-1 + e1) * np.sin(u) * np.cos(v / 2) ** 2
    Z = 1 - e2 - np.sin(v) + e1 * np.sin(v)
    mesh_surface(ax, X, Y, Z, t, c=u / (6 * np.pi), edge=0.15)
    ax.set_box_aspect((1, 1, 1))
    return fig, ax


# ----- contours --------------------------------------------------------------

def grid(lim=3, n=120):
    g = np.linspace(-lim, lim, n)
    return np.meshgrid(g, g)


def k_himmelblau(th):
    fig, ax, t = setup(th, "Contour: Himmelblau", ("x", "y", "log f"))
    X, Y = grid(5)
    Z = np.log1p((X**2 + Y - 11) ** 2 + (X + Y**2 - 7) ** 2)
    ax.contour3D(X, Y, Z, 30, cmap=t["cmap"])
    ax.contourf(X, Y, Z, zdir="z", offset=-1, cmap=t["cmap"], alpha=0.8)
    ax.set_zlim(-1, Z.max())
    return fig, ax


def k_three_walls(th):
    fig, ax, t = setup(th, "Contour: projections on 3 walls", ("x", "y", "z"))
    X, Y = grid(3, 90)
    Z = np.sin(X) * np.cos(Y) + 0.4 * np.exp(-((X - 1) ** 2 + (Y + 1) ** 2))
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], alpha=0.65, linewidth=0)
    ax.contour(X, Y, Z, zdir="z", offset=-2, cmap=t["cmap"])
    ax.contour(X, Y, Z, zdir="x", offset=-3.2, cmap=t["cmap"])
    ax.contour(X, Y, Z, zdir="y", offset=3.2, cmap=t["cmap"])
    ax.set_xlim(-3.2, 3); ax.set_ylim(-3, 3.2); ax.set_zlim(-2, 1.6)  # noqa: E702
    return fig, ax


def k_contourf_stack(th):
    fig, ax, t = setup(th, "Contour: filled slices stack", axes=False)
    X, Y = grid(2, 90)
    for i, z0 in enumerate(np.linspace(-1, 1, 5)):
        F = np.sin(2.5 * X + i) * np.cos(2.5 * Y - i) * np.exp(-(X**2 + Y**2) / 3)
        ax.contourf(X, Y, F, zdir="z", offset=z0, levels=12, cmap=t["cmap"], alpha=0.6)
    equal(ax, 2.0); ax.set_zlim(-1.2, 1.2)  # noqa: E702
    return fig, ax


def k_topo(th):
    fig, ax, t = setup(th, "Contour: topographic stack", axes=False)
    X, Y = grid(3, 140)
    Z = (np.exp(-((X + 1) ** 2 + Y**2)) * 2 + np.exp(-((X - 1.2) ** 2 + (Y - 1) ** 2) * 1.5) * 1.6
         + 0.2 * np.sin(2 * X) * np.cos(2 * Y))
    ax.contour(X, Y, Z, zdir="z", levels=np.linspace(Z.min(), Z.max(), 22), cmap=t["cmap"], linewidths=1.1)
    ax.contour(X, Y, Z, zdir="z", offset=Z.min() - 0.3, levels=14, cmap=t["cmap"], linewidths=0.6)
    ax.set_box_aspect((1, 1, 0.6)); ax.set_zlim(Z.min() - 0.3, Z.max())
    return fig, ax


def k_saddle(th):
    fig, ax, t = setup(th, "Contour: saddle level sets")
    X, Y = grid(2, 80)
    Z = X**2 - Y**2
    ax.plot_surface(X, Y, Z, color=t["grid"], alpha=0.35, linewidth=0)
    ax.contour(X, Y, Z, zdir="z", levels=np.linspace(-4, 4, 21), cmap=t["cmap"], linewidths=1.4)
    ax.contour(X, Y, Z, zdir="z", offset=-4.5, levels=np.linspace(-4, 4, 21), cmap=t["cmap"])
    ax.set_zlim(-4.5, 4)
    return fig, ax


def k_slices_field(th):
    fig, ax, t = setup(th, "Contour: slices of a 3D scalar field", axes=False)
    X, Y = grid(2, 80)
    for z0 in (-1.2, -0.4, 0.4, 1.2):
        F = np.sin(2 * X) * np.sin(2 * Y) * np.cos(2 * z0) + (X**2 + Y**2 + z0**2) / 6
        ax.contourf(X, Y, F, zdir="z", offset=z0, levels=14, cmap=t["cmap"], alpha=0.55)
        ax.contour(X, Y, F, zdir="z", offset=z0, levels=14, colors=t["bg"], linewidths=0.3)
    equal(ax, 2.0); ax.set_zlim(-1.5, 1.5)  # noqa: E702
    return fig, ax


def k_radial(th):
    fig, ax, t = setup(th, "Contour: radial rings", axes=False)
    for i, r in enumerate(np.linspace(0.15, 2.0, 26)):
        a = np.linspace(0, 2 * np.pi, 200)
        z = np.cos(4 * r) * np.exp(-r / 1.6) + 0.12 * np.cos(6 * a)
        ax.plot(r * np.cos(a), r * np.sin(a), z, color=t["cmap"](i / 25), lw=1.2)
    equal(ax, 2.0); ax.set_zlim(-1, 1)  # noqa: E702
    return fig, ax


def k_rosenbrock(th):
    fig, ax, t = setup(th, "Contour: Rosenbrock + descent path", ("x", "y", "log f"))
    xg = np.linspace(-2, 2, 120); yg = np.linspace(-1, 3, 120)  # noqa: E702
    X, Y = np.meshgrid(xg, yg)
    f = lambda x, y: np.log1p((1 - x) ** 2 + 100 * (y - x**2) ** 2)  # noqa: E731
    Z = f(X, Y)
    ax.contour(X, Y, Z, zdir="z", offset=Z.min() - 0.5, levels=18, cmap=t["cmap"])
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], alpha=0.55, linewidth=0)
    p = np.array([-1.6, 2.4]); path = [p.copy()]  # noqa: E702
    for _ in range(400):
        gx = -2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2)
        gy = 200 * (p[1] - p[0] ** 2)
        p = p - 0.0009 * np.array([gx, gy]); path.append(p.copy())  # noqa: E702
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], f(path[:, 0], path[:, 1]) + 0.15, color="white", lw=2)
    ax.set_zlim(Z.min() - 0.5, Z.max())
    return fig, ax


def k_torus_rings(th):
    fig, ax, t = setup(th, "Contour: torus cross-sections", axes=False)
    R, r = 1.0, 0.45
    for i, z0 in enumerate(np.linspace(-r * 0.97, r * 0.97, 18)):
        rr = np.sqrt(r**2 - z0**2)
        a = np.linspace(0, 2 * np.pi, 160)
        for rad in (R - rr, R + rr):
            ax.plot(rad * np.cos(a), rad * np.sin(a), np.full_like(a, z0), color=t["cmap"](i / 17), lw=1.2)
    equal(ax, 1.3)
    return fig, ax


def k_side_projections(th):
    fig, ax, t = setup(th, "Contour: ridge + side projections", ("x", "y", "z"))
    X, Y = grid(3, 90)
    Z = np.exp(-((X - 0.8) ** 2 / 2 + (Y + 0.5) ** 2 / 3)) + 0.7 * np.exp(-((X + 1.2) ** 2 + (Y - 1) ** 2))
    ax.plot_surface(X, Y, Z, cmap=t["cmap"], alpha=0.7, linewidth=0)
    ax.contourf(X, Y, Z, zdir="z", offset=-0.3, cmap=t["cmap"], levels=12)
    ax.contourf(X, Y, Z, zdir="x", offset=-3, cmap=t["cmap"], levels=12)
    ax.contourf(X, Y, Z, zdir="y", offset=3, cmap=t["cmap"], levels=12)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-0.3, 1.3)  # noqa: E702
    return fig, ax


CHARTS = [m_icosphere, m_terrain, m_delaunay_ring, m_cylinder, m_cone, m_trefoil, m_klein, m_enneper,
          m_catenoid, m_seashell, k_himmelblau, k_three_walls, k_contourf_stack, k_topo, k_saddle,
          k_slices_field, k_radial, k_rosenbrock, k_torus_rings, k_side_projections]


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]  # noqa: E702
    out = Path(args[0]) if args else Path("mesh_contour")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(CHARTS):
        theme = THEME_ORDER[(i + 3) % len(THEME_ORDER)]
        path = out / f"{i + 1:02d}_{b.__name__[2:]}.gif"
        render_gif(b, theme, path, frames)
        print("wrote", path, f"({path.stat().st_size // 1024} KB, {theme})", flush=True)


if __name__ == "__main__":
    main()
