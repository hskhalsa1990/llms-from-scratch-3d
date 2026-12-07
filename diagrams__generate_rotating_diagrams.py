# Rotating 360-degree 3D diagrams (dark themes) for LLMs-from-scratch.
# Diagrams added by Harpreet Singh. Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_rotating_diagrams.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

THEMES = {
    "github-dark": dict(bg="#0d1117", fg="#c9d1d9", grid="#30363d", cmap="viridis", accent="#58a6ff"),
    "dracula": dict(bg="#282a36", fg="#f8f8f2", grid="#44475a", cmap="plasma", accent="#ff79c6"),
    "nord": dict(bg="#2e3440", fg="#eceff4", grid="#4c566a", cmap="cool", accent="#88c0d0"),
    "midnight": dict(bg="#0b0f1a", fg="#e6edf3", grid="#27304a", cmap="magma", accent="#f78166"),
    "solarized-dark": dict(bg="#002b36", fg="#eee8d5", grid="#073642", cmap="YlGnBu_r", accent="#b58900"),
}
THEME_ORDER = list(THEMES)


def setup(theme, title, xlabel, ylabel, zlabel):
    t = THEMES[theme]
    fig = plt.figure(figsize=(6.4, 5.0), dpi=80, facecolor=t["bg"])
    ax = fig.add_subplot(111, projection="3d", facecolor=t["bg"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(matplotlib.colors.to_rgba(t["bg"]))
        axis._axinfo["grid"]["color"] = t["grid"]
        axis.line.set_color(t["fg"])
    ax.tick_params(colors=t["fg"], labelsize=7)
    ax.set_xlabel(xlabel, color=t["fg"], fontsize=8, labelpad=2)
    ax.set_ylabel(ylabel, color=t["fg"], fontsize=8, labelpad=2)
    ax.set_zlabel(zlabel, color=t["fg"], fontsize=8, labelpad=2)
    fig.suptitle(title, color=t["fg"], fontsize=11, y=0.96)
    fig.text(0.5, 0.02, f"theme: {theme}", color=t["grid"], ha="center", fontsize=7)
    return fig, ax, t


# ----- the ten diagrams ---------------------------------------------------

def d01_embedding_space(theme):
    """Illustrative token-embedding clusters (synthetic data)."""
    fig, ax, t = setup(theme, "1. Token embedding space (illustrative)", "dim 1", "dim 2", "dim 3")
    rng = np.random.default_rng(0)
    cmap = matplotlib.colormaps[t["cmap"]]
    for i, name in enumerate(["verbs", "nouns", "numbers", "punct", "names"]):
        c = rng.normal(0, 2.2, 3)
        pts = c + rng.normal(0, 0.5, (40, 3))
        ax.scatter(*pts.T, s=14, color=cmap(i / 4), label=name, depthshade=True)
    ax.legend(fontsize=7, facecolor=t["bg"], labelcolor=t["fg"], edgecolor=t["grid"], loc="upper left")
    return fig, ax


def d02_attention_bars(theme):
    """Causal self-attention weights (random scores, softmax, causal mask)."""
    n = 12
    fig, ax, t = setup(theme, "2. Causal attention weights", "key position", "query position", "weight")
    rng = np.random.default_rng(1)
    s = rng.normal(0, 1.5, (n, n))
    s[np.triu_indices(n, 1)] = -np.inf
    w = np.exp(s - s.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    x, y = np.meshgrid(range(n), range(n))
    cmap = matplotlib.colormaps[t["cmap"]]
    ax.bar3d(x.ravel(), y.ravel(), 0, 0.8, 0.8, w.ravel(), color=cmap(w.ravel() / w.max()), shade=True)
    return fig, ax


def d03_positional_encoding(theme):
    fig, ax, t = setup(theme, "3. Sinusoidal positional encoding", "position", "dimension", "value")
    pos, dim, d = np.arange(64), np.arange(32), 32
    P, D = np.meshgrid(pos, dim, indexing="ij")
    ang = P / np.power(10000, (2 * (D // 2)) / d)
    Z = np.where(D % 2 == 0, np.sin(ang), np.cos(ang))
    ax.plot_surface(P, D, Z, cmap=t["cmap"], linewidth=0, antialiased=True)
    return fig, ax


def d04_loss_landscape(theme):
    """Synthetic non-convex loss with a gradient-descent path."""
    fig, ax, t = setup(theme, "4. Loss landscape + gradient descent", "w1", "w2", "loss")
    f = lambda x, y: 0.1 * (x**2 + y**2) + np.sin(x) * np.cos(y) + 1.2  # noqa: E731
    g = np.linspace(-4, 4, 70)
    X, Y = np.meshgrid(g, g)
    ax.plot_surface(X, Y, f(X, Y), cmap=t["cmap"], alpha=0.85, linewidth=0)
    p = np.array([3.2, 3.0])
    path = [p.copy()]
    for _ in range(60):
        dx = 0.2 * p[0] + np.cos(p[0]) * np.cos(p[1])
        dy = 0.2 * p[1] - np.sin(p[0]) * np.sin(p[1])
        p = p - 0.25 * np.array([dx, dy])
        path.append(p.copy())
    path = np.array(path)
    z = f(path[:, 0], path[:, 1]) + 0.35  # lift above the surface so it stays visible
    ax.plot(path[:, 0], path[:, 1], z, color="white", lw=2.5, zorder=10)
    ax.scatter(path[::6, 0], path[::6, 1], z[::6], color=t["accent"], s=22, depthshade=False, zorder=11)
    return fig, ax


def d05_softmax_temperature(theme):
    fig, ax, t = setup(theme, "5. Softmax vs. temperature", "token rank", "temperature", "probability")
    logits = np.array([4.0, 3.0, 2.2, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
    temps = np.linspace(0.2, 3.0, 40)
    P = np.array([np.exp((logits - logits.max()) / T) / np.exp((logits - logits.max()) / T).sum() for T in temps])
    X, Y = np.meshgrid(np.arange(len(logits)), temps)
    ax.plot_surface(X, Y, P, cmap=t["cmap"], linewidth=0)
    return fig, ax


def d06_kv_cache_layers(theme):
    """KV cache (MHA, 32 heads x 128 dim, fp16) vs. sequence length and layers."""
    fig, ax, t = setup(theme, "6. KV-cache memory: context x layers", "context (k tokens)", "layers", "GB")
    ctx = np.linspace(1, 32, 32)
    L = np.arange(4, 65, 2)
    C, LL = np.meshgrid(ctx, L)
    gb = 2 * LL * 32 * 128 * (C * 1024) * 2 / 1e9
    ax.plot_surface(C, LL, gb, cmap=t["cmap"], linewidth=0)
    return fig, ax


def d07_gqa_memory(theme):
    """KV cache for 32 layers vs. context and number of KV heads (GQA)."""
    fig, ax, t = setup(theme, "7. GQA: KV heads vs. cache memory", "context (k tokens)", "KV heads", "GB")
    ctx = np.linspace(1, 32, 32)
    kv = np.array([1, 2, 4, 8, 16, 32])
    C, K = np.meshgrid(ctx, kv)
    gb = 2 * 32 * K * 128 * (C * 1024) * 2 / 1e9
    ax.plot_surface(C, np.log2(K), gb, cmap=t["cmap"], linewidth=0)
    ax.set_yticks(np.log2(kv))
    ax.set_yticklabels([str(k) for k in kv])
    return fig, ax


def d08_parameter_scaling(theme):
    """GPT parameter estimate: 12 * L * d^2 + vocab * d  (billions)."""
    fig, ax, t = setup(theme, "8. Parameter count scaling", "d_model", "layers", "params (B)")
    d = np.linspace(256, 4096, 40)
    L = np.arange(4, 65, 2)
    D, LL = np.meshgrid(d, L)
    ax.plot_surface(D, LL, (12 * LL * D**2 + 50257 * D) / 1e9, cmap=t["cmap"], linewidth=0)
    return fig, ax


def d09_transformer_stack(theme):
    """12 stacked transformer blocks as 3D boxes (architecture sketch)."""
    fig, ax, t = setup(theme, "9. Transformer block stack (12 layers)", "", "", "depth")
    cmap = matplotlib.colormaps[t["cmap"]]
    for i in range(12):
        ax.bar3d(0, 0, i * 1.2, 3, 3, 0.9, color=cmap(0.25 + 0.75 * i / 11), alpha=0.9, shade=True)
        ax.bar3d(3.3, 0.8, i * 1.2 + 0.1, 0.8, 1.4, 0.7, color=t["accent"], alpha=0.5, shade=True)
    ax.bar3d(0, 0, -1.3, 3, 3, 0.8, color=t["fg"], alpha=0.35)  # embeddings
    ax.bar3d(0, 0, 14.7, 3, 3, 0.8, color=t["fg"], alpha=0.35)  # output head
    ax.set_xticks([]); ax.set_yticks([])  # noqa: E702
    return fig, ax


def d10_speculative_speedup(theme):
    """Expected tokens per target pass: (1 - a^(k+1)) / (1 - a)."""
    fig, ax, t = setup(theme, "10. Speculative decoding speedup", "draft length k", "acceptance rate", "tokens / target pass")
    k = np.arange(1, 13)
    a = np.linspace(0.3, 0.95, 30)
    K, A = np.meshgrid(k, a)
    ax.plot_surface(K, A, (1 - A ** (K + 1)) / (1 - A), cmap=t["cmap"], linewidth=0)
    return fig, ax


DIAGRAMS = [d01_embedding_space, d02_attention_bars, d03_positional_encoding,
            d04_loss_landscape, d05_softmax_temperature, d06_kv_cache_layers,
            d07_gqa_memory, d08_parameter_scaling, d09_transformer_stack,
            d10_speculative_speedup]


def render_gif(builder, theme, path, frames=36, elev=24):
    fig, ax = builder(theme)
    imgs = []
    for i in range(frames):
        ax.view_init(elev=elev, azim=(360.0 * i / frames) - 60)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    plt.close(fig)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=90, loop=0, optimize=True)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path("gifs")
    frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 36
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(DIAGRAMS):
        theme = THEME_ORDER[i % len(THEME_ORDER)]
        name = out / f"{i + 1:02d}_{b.__name__[4:]}.gif"
        render_gif(b, theme, name, frames)
        print("wrote", name, f"({name.stat().st_size // 1024} KB, {theme})")


if __name__ == "__main__":
    main()
