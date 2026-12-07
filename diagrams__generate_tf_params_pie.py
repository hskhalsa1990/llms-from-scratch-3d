# Rotating 3D pie of parameters per layer for a TensorFlow/Keras model.
# With TensorFlow installed it builds a small Keras transformer block stack and counts
# real parameters per layer; without TensorFlow it falls back to the analytic
# GPT-2 small (124M) breakdown so the script still runs anywhere.
# Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_tf_params_pie.py [output.gif] [--frames N]

import collections
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from generate_cinematic_gallery import equal, render_gif, setup  # noqa: E402
from generate_chart_types_gallery import _wedge, col  # noqa: E402


def keras_params():
    import tensorflow as tf
    d, h, v, n = 256, 4, 5000, 4
    inp = tf.keras.Input((64,), dtype="int32")
    x = tf.keras.layers.Embedding(v, d, name="token_embedding")(inp)
    for i in range(n):
        a = tf.keras.layers.MultiHeadAttention(h, d // h, name=f"attention_{i}")(x, x)
        x = tf.keras.layers.LayerNormalization(name=f"norm_a_{i}")(x + a)
        f = tf.keras.layers.Dense(4 * d, activation="gelu", name=f"ffn_up_{i}")(x)
        f = tf.keras.layers.Dense(d, name=f"ffn_down_{i}")(f)
        x = tf.keras.layers.LayerNormalization(name=f"norm_f_{i}")(x + f)
    model = tf.keras.Model(inp, tf.keras.layers.Dense(v, name="output_head")(x))
    groups = collections.Counter()
    for layer in model.layers:
        if layer.count_params():
            groups[layer.name.rsplit("_", 1)[0] if layer.name[-1].isdigit() else layer.name] += layer.count_params()
    return groups, "Keras transformer: parameters per layer type"


def gpt2_params():
    d, v, ctx, n = 768, 50257, 1024, 12
    return collections.Counter({
        "token embedding": v * d, "position embedding": ctx * d,
        "attention": n * (4 * d * d + 4 * d), "feed-forward": n * (8 * d * d + 5 * d),
        "layer norms": (2 * n + 1) * 2 * d}), "GPT-2 small: parameters per component"


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]  # noqa: E702
    out = Path(args[0]) if args else Path("tf_params_pie.gif")
    try:
        data, title = keras_params()
    except ImportError:
        data, title = gpt2_params()
    labels, vals = zip(*data.most_common())

    def build(th):
        fig, ax, t = setup(th, title, axes=False)
        ang = np.concatenate([[0], np.cumsum(np.array(vals, float) / sum(vals) * 2 * np.pi)])
        for k in range(len(vals)):
            _wedge(ax, ang[k], ang[k + 1], 0.45, 1.0, 0, 0.3 + 0.04 * k, col(t, k, len(vals)))
        equal(ax, 1.0); ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 0.4))  # noqa: E702
        fig.legend([Patch(color=col(t, k, len(vals))) for k in range(len(vals))],
                   [f"{l} ({v / 1e6:.1f}M)" for l, v in zip(labels, vals)], loc="lower left",
                   fontsize=6, facecolor=t["bg"], labelcolor=t["fg"], edgecolor=t["grid"])
        return fig, ax

    render_gif(build, "deep-space", out, frames)
    print("wrote", out, dict(data))


if __name__ == "__main__":
    main()
