# Rotating 3D pie/donut charts of library usage in this repo (incl. TensorFlow).
# Scans .py/.ipynb files for imports, so the charts always match the repo.
# Upstream code (c) Sebastian Raschka, Apache 2.0.
#
# Usage:  python generate_framework_pies.py [output_dir] [--frames N]
# Requires: numpy, matplotlib, pillow

import collections
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from generate_cinematic_gallery import THEME_ORDER, THEMES, equal, render_gif, setup  # noqa: E402
from generate_chart_types_gallery import _wedge, col  # noqa: E402

LIBS = ["torch", "tensorflow", "tiktoken", "numpy", "matplotlib", "pandas", "transformers", "tqdm"]
ROOT = Path(__file__).resolve().parent.parent


def scan():
    usage, tf_by = collections.Counter(), collections.Counter()
    for f in ROOT.rglob("*"):
        if f.suffix not in (".py", ".ipynb") or not f.is_file():
            continue
        s = f.read_text(errors="ignore")
        top = f.relative_to(ROOT).parts[0]
        for lib in LIBS:
            if re.search(r'(^|\n|")\s*(import|from)\s+' + lib + r"\b", s):
                usage[lib] += 1
                if lib == "tensorflow":
                    tf_by[top] += 1
    return usage, tf_by


def make_pie(title, data, inner):
    def build(th):
        fig, ax, t = setup(th, title, axes=False)
        labels, vals = zip(*data.most_common())
        ang = np.concatenate([[0], np.cumsum(np.array(vals, float) / sum(vals) * 2 * np.pi)])
        for k in range(len(vals)):
            _wedge(ax, ang[k], ang[k + 1], inner, 1.0, 0, 0.3 + 0.04 * k, col(t, k, len(vals)))
        equal(ax, 1.0); ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 0.4))  # noqa: E702
        fig.legend([Patch(color=col(t, k, len(vals))) for k in range(len(vals))],
                   [f"{l} ({v})" for l, v in zip(labels, vals)], loc="lower left", fontsize=6,
                   facecolor=t["bg"], labelcolor=t["fg"], edgecolor=t["grid"])
        return fig, ax
    return build


def main():
    args = list(sys.argv[1:])
    frames = 24
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]  # noqa: E702
    out = Path(args[0]) if args else Path("framework_pies")
    out.mkdir(parents=True, exist_ok=True)
    usage, tf_by = scan()
    jobs = [("01_library_usage_pie", "Library usage: files importing each", usage, 0.0, "neon-noir"),
            ("02_library_usage_donut", "Library usage (donut)", usage, 0.5, "grid-runner"),
            ("03_tensorflow_by_chapter", "TensorFlow imports by chapter", tf_by, 0.0, "desert-dune")]
    for name, title, data, inner, theme in jobs:
        path = out / f"{name}.gif"
        render_gif(make_pie(title, data, inner), theme, path, frames)
        print("wrote", path, dict(data.most_common()), flush=True)


if __name__ == "__main__":
    main()
