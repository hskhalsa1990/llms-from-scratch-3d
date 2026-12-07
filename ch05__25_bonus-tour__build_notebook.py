# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Builds bonus_tour.ipynb and executes its cells (plain exec, no Jupyter needed) so the
# notebook ships with outputs. Notebook tooling is not required: only numpy + matplotlib.
#
#   python build_notebook.py          # regenerate bonus_tour.ipynb with fresh outputs
#   python build_notebook.py --no-run # write the notebook without outputs

import base64
import contextlib
import io
import json
import os
import sys
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent

CELLS = [
("markdown", """# Bonus Tour: Decoding, Speculative Decoding, Quantization

A short, runnable tour of the NumPy bonus modules in `ch05/20` to `ch05/24`. Everything here uses only NumPy and Matplotlib, so no GPU or PyTorch is needed.

1. Sampling strategies: temperature, top-k, top-p
2. Speculative decoding
3. Weight quantization
4. A toy language model that ties them together
5. The same algorithm in many languages"""),
("code", """import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

root = Path.cwd()
for sub in ("20_sampling-strategies", "21_speculative-decoding", "22_quantization", "23_toy-lm-demo"):
    sys.path.insert(0, str(root.parent / sub))

from sampling import softmax, top_k_filter, top_p_filter, sample_next_token
from speculative import speculative_step
from quantization import quantize_absmax, dequantize, quantization_error
from toy_lm import BigramLM, CORPUS, speculative_text

plt.rcParams.update({"figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117", "axes.edgecolor": "#8b949e",
                     "text.color": "#c9d1d9", "axes.labelcolor": "#c9d1d9", "xtick.color": "#c9d1d9",
                     "ytick.color": "#c9d1d9", "axes.titlecolor": "#c9d1d9"})
print("modules loaded")"""),
("markdown", """## 1. Sampling strategies

Starting from six logits, temperature softmax gives the raw distribution; top-k and top-p then remove the tail and renormalize."""),
("code", """logits = np.array([2.0, 1.0, 0.1, -1.0, 0.5, 3.0])
raw = softmax(logits, 1.0)
k4 = top_k_filter(raw, 4)
p90 = top_p_filter(k4, 0.9)

for name, p in [("softmax", raw), ("+ top-k 4", k4), ("+ top-p 0.9", p90)]:
    print(f"{name:>12}: " + " ".join(f"{x:.3f}" for x in p))

x = np.arange(len(logits)); w = 0.27
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(x - w, raw, w, label="softmax", color="#58a6ff")
ax.bar(x, k4, w, label="top-k 4", color="#f78166")
ax.bar(x + w, p90, w, label="top-k 4 + top-p 0.9", color="#3fb950")
ax.set_xlabel("token id"); ax.set_ylabel("probability"); ax.legend(frameon=False)
ax.set_title("Filtering the distribution")
plt.tight_layout(); plt.show()"""),
("code", """temps = [0.5, 1.0, 2.0]
fig, ax = plt.subplots(figsize=(7, 3.2))
for t, c in zip(temps, ["#f78166", "#58a6ff", "#3fb950"]):
    ax.plot(softmax(logits, t), marker="o", label=f"T = {t}", color=c)
ax.set_xlabel("token id"); ax.set_ylabel("probability"); ax.legend(frameon=False)
ax.set_title("Temperature sharpens or flattens the distribution")
plt.tight_layout(); plt.show()"""),
("markdown", """## 2. Speculative decoding

A cheap draft model proposes tokens and the target model accepts or corrects them. The first emitted token should follow the *target* distribution exactly, whatever the draft is. Here we check that empirically."""),
("code", """target = np.array([0.5, 0.3, 0.15, 0.05])
draft = np.array([0.25, 0.25, 0.25, 0.25])
rng = np.random.default_rng(0)
counts = np.zeros(4); accepted = 0; n = 20000
for _ in range(n):
    out, acc = speculative_step(lambda ids: draft, lambda ids: target, [0], k=3, rng=rng)
    counts[out[0]] += 1; accepted += acc
print("target   :", target)
print("empirical:", np.round(counts / n, 3))
print(f"mean accepted draft tokens per round (k=3): {accepted / n:.2f}")"""),
("markdown", """## 3. Weight quantization

Symmetric absmax quantization with one scale per row. More bits means less error; an outlier row hurts per-tensor scaling much more than per-row scaling."""),
("code", """rng = np.random.default_rng(1)
w = rng.normal(size=(64, 128)); w[0] *= 40  # one outlier row

rows = []
for bits in (8, 6, 4, 3):
    e_t = quantization_error(w, dequantize(*quantize_absmax(w, bits)))["mse"]
    e_r = quantization_error(w, dequantize(*quantize_absmax(w, bits, axis=1)))["mse"]
    rows.append((bits, e_t, e_r))
    print(f"int{bits}: per-tensor MSE {e_t:.2e} | per-row MSE {e_r:.2e}")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.semilogy([r[0] for r in rows], [r[1] for r in rows], "o-", label="per-tensor", color="#f78166")
ax.semilogy([r[0] for r in rows], [r[2] for r in rows], "o-", label="per-row", color="#3fb950")
ax.set_xlabel("bits"); ax.set_ylabel("MSE"); ax.legend(frameon=False)
ax.set_title("Quantization error vs. bits (matrix with an outlier row)")
plt.tight_layout(); plt.show()"""),
("markdown", """## 4. A toy language model

A character-level bigram model in NumPy, used with all three ideas: sampling, speculative decoding (unigram draft, bigram target), and quantized logits."""),
("code", """lm = BigramLM()
print("greedy   :", lm.generate("the ", 50, temperature=0))
print("top-p 0.9:", lm.generate("the ", 50, rng=np.random.default_rng(123), top_p=0.9))
text, rate = speculative_text(lm, "the ", 50, k=2)
print(f"speculative (k=2, acceptance {rate:.2f}):", text)
print()
for bits in (None, 8, 4):
    lg = None if bits is None else lm.quantized_logits(bits)
    label = "fp64" if bits is None else f"int{bits}"
    print(f"{label:>5} perplexity: {lm.perplexity(CORPUS, lg):.4f}")"""),
("markdown", """## 5. One algorithm, many languages

`ch05/24_polyglot-sampling` implements top-k/top-p sampling in 20 languages. This cell runs whichever toolchains are installed on your machine and compares each output with the reference."""),
("code", """import subprocess
res = subprocess.run([sys.executable, str(root.parent / "24_polyglot-sampling" / "run_all.py")],
                     capture_output=True, text=True)
print(res.stdout)"""),
]


def run_cells():
    ns, outs, count = {}, [], 0
    for kind, src in CELLS:
        if kind != "code":
            outs.append(None)
            continue
        count += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {count}>", "exec"), ns)
        items = []
        if buf.getvalue():
            items.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            b = io.BytesIO()
            fig.savefig(b, format="png", dpi=110, facecolor=fig.get_facecolor())
            items.append({"output_type": "display_data", "metadata": {},
                          "data": {"image/png": base64.b64encode(b.getvalue()).decode(),
                                   "text/plain": ["<Figure>"]}})
            plt.close(fig)
        outs.append((items, count))
    return outs


def main():
    os.chdir(HERE)
    outs = [None] * len(CELLS) if "--no-run" in sys.argv else run_cells()
    cells = []
    for (kind, src), o in zip(CELLS, outs):
        cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            cell["execution_count"] = o[1] if o else None
            cell["outputs"] = o[0] if o else []
        cells.append(cell)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    (HERE / "bonus_tour.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote bonus_tour.ipynb")


if __name__ == "__main__":
    main()
