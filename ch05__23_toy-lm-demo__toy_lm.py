# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# Bonus: a tiny NumPy character-level bigram LM that ties together the
# sampling (20), speculative decoding (21), and quantization (22) bonus modules.

import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
for _sub in ("20_sampling-strategies", "21_speculative-decoding", "22_quantization"):
    sys.path.insert(0, str(_here.parent / _sub))

from quantization import dequantize, quantize_absmax  # noqa: E402
from sampling import sample_next_token, softmax  # noqa: E402
from speculative import speculative_generate  # noqa: E402

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "a language model predicts the next token given the previous tokens. "
    "to build a large language model from scratch, we first prepare the data, "
    "then implement attention, stack transformer blocks, and train the model. "
    "after training, we generate text by sampling one token at a time. "
) * 3


class BigramLM:
    def __init__(self, text=CORPUS, smoothing=0.1):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        n = len(self.chars)
        counts = np.full((n, n), smoothing)
        ids = self.encode(text)
        for a, b in zip(ids[:-1], ids[1:]):
            counts[a, b] += 1
        self.probs = counts / counts.sum(1, keepdims=True)
        self.logits = np.log(self.probs)
        uni = np.bincount(ids, minlength=n) + smoothing
        self.unigram = uni / uni.sum()

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def next_logits(self, ids, logits=None):
        return (self.logits if logits is None else logits)[ids[-1]]

    def perplexity(self, text, logits=None):
        ids = self.encode(text)
        lg = self.logits if logits is None else logits
        nll = 0.0
        for a, b in zip(ids[:-1], ids[1:]):
            p = softmax(lg[a])
            nll -= np.log(p[b])
        return float(np.exp(nll / (len(ids) - 1)))

    def generate(self, prompt, n=60, logits=None, **sample_kwargs):
        ids = self.encode(prompt)
        rng = sample_kwargs.pop("rng", None)
        for _ in range(n):
            ids.append(sample_next_token(self.next_logits(ids, logits), ids, rng=rng, **sample_kwargs))
        return self.decode(ids)

    def quantized_logits(self, bits=8):
        q, s = quantize_absmax(self.logits, bits=bits, axis=1)
        return dequantize(q, s)


def speculative_text(lm, prompt, n=60, k=4, seed=0):
    target = lambda ids: softmax(lm.logits[ids[-1]])  # noqa: E731
    draft = lambda ids: lm.unigram  # noqa: E731
    ids, rate = speculative_generate(draft, target, lm.encode(prompt), n, k, np.random.default_rng(seed))
    return lm.decode(ids), rate
