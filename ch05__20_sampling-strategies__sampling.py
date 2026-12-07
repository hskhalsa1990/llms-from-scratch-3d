# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# Bonus: decoding strategies implemented in plain NumPy so that each step
# can be inspected and tested without a GPU or PyTorch.

import numpy as np


def softmax(logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - np.max(z)  # numerical stability
    e = np.exp(z)
    return e / e.sum()


def apply_repetition_penalty(logits, generated_ids, penalty=1.2):
    """CTRL-style penalty: shrink positive logits, amplify negative ones."""
    out = np.array(logits, dtype=np.float64, copy=True)
    for t in set(generated_ids):
        out[t] = out[t] / penalty if out[t] > 0 else out[t] * penalty
    return out


def top_k_filter(probs, k):
    probs = np.asarray(probs, dtype=np.float64)
    if k <= 0 or k >= probs.size:
        return probs / probs.sum()
    kth = np.partition(probs, -k)[-k]
    out = np.where(probs >= kth, probs, 0.0)
    return out / out.sum()


def top_p_filter(probs, p):
    """Nucleus sampling: smallest set of tokens whose mass reaches p."""
    probs = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    cutoff = np.searchsorted(cum, p) + 1  # include the token crossing p
    keep = order[:cutoff]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def min_p_filter(probs, min_p):
    """Keep tokens with prob >= min_p * max prob."""
    probs = np.asarray(probs, dtype=np.float64)
    out = np.where(probs >= min_p * probs.max(), probs, 0.0)
    return out / out.sum()


def sample_next_token(logits, generated_ids=(), temperature=1.0, top_k=0,
                      top_p=1.0, min_p=0.0, repetition_penalty=1.0, rng=None):
    """Greedy decoding if temperature == 0, otherwise filtered sampling."""
    rng = rng or np.random.default_rng()
    logits = np.asarray(logits, dtype=np.float64)
    if repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, generated_ids, repetition_penalty)
    if temperature == 0:
        return int(np.argmax(logits))
    probs = softmax(logits, temperature)
    if top_k:
        probs = top_k_filter(probs, top_k)
    if top_p < 1.0:
        probs = top_p_filter(probs, top_p)
    if min_p > 0.0:
        probs = min_p_filter(probs, min_p)
    return int(rng.choice(probs.size, p=probs))


def beam_search(step_fn, start_ids, beam_width=3, max_new_tokens=10,
                eos_id=None, length_penalty=0.0):
    """Beam search over a model given as step_fn(ids) -> next-token logits.

    Scores are summed log-probs, divided by len**length_penalty.
    Returns the best token id list (including start_ids).
    """
    beams = [(list(start_ids), 0.0, False)]
    for _ in range(max_new_tokens):
        candidates = []
        for ids, score, done in beams:
            if done:
                candidates.append((ids, score, True))
                continue
            probs = softmax(step_fn(ids))
            logp = np.log(np.clip(probs, 1e-12, None))
            for t in np.argsort(-logp)[:beam_width]:
                finished = eos_id is not None and int(t) == eos_id
                candidates.append((ids + [int(t)], score + float(logp[t]), finished))

        def norm(c):
            return c[1] / (len(c[0]) ** length_penalty if length_penalty else 1.0)

        beams = sorted(candidates, key=norm, reverse=True)[:beam_width]
        if all(d for _, _, d in beams):
            break
    return max(beams, key=lambda c: c[1] / (len(c[0]) ** length_penalty if length_penalty else 1.0))[0]
