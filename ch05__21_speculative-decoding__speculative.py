# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# Bonus: speculative decoding (Leviathan et al., 2023) in plain NumPy.
# A cheap draft model proposes k tokens; the target model verifies them.
# The output distribution is exactly the target model's distribution.

import numpy as np


def speculative_step(draft_probs_fn, target_probs_fn, ids, k=4, rng=None):
    """One round. *_probs_fn(ids) -> next-token probability vector.

    Returns (new_token_ids, n_accepted_draft_tokens).
    """
    rng = rng or np.random.default_rng()
    ids = list(ids)

    # 1) Draft k tokens autoregressively
    drafted, q_list = [], []
    cur = list(ids)
    for _ in range(k):
        q = np.asarray(draft_probs_fn(cur), dtype=np.float64)
        t = int(rng.choice(q.size, p=q))
        drafted.append(t)
        q_list.append(q)
        cur.append(t)

    # 2) Verify with the target model
    out, n_acc = [], 0
    cur = list(ids)
    for t, q in zip(drafted, q_list):
        p = np.asarray(target_probs_fn(cur), dtype=np.float64)
        if rng.random() < min(1.0, p[t] / q[t]):
            out.append(t)
            cur.append(t)
            n_acc += 1
        else:
            residual = np.clip(p - q, 0.0, None)
            residual /= residual.sum()
            out.append(int(rng.choice(residual.size, p=residual)))
            return out, n_acc

    # 3) All accepted: bonus token from the target model
    p = np.asarray(target_probs_fn(cur), dtype=np.float64)
    out.append(int(rng.choice(p.size, p=p)))
    return out, n_acc


def speculative_generate(draft_probs_fn, target_probs_fn, ids, max_new_tokens=20,
                         k=4, rng=None):
    rng = rng or np.random.default_rng()
    ids = list(ids)
    n_start, drafted_total, accepted_total = len(ids), 0, 0
    while len(ids) - n_start < max_new_tokens:
        new, n_acc = speculative_step(draft_probs_fn, target_probs_fn, ids, k, rng)
        ids.extend(new)
        drafted_total += k
        accepted_total += n_acc
    rate = accepted_total / drafted_total if drafted_total else 0.0
    return ids[:n_start + max_new_tokens], rate
