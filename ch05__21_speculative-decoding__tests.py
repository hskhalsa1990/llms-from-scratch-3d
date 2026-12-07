# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import numpy as np

from speculative import speculative_generate, speculative_step

TARGET = np.array([0.5, 0.3, 0.15, 0.05])
DRAFT = np.array([0.25, 0.25, 0.25, 0.25])


def test_output_distribution_matches_target():
    rng = np.random.default_rng(0)
    counts = np.zeros(4)
    n = 20000
    for _ in range(n):
        out, _ = speculative_step(lambda i: DRAFT, lambda i: TARGET, [0], k=3, rng=rng)
        counts[out[0]] += 1
    assert np.abs(counts / n - TARGET).max() < 0.02


def test_identical_models_accept_everything():
    rng = np.random.default_rng(1)
    out, n_acc = speculative_step(lambda i: TARGET, lambda i: TARGET, [0], k=5, rng=rng)
    assert n_acc == 5 and len(out) == 6


def test_generate_length_and_rate():
    ids, rate = speculative_generate(lambda i: DRAFT, lambda i: TARGET, [0],
                                     max_new_tokens=17, k=4,
                                     rng=np.random.default_rng(2))
    assert len(ids) == 18 and 0.0 <= rate <= 1.0
