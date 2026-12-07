# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import numpy as np
import pytest

from sampling import (apply_repetition_penalty, beam_search, min_p_filter,
                      sample_next_token, softmax, top_k_filter, top_p_filter)


def test_softmax_sums_to_one_and_is_stable():
    p = softmax([1000.0, 1001.0, 999.0])
    assert p.sum() == pytest.approx(1.0)
    assert np.argmax(p) == 1


def test_temperature_sharpens_and_flattens():
    logits = [2.0, 1.0, 0.0]
    assert softmax(logits, 0.1).max() > softmax(logits, 1.0).max() > softmax(logits, 5.0).max()
    with pytest.raises(ValueError):
        softmax(logits, 0.0)


def test_top_k():
    p = top_k_filter([0.5, 0.3, 0.15, 0.05], 2)
    assert (p > 0).sum() == 2 and p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(0.5 / 0.8)


def test_top_p_includes_crossing_token():
    p = top_p_filter([0.5, 0.3, 0.15, 0.05], 0.7)
    assert (p > 0).sum() == 2  # 0.5 + 0.3 >= 0.7
    p = top_p_filter([0.5, 0.3, 0.15, 0.05], 0.51)
    assert (p > 0).sum() == 2


def test_min_p():
    p = min_p_filter([0.6, 0.3, 0.07, 0.03], 0.2)  # threshold 0.12
    assert (p > 0).sum() == 2


def test_repetition_penalty_signs():
    out = apply_repetition_penalty([2.0, -2.0, 1.0], [0, 1], 2.0)
    assert out.tolist() == [1.0, -4.0, 1.0]


def test_greedy_and_reproducible_sampling():
    logits = [0.1, 3.0, 0.2]
    assert sample_next_token(logits, temperature=0) == 1
    a = sample_next_token(logits, rng=np.random.default_rng(0), top_k=2)
    b = sample_next_token(logits, rng=np.random.default_rng(0), top_k=2)
    assert a == b


def test_sampling_respects_top_k():
    rng = np.random.default_rng(1)
    logits = [5.0, 4.0, 0.0, 0.0, 0.0]
    draws = {sample_next_token(logits, top_k=2, rng=rng) for _ in range(200)}
    assert draws <= {0, 1}


def test_beam_search_beats_greedy():
    # Greedy picks token 0 first (p=.6) but then only gets 0.5/0.5 afterwards;
    # token 1 first (p=.4) leads to a near-certain continuation.
    def step(ids):
        if len(ids) == 1:
            return np.log([0.6, 0.4, 1e-9])
        return np.log([0.5, 0.5, 1e-9]) if ids[1] == 0 else np.log([0.99, 0.01, 1e-9])

    best = beam_search(step, [2], beam_width=2, max_new_tokens=2)
    assert best[1] == 1  # 0.4*0.99 = .396 > 0.6*0.5 = .30
