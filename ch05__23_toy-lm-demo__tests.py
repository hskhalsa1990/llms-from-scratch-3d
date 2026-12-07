# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import numpy as np

from toy_lm import CORPUS, BigramLM, speculative_text

LM = BigramLM()


def test_rows_are_distributions():
    assert np.allclose(LM.probs.sum(1), 1.0)


def test_roundtrip_encoding():
    assert LM.decode(LM.encode("the model")) == "the model"


def test_generation_is_reproducible_and_valid():
    a = LM.generate("the ", 30, rng=np.random.default_rng(1), top_k=5)
    b = LM.generate("the ", 30, rng=np.random.default_rng(1), top_k=5)
    assert a == b and len(a) == 34 and set(a) <= set(LM.chars)


def test_greedy_is_deterministic():
    assert LM.generate("the ", 20, temperature=0) == LM.generate("the ", 20, temperature=0)


def test_quantization_degrades_gracefully():
    p_fp = LM.perplexity(CORPUS)
    p8 = LM.perplexity(CORPUS, LM.quantized_logits(8))
    p4 = LM.perplexity(CORPUS, LM.quantized_logits(4))
    assert abs(p8 - p_fp) / p_fp < 0.02
    assert abs(p4 - p_fp) >= abs(p8 - p_fp)


def test_speculative_text_length_and_rate():
    text, rate = speculative_text(LM, "the ", 40, 4)
    assert len(text) == 44 and 0.0 <= rate <= 1.0
