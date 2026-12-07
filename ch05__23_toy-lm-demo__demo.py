# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import numpy as np

from toy_lm import CORPUS, BigramLM, speculative_text


def main():
    lm = BigramLM()
    prompt = "the "
    print(f"vocab size: {len(lm.chars)}\n")

    print("== Sampling strategies ==")
    for name, kw in [("greedy", dict(temperature=0)),
                     ("temperature 0.8", dict(temperature=0.8)),
                     ("top-k 5", dict(temperature=1.0, top_k=5)),
                     ("top-p 0.9", dict(temperature=1.0, top_p=0.9)),
                     ("min-p 0.1", dict(temperature=1.0, min_p=0.1)),
                     ("rep. penalty 1.5", dict(temperature=0.8, repetition_penalty=1.5))]:
        print(f"{name:>17}: {lm.generate(prompt, 60, rng=np.random.default_rng(123), **kw)}")

    print("\n== Speculative decoding (unigram draft, bigram target) ==")
    for k in (1, 2, 4, 8):
        text, rate = speculative_text(lm, prompt, 60, k)
        print(f"k={k}: acceptance rate {rate:.2f} | {text}")

    print("\n== Weight quantization of the bigram logits ==")
    print(f"fp64 perplexity: {lm.perplexity(CORPUS):.4f}")
    for bits in (8, 4):
        print(f"int{bits} perplexity: {lm.perplexity(CORPUS, lm.quantized_logits(bits)):.4f}")


if __name__ == "__main__":
    main()
