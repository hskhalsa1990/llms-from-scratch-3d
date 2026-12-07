# Toy Character-Level LM Demo

A tiny NumPy bigram language model that ties together the three NumPy bonus modules:

- [20_sampling-strategies](ch05__20_sampling-strategies__README.md): greedy, temperature, top-k, top-p, min-p, repetition penalty
- [21_speculative-decoding](ch05__21_speculative-decoding__README.md): a unigram draft model speeds up a bigram target model
- [22_quantization](ch05__22_quantization__README.md): int8 / int4 quantization of the model's logits and the resulting perplexity

```bash
python demo.py
pytest tests.py
```

`demo_output.txt` contains a sample run.

Note: the acceptance rate (accepted draft tokens / drafted tokens) falls as `k` grows because later draft tokens depend on earlier ones being accepted; a unigram draft is also a weak match for a bigram target. The output distribution still matches the target model.
