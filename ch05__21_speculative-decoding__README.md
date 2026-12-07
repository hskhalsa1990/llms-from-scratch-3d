# Speculative Decoding

A NumPy-only illustration of speculative decoding: a cheap draft model proposes `k` tokens, the target model verifies them, and each draft token `t` is accepted with probability `min(1, p(t)/q(t))`. On rejection, a token is resampled from the normalized residual `max(p - q, 0)`. This keeps the output distribution identical to sampling from the target model alone.

```python
from speculative import speculative_generate
ids, acceptance_rate = speculative_generate(draft_fn, target_fn, [0], max_new_tokens=20, k=4)
```

`draft_fn` and `target_fn` map a list of token ids to a next-token probability vector. Run `pytest tests.py`.
