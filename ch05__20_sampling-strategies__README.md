# Decoding and Sampling Strategies

A small, dependency-light (NumPy only) companion to the text-generation code in chapter 5. Every strategy is a short function that can be tested step by step.

- `softmax(logits, temperature)`: temperature scaling
- `apply_repetition_penalty`: CTRL-style repetition penalty
- `top_k_filter`, `top_p_filter` (nucleus), `min_p_filter`
- `sample_next_token`: greedy (`temperature=0`) or filtered sampling
- `beam_search`: beam search with optional length penalty

```python
import numpy as np
from sampling import sample_next_token

logits = np.array([2.0, 1.0, 0.5, -1.0])
sample_next_token(logits, temperature=0.8, top_p=0.9, rng=np.random.default_rng(123))
```

Run the tests from this folder with `pytest tests.py`.

To use a strategy with the GPT model, pass the last-position logits (`logits[0, -1].detach().cpu().numpy()`) to `sample_next_token` and append the returned token id.
