# Weight Quantization Basics

NumPy-only building blocks for weight quantization: symmetric absmax (per-tensor and per-channel), group-wise int4, int4 packing/unpacking, and error metrics.

```python
import numpy as np
from quantization import quantize_absmax, dequantize, quantization_error

w = np.random.default_rng(0).normal(size=(8, 64))
q, scale = quantize_absmax(w, bits=8, axis=1)   # per-output-channel scales
print(quantization_error(w, dequantize(q, scale)))
```

Run `pytest tests.py`.
