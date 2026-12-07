# Reference implementation (pure Python, no dependencies).
import math

LOGITS = [2.0, 1.0, 0.1, -1.0, 0.5, 3.0]
TEMPERATURE, TOP_K, TOP_P = 1.0, 4, 0.9


def softmax(logits, t):
    z = [x / t for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def top_k_filter(p, k):
    kth = sorted(p, reverse=True)[k - 1]
    out = [x if x >= kth else 0.0 for x in p]
    s = sum(out)
    return [x / s for x in out]


def top_p_filter(p, top_p):
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))  # stable, descending
    cum, cutoff = 0.0, len(p)
    for rank, i in enumerate(order):
        cum += p[i]
        if cum >= top_p:
            cutoff = rank + 1
            break
    keep = set(order[:cutoff])
    out = [p[i] if i in keep else 0.0 for i in range(len(p))]
    s = sum(out)
    return [x / s for x in out]


probs = top_p_filter(top_k_filter(softmax(LOGITS, TEMPERATURE), TOP_K), TOP_P)
print(" ".join(f"{x:.6f}" for x in probs))
