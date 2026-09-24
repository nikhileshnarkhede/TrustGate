"""Mock tier for the offline smoke test: an over-confident classifier with known accuracy."""
import platform
import time

import numpy as np


class MockTier:
    def __init__(self, n_labels, seed=13, accuracy=0.85, overconfidence=2.5):
        self.k, self.acc, self.scale = n_labels, accuracy, overconfidence
        self.rng = np.random.default_rng(seed)

    def predict(self, texts, question, y=None):
        n, k = len(texts), self.k
        y = np.asarray(y if y is not None else -np.ones(n, int))
        t0 = time.perf_counter()
        z = self.rng.normal(0, 1, (n, k))
        hit = self.rng.random(n) < self.acc
        for i in range(n):
            if y[i] >= 0:
                if hit[i]:
                    z[i, y[i]] += self.rng.uniform(1.5, 4.0)
                else:                               # errors: a weaker wrong peak
                    z[i, (y[i] + 1 + self.rng.integers(k - 1)) % k] += self.rng.uniform(0.5, 2.5)
            else:                                   # out-of-scope: weaker, random peak
                z[i, self.rng.integers(k)] += self.rng.uniform(0.0, 2.0)
        z *= self.scale
        return {"logits": z.astype(np.float32), "act_prob": np.full(n, 0.99, np.float32),
                "seconds": time.perf_counter() - t0}

    def shipped_temperature(self, k):
        return 1.0

    def option_tokens(self, question):
        return {}

    def parity_check(self, texts, question, logits):
        return 0.0

    def latency_probe(self, texts, question, n=50):
        return {"n": 0, "p50_ms": float("nan"), "p95_ms": float("nan")}

    def describe(self):
        return {"backend": "mock", "accuracy": self.acc, "overconfidence": self.scale,
                "python": platform.python_version()}
