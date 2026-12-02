"""Tiny synthetic dataset for the offline smoke test. Not for results."""
import numpy as np


def build(cfg: dict, labels: list):
    rng = np.random.default_rng(cfg.get("seed", 13))
    sizes = cfg["dataset"].get("sizes", {})
    k = len(labels)

    def make(split, n, ood=False):
        out = []
        for i in range(n):
            y = -1 if ood else int(rng.integers(k))
            lab = "oos" if ood else labels[y]
            out.append({"id": f"{split}-{i:05d}", "text": f"synthetic {lab} request {i}",
                        "intent": lab, "label": lab, "y": y})
        return out

    splits = {
        "calib": make("calib", sizes.get("calib", 600)),
        "test": make("test", sizes.get("test", 900)),
        "ood_test": make("oos", sizes.get("ood_test", 300), ood=True),
    }
    n_probe = int(cfg["dataset"].get("train_probe_n", 0))
    if n_probe > 0:
        splits["train_probe"] = make("train", min(n_probe, sizes.get("train", 1500)))
    return splits, {"dataset": "synthetic", "labels": labels}
