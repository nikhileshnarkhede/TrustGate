"""Banking77 (Casanueva et al., 2020), CC BY 4.0, from the PolyAI release files placed in
data/raw/banking77/{train.csv, test.csv, categories.json}.

Cardinality task: keep K of the 77 intents (seeded), so accuracy and calibration can be measured
as a function of the number of options. Banking77 has no dev split, so:
  calib       <- train items of the K intents (shuffled, capped at calib_n)
  train_probe <- further train items of the K intents (disjoint from calib; membership probe)
  test        <- test items of the K intents
  ood_test    <- test items of the other 77 - K intents (a natural out-of-scope set; empty when K = 77)
The question (options = the K intent names) is generated here and written next to the splits.
"""
import csv
import hashlib
import json

import numpy as np

from ..config import resolve

FILES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}
SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"


def _check(raw):
    for name, sha in FILES.items():
        p = raw / name
        if not p.exists():
            raise FileNotFoundError(f"{p} missing. Download {SOURCE}{name} into {raw}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"{p}: sha256 {got} does not match the pinned release {sha}. Re-download it.")


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["text"], r["category"]) for r in csv.DictReader(f)]


def build(cfg: dict, labels=None):
    ds = cfg["dataset"]
    raw = resolve(cfg["data_dir"]) / "raw" / "banking77"
    _check(raw)
    cats = json.loads((raw / "categories.json").read_text(encoding="utf-8"))
    k = int(ds.get("n_labels", len(cats)))
    rng = np.random.default_rng(int(ds.get("label_seed", 0)))
    pick = set(rng.choice(cats, size=k, replace=False)) if k < len(cats) else set(cats)
    labels = [c for c in cats if c in pick]                      # keep the release order
    y_of = {c: i for i, c in enumerate(labels)}

    def rec(prefix, i, text, cat):
        return {"id": f"{prefix}-{i:05d}", "text": text, "label": cat, "y": y_of.get(cat, -1)}

    train = [(t, c) for t, c in _read(raw / "train.csv") if c in pick]
    order = np.random.default_rng(cfg.get("seed", 13)).permutation(len(train))
    n_cal = min(int(ds.get("calib_n", 3000)), len(train) // 2)
    n_probe = min(int(ds.get("train_probe_n", 1000)), len(train) - n_cal)
    test_all = _read(raw / "test.csv")
    ood = [(t, c) for t, c in test_all if c not in pick]
    if len(ood) > 1000:
        ood = [ood[i] for i in np.sort(np.random.default_rng(cfg.get("seed", 13) + 1).choice(len(ood), 1000, replace=False))]
    splits = {
        "calib": [rec("cal", j, *train[i]) for j, i in enumerate(order[:n_cal])],
        "test": [rec("test", i, t, c) for i, (t, c) in enumerate((t, c) for t, c in test_all if c in pick)],
    }
    if ood:
        splits["ood_test"] = [rec("oos", i, t, c) for i, (t, c) in enumerate(ood)]
    if n_probe > 0:
        splits["train_probe"] = [rec("train", j, *train[i]) for j, i in enumerate(order[n_cal:n_cal + n_probe])]
    question = {"instructions": ds.get("instructions", "Which banking customer-support intent does this message express?"),
                "options": {c: "" for c in labels}}
    info = {"dataset": "banking77", "source": SOURCE, "sha256": FILES, "labels": labels, "n_labels": k,
            "label_seed": int(ds.get("label_seed", 0)), "license": "CC BY 4.0"}
    return splits, info, question
