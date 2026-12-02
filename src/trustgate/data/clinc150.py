"""CLINC150 (Larson et al., 2019) from the original repo, CC BY 3.0.

Domain task: the 150 intents map to 10 domains (domains.json). Splits:
  calib       <- val       (3,000 in-scope)
  test        <- test      (4,500 in-scope)
  ood_test    <- oos_test  (1,000 out-of-scope)
  train_probe <- train     (random sample, membership probe only; never used for fitting)
"""
import hashlib
import json
import time

import numpy as np
import requests

from ..config import resolve

BASE = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/"
FILES = {
    "data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    "domains.json": "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
}


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get(url, tries=4) -> bytes:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def download(raw_dir) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = raw_dir / name
        if not path.exists():
            path.write_bytes(_get(BASE + name))
        got = _sha256(path)
        if got != sha:
            raise RuntimeError(f"{name}: sha256 {got} does not match pinned {sha}. Delete it and retry.")
    return {name: sha for name, sha in FILES.items()}


def build(cfg: dict, labels: list):
    raw_dir = resolve(cfg["data_dir"]) / "raw" / "clinc150"
    hashes = download(raw_dir)
    data = json.loads((raw_dir / "data_full.json").read_text(encoding="utf-8"))
    domains = json.loads((raw_dir / "domains.json").read_text(encoding="utf-8"))
    if set(domains) != set(labels):
        raise ValueError(f"question labels {sorted(labels)} do not match CLINC domains {sorted(domains)}")
    intent2dom = {intent: dom for dom, intents in domains.items() for intent in intents}
    y_of = {lab: i for i, lab in enumerate(labels)}

    def records(split, rows, prefix):
        out = []
        for i, (text, intent) in enumerate(rows):
            dom = intent2dom.get(intent, "oos")
            out.append({"id": f"{prefix}-{i:05d}", "text": text, "intent": intent,
                        "label": dom, "y": y_of.get(dom, -1)})
        return out

    splits = {
        "calib": records("val", data["val"], "val"),
        "test": records("test", data["test"], "test"),
        "ood_test": records("oos_test", data["oos_test"], "oos"),
    }
    n_probe = int(cfg["dataset"].get("train_probe_n", 0))
    if n_probe > 0:
        train = records("train", data["train"], "train")
        rng = np.random.default_rng(cfg.get("seed", 13))
        idx = np.sort(rng.choice(len(train), size=min(n_probe, len(train)), replace=False))
        splits["train_probe"] = [train[i] for i in idx]
    info = {"dataset": "clinc150", "source": BASE, "sha256": hashes, "labels": labels,
            "license": "CC BY 3.0"}
    return splits, info
