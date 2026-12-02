"""MASSIVE 1.0 (FitzGerald et al., 2022), CC BY 4.0, from data/raw/massive/1.0/data/<locale>.jsonl.

Scenario task (18 classes) for one locale:
  calib       <- dev partition
  test        <- test partition
  train_probe <- random sample of the train partition (membership probe)
The options (English scenario names + short English descriptions) come from the question file and are
identical for every locale, so only the utterance language changes.
"""
import hashlib
import json

import numpy as np

from ..config import resolve

SOURCE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"


def build(cfg: dict, labels: list):
    ds = cfg["dataset"]
    loc = ds["locale"]
    path = resolve(cfg["data_dir"]) / "raw" / "massive" / "1.0" / "data" / f"{loc}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Download and extract {SOURCE} into data/raw/massive")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    found = {r["scenario"] for r in rows}
    if found != set(labels):
        raise ValueError(f"question labels {sorted(labels)} do not match MASSIVE scenarios {sorted(found)}")
    y_of = {lab: i for i, lab in enumerate(labels)}

    def part(name, prefix):
        return [{"id": f"{prefix}-{r['id']}", "text": r["utt"], "intent": r["intent"], "label": r["scenario"],
                 "y": y_of[r["scenario"]]} for r in rows if r["partition"] == name]

    splits = {"calib": part("dev", "dev"), "test": part("test", "test")}
    n_probe = int(ds.get("train_probe_n", 0))
    if n_probe > 0:
        train = part("train", "train")
        idx = np.sort(np.random.default_rng(cfg.get("seed", 13)).choice(len(train), min(n_probe, len(train)), replace=False))
        splits["train_probe"] = [train[i] for i in idx]
    info = {"dataset": "massive", "locale": loc, "source": SOURCE, "labels": labels, "license": "CC BY 4.0",
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return splits, info
