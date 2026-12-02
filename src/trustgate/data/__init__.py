"""Dataset preparation. Every dataset writes the same frozen split files:

    data/splits/<name>_<task>/{calib,test,ood_test,train_probe}.jsonl

Each line: {"id", "text", "label", "y"}; y is the label index, or -1 for out-of-scope.
"""
import json

import yaml

from ..config import load_question, splits_dir

SPLITS = ("calib", "test", "ood_test", "train_probe")


def prepare(cfg: dict) -> dict:
    """question_file: auto means the builder generates the options (e.g. a sampled label subset)
    and they are written to <splits dir>/question.yaml."""
    name = cfg["dataset"]["name"]
    auto = cfg["dataset"].get("question_file") == "auto"
    labels = None if auto else load_question(cfg)["labels"]
    if name == "clinc150":
        from .clinc150 import build
    elif name == "synthetic":
        from .synthetic import build
    elif name == "banking77":
        from .banking77 import build
    elif name == "massive":
        from .massive import build
    else:
        raise ValueError(f"unknown dataset {name!r}")
    res = build(cfg, labels)
    splits, info = res[0], res[1]
    out = splits_dir(cfg)
    if auto:
        if len(res) < 3:
            raise ValueError(f"dataset {name!r} does not generate its own question; set question_file")
        with open(out / "question.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(res[2], f, sort_keys=False, allow_unicode=True)
    for split, recs in splits.items():
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info["counts"] = {k: len(v) for k, v in splits.items()}
    with open(out / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def load_split(cfg: dict, split: str) -> list:
    path = splits_dir(cfg) / f"{split}.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
