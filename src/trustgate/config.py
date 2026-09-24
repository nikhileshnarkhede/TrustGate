"""Config loading and project paths. Every relative path resolves against the project root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_yaml(path) -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path) -> dict:
    cfg = load_yaml(path)
    cfg["_path"] = str(resolve(path))
    cfg.setdefault("results_dir", "results")
    cfg.setdefault("data_dir", "data")
    return cfg


def load_question(cfg: dict) -> dict:
    """Return the Laya `choice` question plus the ordered label list."""
    qf = cfg["dataset"]["question_file"]
    q = load_yaml(splits_dir(cfg) / "question.yaml" if qf == "auto" else qf)
    options = q["options"]
    return {
        "question": {"type": "choice", "instructions": q["instructions"], "criteria": options},
        "labels": list(options.keys()),
    }


def group_dir(cfg: dict) -> Path:
    """results/<group>/ : one folder per study (set `group:` in the config); results/ itself if no group."""
    d = resolve(cfg["results_dir"]) / (cfg.get("group") or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def exp_dir(cfg: dict) -> Path:
    d = group_dir(cfg) / cfg["experiment"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def sub_dir(cfg: dict, name: str) -> Path:
    d = exp_dir(cfg) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def splits_dir(cfg: dict) -> Path:
    ds = cfg["dataset"]
    d = resolve(cfg["data_dir"]) / "splits" / f"{ds['name']}_{ds['task']}"
    d.mkdir(parents=True, exist_ok=True)
    return d
