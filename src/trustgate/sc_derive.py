"""Self-consistency derived from exact option scores (no GPU).

For a local model whose answer is a single option token, temperature-1 self-consistency draws n answers from
the same next-token distribution that the `scores` experiment records exactly. We therefore draw n answers
per item from the saved probabilities (seeded) and turn the votes into a probability vector with the same
rule as sampled self-consistency (llm_common.sc_probs). This is the n-sample limit of sampling from the
scored prompt; it reports how confidence quality changes with n.

    python -m trustgate derive-sc --config configs/llm/clinc150_qwen3.yaml --samples 3 5 10
    python -m trustgate derive-sc --config configs/llm/banking77_qwen3.yaml \
        --experiments banking77__qwen3_8b banking77__qwen3_8b__k77_scores --samples 3 5 10

Each result is a normal experiment folder (<source>__sc<n>) with audit, figures and REPORT.md.
"""
import copy
import json

import numpy as np

from .config import group_dir, load_config
from .data import SPLITS
from .pipeline import STAGES, _dump
from .tiers.llm_common import sc_probs


def derive(cfg: dict, source: str, n: int) -> str:
    root = group_dir(cfg)
    src = root / source / "predictions"
    if not (src / "meta.json").exists():
        raise FileNotFoundError(f"{src} has no predictions; run the scores experiment first")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    if meta["model"].get("elicitation", "scores") != "scores":
        raise ValueError(f"{source} is not a scores experiment")
    name = f"{source}__sc{n}"
    dst = root / name / "predictions"
    dst.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 13))
    for i, split in enumerate(SPLITS):
        p = src / f"{split}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        logits = z["logits"].astype(np.float64)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        rng = np.random.default_rng([seed, i, n])
        k = probs.shape[1]
        out = np.log(np.stack([sc_probs(list(rng.choice(k, size=n, p=row)), k) for row in probs]))
        np.savez_compressed(dst / f"{split}.npz", ids=z["ids"], y=z["y"], logits=out.astype(np.float32),
                            act_prob=np.full(len(z["y"]), np.nan, np.float32))
    meta = copy.deepcopy(meta)
    meta.update(experiment=name, derived_from=source, parity_max_abs_diff=None, latency_single={})
    meta["model"] = dict(meta["model"], elicitation="self_consistency_derived", sc_samples=n)
    meta.pop("tier_stats", None)
    _dump(meta, dst / "meta.json")
    dcfg = copy.deepcopy(cfg)
    dcfg["experiment"] = name
    for s in ("audit", "plots", "report"):
        STAGES[s](dcfg)
    return name


def run(config_path, experiments=None, samples=(3, 5, 10)):
    cfg = load_config(config_path)
    made = []
    for source in experiments or [cfg["experiment"]]:
        for n in samples:
            print(f"[derive-sc] {source} n={n}", flush=True)
            made.append(derive(cfg, source, int(n)))
    return made
