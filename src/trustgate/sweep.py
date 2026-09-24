"""Sensitivity sweeps: run one base experiment under several overrides and compare.

    python -m trustgate sweep --config configs/sweeps/clinc150_prompt.yaml

Each variant is a normal experiment folder (results/<group>/<base>__<variant>/). A variant with no overrides
is the base experiment itself. Predictions are reused if present (--force to recompute).
The comparison lands in results/<group>/_sweep_<name>/: summary.csv, per_class_accuracy.csv, figures, REPORT.md.
"""
import copy
import json

import numpy as np
import pandas as pd

from .auditor import plots
from .config import group_dir, load_config, load_yaml, splits_dir
from .pipeline import STAGES


def _merge(a: dict, b: dict) -> dict:
    for k, v in (b or {}).items():
        a[k] = _merge(a.get(k) or {}, v) if isinstance(v, dict) else v
    return a


def _op(R, method, target=0.95):
    return next((r for r in R["operating_points"]["refit"]
                 if r.get("method", "point") == method and abs(r["target"] - target) < 1e-9), {})


def run(sweep_path, force=False):
    sw = load_yaml(sweep_path)
    base = load_config(sw["base"])
    rows, per_class = [], {}
    for name, over in sw["variants"].items():
        cfg = copy.deepcopy(base)
        if over:
            cfg = _merge(_merge(cfg, copy.deepcopy(sw.get("common", {}))), copy.deepcopy(over))
            cfg["experiment"] = f"{base['experiment']}__{name}"
        if not (splits_dir(cfg) / "test.jsonl").exists():
            STAGES["prepare"](cfg)
        have = (group_dir(cfg) / cfg["experiment"] / "predictions" / "meta.json").exists()
        stages = ["audit", "plots", "report"] if have and not force else ["predict", "audit", "plots", "report"]
        print(f"[sweep] {name} -> {cfg['experiment']} ({' '.join(stages)})", flush=True)
        for s in stages:
            STAGES[s](cfg)
        d = group_dir(cfg) / cfg["experiment"]
        R = json.loads((d / "metrics" / "metrics.json").read_text(encoding="utf-8"))
        M = json.loads((d / "predictions" / "meta.json").read_text(encoding="utf-8"))
        C, ot = R["calibration"], M.get("option_tokens") or {}
        pt, rc = _op(R, "point"), _op(R, "risk_controlled")
        rows.append({
            "variant": name, "experiment": cfg["experiment"],
            "accuracy": C["refit"]["accuracy"]["value"],
            "mean_conf_shipped": C["shipped"]["mean_confidence"]["value"],
            "conf_minus_acc_shipped": C["shipped"]["overconfidence"]["value"],
            "ece_shipped": C["shipped"]["ece"]["value"], "ece_refit": C["refit"]["ece"]["value"],
            "T_refit": R["temperatures"]["refit"], "auroc_maxprob": R["selective"]["refit"]["max_prob"]["auroc"],
            "aurc_maxprob": R["selective"]["refit"]["max_prob"]["aurc"],
            "ood_auroc": (R["ood"].get("refit", {}).get("max_prob") or {}).get("auroc"),
            "cov95_point": pt.get("test_coverage"), "acc95_point": pt.get("test_accuracy"),
            "cov95_rc": rc.get("test_coverage"), "acc95_rc": rc.get("test_accuracy"),
            "options_truncated": ot.get("truncated"), "tokens_per_option_cap": ot.get("tokens_per_option_cap"),
        })
        per_class[name] = {r["label"]: r["accuracy"] for r in R["per_class"]}

    out = group_dir(base) / f"_sweep_{sw['name']}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    pc = pd.DataFrame(per_class).T
    df.to_csv(out / "summary.csv", index=False)
    pc.to_csv(out / "per_class_accuracy.csv")
    small = pc.shape[1] <= 20 and not pc.isna().any().any()   # per-class views only for shared, small label sets
    figs = [_fig_summary(df, out / "figures")] + ([_fig_per_class(pc, out / "figures")] if small else [])
    _report(sw, df, pc, figs, out)
    print(f"[sweep] {len(df)} variants -> {out}", flush=True)
    return df


def _fig_summary(df, out):
    plt = plots.plt
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    axes[0].bar(x, df["accuracy"], color=plots.C["blue"])
    axes[0].set(title="Accuracy", ylim=(0, 1))
    axes[1].bar(x - 0.2, df["ece_shipped"], 0.4, color=plots.C["red"], label="shipped")
    axes[1].bar(x + 0.2, df["ece_refit"], 0.4, color=plots.C["green"], label="refit")
    axes[1].set(title="ECE (lower is better)")
    axes[1].legend(frameon=False)
    axes[2].bar(x, df["T_refit"], color=plots.C["purple"])
    axes[2].axhline(1.0, color=plots.C["grey"], ls="--", lw=1)
    axes[2].set(title="Refit temperature (<1 = was under-confident)")
    for ax in axes:
        ax.set_xticks(x, df["variant"], rotation=45, ha="right")
    fig.tight_layout()
    return plots._save(fig, out, "fig_sweep_summary")


def _fig_per_class(pc, out):
    plt = plots.plt
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * pc.shape[1], 0.9 + 0.45 * pc.shape[0]))
    im = ax.imshow(pc.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pc.shape[1]), pc.columns, rotation=45, ha="right")
    ax.set_yticks(range(pc.shape[0]), pc.index)
    for i in range(pc.shape[0]):
        for j in range(pc.shape[1]):
            v = pc.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.5 else "black")
    ax.grid(False)
    ax.set(title="Per-class accuracy by variant")
    fig.colorbar(im, ax=ax, fraction=0.03)
    return plots._save(fig, out, "fig_sweep_per_class")


def _report(sw, df, pc, figs, out):
    def rng(col):
        v = df[col].dropna()
        return f"{v.min():.3f} to {v.max():.3f} (sd {v.std(ddof=0):.3f})" if len(v) else "n/a"

    under = int((df["conf_minus_acc_shipped"] < 0).sum())
    cols = ["variant", "accuracy", "conf_minus_acc_shipped", "ece_shipped", "ece_refit", "T_refit",
            "auroc_maxprob", "ood_auroc", "cov95_point", "acc95_point", "cov95_rc", "acc95_rc", "tokens_per_option_cap"]
    fmt = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else (  # noqa: E731
        f"{v:.3f}" if isinstance(v, float) else str(v))
    L = [f"# Sweep report: `{sw['name']}`", "", f"Base config: `{sw['base']}`. {len(df)} variants.", "",
         "## Spread across variants", "",
         f"- Accuracy: {rng('accuracy')}",
         f"- ECE shipped: {rng('ece_shipped')}",
         f"- ECE refit: {rng('ece_refit')}",
         f"- Refit temperature: {rng('T_refit')}",
         f"- AUROC(correct), max_prob: {rng('auroc_maxprob')}",
         f"- Under-confident as shipped (mean confidence < accuracy) in **{under} of {len(df)}** variants.",
         f"- Coverage at 95% accuracy: point {rng('cov95_point')}; risk-controlled {rng('cov95_rc')}.", "",
         "## Per variant", "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in df.to_dict("records")]
    if pc.shape[1] <= 20 and not pc.isna().any().any():
        L += ["", "## Per-class accuracy", "", "| variant | " + " | ".join(pc.columns) + " |",
              "|" + "---|" * (len(pc.columns) + 1)]
        L += [f"| {idx} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for idx, row in pc.iterrows()]
    L += ["", "## Figures", ""] + [f"![{f}](figures/{f})\n" for f in figs]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
