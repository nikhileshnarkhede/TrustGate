"""Option-position bias from a sweep whose variants differ only in option order.

    python -m trustgate positions --config configs/sweeps/clinc150_order.yaml

Uses the saved test logits (no model run). Variants with overrides other than question_order_seed are
ignored. Outputs results/<group>/_positions_<sweep name>/: REPORT.md, CSVs, figures.

Measures
- predicted share by displayed position vs the gold share at that position (bias = difference);
  chi-square test of the pooled counts against the gold counts
- per-class recall by displayed position; Spearman correlation of position with class-centred recall
- order-induced SD of each class's recall vs the binomial SD expected from sampling alone
- prediction consistency: share of test items whose predicted label is identical under every order,
  and mean pairwise agreement between orders
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chisquare, spearmanr

from .auditor import plots
from .config import group_dir, load_config, load_yaml


def _experiments(sw, base):
    out = []
    for name, over in sw["variants"].items():
        if over and set(over) - {"question_order_seed"}:
            continue
        exp = base["experiment"] if not over else f"{base['experiment']}__{name}"
        out.append((name, exp))
    return out


def run(sweep_path):
    sw = load_yaml(sweep_path)
    base = load_config(sw["base"])
    root = group_dir(base)
    runs = []
    for name, exp in _experiments(sw, base):
        d = root / exp / "predictions"
        if not (d / "meta.json").exists():
            print(f"[positions] skip {name}: no predictions (run the sweep first)")
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        z = np.load(d / "test.npz")
        runs.append({"name": name, "labels": meta["labels"], "order": meta.get("option_order", meta["labels"]),
                     "ids": z["ids"], "y": z["y"], "pred": z["logits"].argmax(1)})
    if len(runs) < 2:
        raise RuntimeError("need at least two option orders with predictions")
    labels, k = runs[0]["labels"], len(runs[0]["labels"])
    for r in runs[1:]:
        if r["labels"] != labels or not np.array_equal(r["ids"], runs[0]["ids"]):
            raise RuntimeError(f"{r['name']}: labels or test ids differ; not an order-only sweep")
    y, n = runs[0]["y"], len(runs[0]["y"])

    share_rows, recall_rows = [], []
    pred_counts, gold_counts = np.zeros(k), np.zeros(k)
    for r in runs:
        pos = {lab: i for i, lab in enumerate(r["order"])}
        to_pos = np.array([pos[lab] for lab in labels])          # canonical label index -> shown position
        pp, gp = to_pos[r["pred"]], to_pos[y]
        pc, gc = np.bincount(pp, minlength=k), np.bincount(gp, minlength=k)
        pred_counts += pc
        gold_counts += gc
        for p in range(k):
            share_rows.append({"order": r["name"], "position": p + 1, "label": r["order"][p],
                               "pred_share": pc[p] / n, "gold_share": gc[p] / n})
        for c, lab in enumerate(labels):
            m = y == c
            recall_rows.append({"order": r["name"], "label": lab, "position": int(to_pos[c]) + 1,
                                "recall": float((r["pred"][m] == c).mean()), "n": int(m.sum())})
    shares, recalls = pd.DataFrame(share_rows), pd.DataFrame(recall_rows)
    shares["bias"] = shares["pred_share"] - shares["gold_share"]
    recalls["recall_centred"] = recalls["recall"] - recalls.groupby("label")["recall"].transform("mean")
    rho, rho_p = spearmanr(recalls["position"], recalls["recall_centred"])
    chi, chi_p = chisquare(pred_counts, gold_counts * pred_counts.sum() / gold_counts.sum())

    per_class = recalls.groupby("label").agg(recall_mean=("recall", "mean"), recall_min=("recall", "min"),
                                             recall_max=("recall", "max"), recall_sd=("recall", "std"),
                                             n=("n", "first")).reindex(labels)
    per_class["binomial_sd"] = np.sqrt(per_class["recall_mean"] * (1 - per_class["recall_mean"]) / per_class["n"])
    per_class["sd_ratio"] = per_class["recall_sd"] / per_class["binomial_sd"]

    P = np.stack([r["pred"] for r in runs])
    all_same = float((P == P[0]).all(0).mean())
    pairwise = float(np.mean([(P[a] == P[b]).mean() for a, b in combinations(range(len(runs)), 2)]))
    acc = [float((r["pred"] == y).mean()) for r in runs]
    by_pos = shares.groupby("position").agg(pred_share=("pred_share", "mean"), pred_min=("pred_share", "min"),
                                            pred_max=("pred_share", "max"), gold_share=("gold_share", "mean"),
                                            bias=("bias", "mean")).reset_index()

    out = root / f"_positions_{sw['name']}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    shares.to_csv(out / "share_by_order_position.csv", index=False)
    recalls.to_csv(out / "recall_by_order_class.csv", index=False)
    per_class.to_csv(out / "per_class_order_variation.csv")
    by_pos.to_csv(out / "share_by_position.csv", index=False)
    summary = {"n_orders": len(runs), "n_test": n, "accuracy_mean": float(np.mean(acc)),
               "accuracy_min": float(np.min(acc)), "accuracy_max": float(np.max(acc)),
               "accuracy_sd": float(np.std(acc, ddof=1)), "all_orders_agree": all_same,
               "pairwise_agreement": pairwise, "chi2": float(chi), "chi2_p": float(chi_p),
               "spearman_position_recall": float(rho), "spearman_p": float(rho_p),
               "median_sd_ratio": float(per_class["sd_ratio"].median())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figs = [_fig_share(by_pos, k, out / "figures"), _fig_recall(recalls, rho, out / "figures"),
            _fig_heat(recalls, labels, [r["name"] for r in runs], out / "figures")]
    _report(sw, summary, by_pos, per_class, acc, [r["name"] for r in runs], figs, out)
    print(f"[positions] {len(runs)} orders | agree-all {all_same:.3f} | chi2 p={chi_p:.2e} | "
          f"rho={rho:.3f} (p={rho_p:.2e}) -> {out}")
    return summary


def _fig_share(by_pos, k, out):
    plt = plots.plt
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = by_pos["position"]
    err = [by_pos["pred_share"] - by_pos["pred_min"], by_pos["pred_max"] - by_pos["pred_share"]]
    ax.bar(x, by_pos["pred_share"], color=plots.C["blue"], yerr=err, capsize=3, label="predicted share (range over orders)")
    ax.plot(x, by_pos["gold_share"], "o--", color=plots.C["red"], ms=4, lw=1, label="gold share")
    ax.set(xlabel="Displayed option position", ylabel="Share of test predictions", xticks=list(x))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return plots._save(fig, out, "fig_position_share")


def _fig_recall(recalls, rho, out):
    plt = plots.plt
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(recalls))
    ax.scatter(recalls["position"] + jitter, recalls["recall_centred"], s=10, alpha=0.5, color=plots.C["blue"])
    m = recalls.groupby("position")["recall_centred"].mean()
    ax.plot(m.index, m.values, "-o", color=plots.C["red"], ms=4, lw=1.4, label=f"mean (Spearman rho={rho:.2f})")
    ax.axhline(0, color=plots.C["grey"], lw=1, ls="--")
    ax.set(xlabel="Displayed position of the true class", ylabel="Class recall minus class mean",
           xticks=sorted(recalls["position"].unique()))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return plots._save(fig, out, "fig_position_recall")


def _fig_heat(recalls, labels, orders, out):
    plt = plots.plt
    piv = recalls.pivot(index="label", columns="order", values="recall").reindex(index=labels, columns=orders)
    pos = recalls.pivot(index="label", columns="order", values="position").reindex(index=labels, columns=orders)
    fig, ax = plt.subplots(figsize=(1.2 + 0.62 * len(orders), 0.9 + 0.36 * len(labels)))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(orders)), orders, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(orders)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}\n#{int(pos.values[i, j])}", ha="center", va="center", fontsize=5,
                    color="white" if v > 0.5 else "black")
    ax.grid(False)
    ax.set(title="Class recall per option order (#n = displayed position)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    return plots._save(fig, out, "fig_position_heatmap")


def _report(sw, S, by_pos, per_class, acc, orders, figs, out):
    f = lambda v: f"{v:.3f}"  # noqa: E731
    L = [f"# Option-position bias: `{sw['name']}`", "",
         f"{S['n_orders']} option orders of the same question, {S['n_test']} test items each.", "",
         "## Headline", "",
         f"- Accuracy across orders: mean {f(S['accuracy_mean'])}, range {f(S['accuracy_min'])} to "
         f"{f(S['accuracy_max'])}, SD {f(S['accuracy_sd'])}.",
         f"- Items predicted identically under every order: **{f(S['all_orders_agree'])}**; "
         f"mean pairwise agreement between two orders: {f(S['pairwise_agreement'])}.",
         f"- Predicted share by position vs gold share: chi-square {S['chi2']:.1f}, p = {S['chi2_p']:.2e}.",
         f"- Position vs class-centred recall: Spearman rho = {f(S['spearman_position_recall'])}, "
         f"p = {S['spearman_p']:.2e} (negative = options shown later are recalled less).",
         f"- Median ratio of order-induced recall SD to binomial sampling SD: **{S['median_sd_ratio']:.1f}x** "
         f"(1x = order makes no difference beyond sampling noise).", "",
         "## Share of predictions by displayed position", "",
         "| position | predicted share (mean) | min | max | gold share | bias |", "|---|---|---|---|---|---|"]
    L += [f"| {int(r.position)} | {f(r.pred_share)} | {f(r.pred_min)} | {f(r.pred_max)} | {f(r.gold_share)} | "
          f"{r.bias:+.3f} |" for r in by_pos.itertuples()]
    L += ["", "## Per-class recall across orders", "",
          "| class | mean | min | max | SD over orders | binomial SD | ratio |", "|---|---|---|---|---|---|---|"]
    L += [f"| {lab} | {f(r.recall_mean)} | {f(r.recall_min)} | {f(r.recall_max)} | {f(r.recall_sd)} | "
          f"{f(r.binomial_sd)} | {r.sd_ratio:.1f} |" for lab, r in per_class.iterrows()]
    L += ["", "## Accuracy per order", "", "| order | accuracy |", "|---|---|"]
    L += [f"| {o} | {f(a)} |" for o, a in zip(orders, acc)]
    L += ["", "## Figures", ""] + [f"![{g}](figures/{g})\n" for g in figs]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
