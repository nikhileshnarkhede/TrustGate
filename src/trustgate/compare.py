"""Cross-model comparison on matched items (paper Tables 2-3, reliability grids).

    python -m trustgate compare --config configs/compare/laya_vs_qwen3.yaml

For every dataset, all methods are restricted to the item ids they share (the LLM runs use a seeded subsample
of the splits Laya saw in full). Each method's temperature is refit on the same shared calibration items,
and every confidence interval is a paired bootstrap over the same shared test items, so differences between
methods are like for like. Output: results/<group>/compare_<name>/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .auditor import plots
from .auditor.calibrate import fit_temperature
from .auditor.metrics import (apply_threshold, auroc_correct, aurc, bootstrap_indices, ci, ci_basic, ece,
                              ece_l2_debiased, ood_metrics, probs_from_logits, threshold_for_target,
                              threshold_risk_controlled)
from .config import load_yaml, resolve

SPLITS = ("calib", "test", "ood_test")


def load_experiment(results_root: Path, rel: str) -> dict:
    d = results_root / rel / "predictions"
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"{d} has no predictions")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    out = {"meta": meta, "name": rel}
    for s in SPLITS:
        p = d / f"{s}.npz"
        if p.exists():
            z = np.load(p)
            out[s] = {"ids": z["ids"], "y": z["y"], "logits": z["logits"].astype(np.float64)}
    return out


def latency_ms(exp: dict):
    """Single-query p50 if measured, else test-split seconds per item (sequential for LLM scores)."""
    lat = exp["meta"].get("latency_single") or {}
    if lat.get("p50_ms"):
        return float(lat["p50_ms"]), "p50"
    sp = exp["meta"].get("splits", {}).get("test") or {}
    if sp.get("n") and sp.get("seconds"):
        return 1000.0 * sp["seconds"] / sp["n"], "throughput"
    return None, None


def align(exps: dict) -> dict:
    """Restrict every method to the ids shared by all, in one common order. Checks labels agree."""
    out = {name: {"meta": e["meta"]} for name, e in exps.items()}
    for s in SPLITS:
        if not all(s in e for e in exps.values()):
            continue
        common = set.intersection(*(set(e[s]["ids"].tolist()) for e in exps.values()))
        order = [i for i in next(iter(exps.values()))[s]["ids"].tolist() if i in common]
        if not order:
            continue
        ref_y = None
        for name, e in exps.items():
            pos = {v: k for k, v in enumerate(e[s]["ids"].tolist())}
            idx = np.array([pos[i] for i in order])
            y = e[s]["y"][idx]
            if ref_y is None:
                ref_y = y
            elif not np.array_equal(y, ref_y):
                raise ValueError(f"{name}: labels differ from the other methods on split {s}")
            out[name][s] = {"ids": np.array(order), "y": y, "logits": e[s]["logits"][idx]}
    return out


def method_view(m: dict, audit: dict) -> dict:
    cal, test = m["calib"], m["test"]
    t_ship = float(m["meta"].get("shipped_temperature", 1.0) or 1.0)
    t_fit = fit_temperature(cal["logits"], cal["y"])
    v = {"T_shipped": t_ship, "T_refit": t_fit}
    for tag, t in (("shipped", t_ship), ("refit", t_fit)):
        for s in SPLITS:
            if s in m:
                p = probs_from_logits(m[s]["logits"], t)
                v[f"{s}_{tag}_conf"], v[f"{s}_{tag}_pred"] = p.max(1), p.argmax(1)
    v["y_test"], v["y_calib"] = test["y"], cal["y"]
    return v


def _row(v: dict, audit: dict) -> dict:
    y, bins = v["y_test"], audit["ece_bins"]
    cs, cr = v["test_shipped_pred"] == y, v["test_refit_pred"] == y
    ks, kr = v["test_shipped_conf"], v["test_refit_conf"]
    kc, cc = v["calib_refit_conf"], v["calib_refit_pred"] == v["y_calib"]
    row = {"accuracy": float(cr.mean()), "ece_shipped": ece(ks, cs, bins), "ece_refit": ece(kr, cr, bins),
           "ece_l2_debiased_shipped": ece_l2_debiased(ks, cs, bins),
           "ece_l2_debiased_refit": ece_l2_debiased(kr, cr, bins),
           "conf_minus_acc_shipped": float(ks.mean() - cs.mean()), "T_refit": v["T_refit"],
           "auroc": auroc_correct(kr, cr), "aurc": aurc(kr, cr)}
    for tg in audit["target_accuracy"]:
        pt = apply_threshold(kr, cr, threshold_for_target(kc, cc, tg)["tau"])
        rc = apply_threshold(kr, cr, threshold_risk_controlled(kc, cc, tg, audit.get("risk_delta", 0.05),
                                                               audit.get("threshold_grid", 50))["tau"])
        row[f"cov@{tg:g}_point"], row[f"acc@{tg:g}_point"] = pt["coverage"], pt["accuracy"]
        row[f"cov@{tg:g}_rc"], row[f"acc@{tg:g}_rc"] = rc["coverage"], rc["accuracy"]
    if "ood_test_refit_conf" in v:
        row["ood_auroc"] = ood_metrics(kr, v["ood_test_refit_conf"])["auroc"]
    return row


def run(config_path):
    C = load_yaml(config_path)
    audit, root = C["audit"], resolve(C.get("results_dir", "results"))
    out = root / C.get("group", "07_comparison") / f"compare_{C['name']}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows, deltas = [], []
    for ds, spec in C["datasets"].items():
        exps = {name: load_experiment(root, rel) for name, rel in spec["methods"].items()}
        aligned = align(exps)
        views = {name: method_view(m, audit) for name, m in aligned.items()}
        n_test = len(next(iter(views.values()))["y_test"])
        idx = bootstrap_indices(n_test, audit["bootstrap"], C.get("seed", 13))
        boot = {}
        for name, v in views.items():
            y, kr = v["y_test"], v["test_refit_conf"]
            cr = v["test_refit_pred"] == y
            b = {"accuracy": np.empty(len(idx)), "ece_refit": np.empty(len(idx)), "auroc": np.empty(len(idx))}
            for i, s in enumerate(idx):
                b["accuracy"][i] = cr[s].mean()
                b["ece_refit"][i] = ece(kr[s], cr[s], audit["ece_bins"])
                b["auroc"][i] = auroc_correct(kr[s], cr[s])
            boot[name] = b
            lat, lat_kind = latency_ms(exps[name])
            r = {"dataset": ds, "method": name, "n_calib": len(v["y_calib"]), "n_test": n_test, **_row(v, audit),
                 "latency_ms": lat, "latency_kind": lat_kind}
            for m in ("accuracy", "auroc"):
                r[f"{m}_ci"] = ci(b[m])
            r["ece_refit_ci"] = ci_basic(r["ece_refit"], b["ece_refit"])     # ECE is biased: basic interval
            rows.append(r)
        ref = next(iter(views))
        for name in list(views)[1:]:
            d = {"dataset": ds, "method": name, "vs": ref}
            for m in ("accuracy", "ece_refit", "auroc"):
                diff = boot[name][m] - boot[ref][m]
                point = [r for r in rows if r["dataset"] == ds and r["method"] == name][0][m] - \
                    [r for r in rows if r["dataset"] == ds and r["method"] == ref][0][m]
                d[f"d_{m}"] = point
                d[f"d_{m}_ci"] = ci_basic(point, diff) if m == "ece_refit" else ci(diff)
            deltas.append(d)
        panels = {}
        for name, v in views.items():
            cs = v["test_shipped_pred"] == v["y_test"]
            panels[f"{name}\nshipped"] = (v["test_shipped_conf"], cs, ece(v["test_shipped_conf"], cs, audit["ece_bins"]))
        plots.reliability(panels, out / "figures", name=f"fig_reliability_{ds}", n_bins=audit["ece_bins"])
        print(f"[compare] {ds}: {len(views)} methods on {n_test} shared test items", flush=True)
    df, dd = pd.DataFrame(rows), pd.DataFrame(deltas)
    df.drop(columns=[c for c in df if c.endswith("_ci")]).to_csv(out / "table_methods.csv", index=False)
    dd.drop(columns=[c for c in dd if c.endswith("_ci")]).to_csv(out / "table_deltas.csv", index=False)
    figs = [_fig_bars(df, out / "figures")]
    _report(C, df, dd, figs, out)
    print(f"[compare] -> {out}", flush=True)
    return df, dd


def _fig_bars(df, out):
    plt = plots.plt
    ds = list(dict.fromkeys(df["dataset"]))
    methods = list(dict.fromkeys(df["method"]))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    w = 0.8 / len(methods)
    for j, (col, title) in enumerate((("accuracy", "Accuracy"), ("ece_shipped", "ECE as shipped"),
                                      ("auroc", "AUROC(correct), refit"))):
        ax = axes[j]
        for i, m in enumerate(methods):
            sub = df[df["method"] == m].set_index("dataset").reindex(ds)
            ax.bar(np.arange(len(ds)) + (i - (len(methods) - 1) / 2) * w, sub[col], w,
                   color=plots.SERIES[i % len(plots.SERIES)], label=m)
        ax.set_xticks(range(len(ds)), ds, rotation=45, ha="right")
        ax.set(title=title)
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return plots._save(fig, out, "fig_compare_bars")


def _report(C, df, dd, figs, out):
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # noqa: E731
    fci = lambda v, c: f"{f(v)} [{f(c[0])}, {f(c[1])}]"  # noqa: E731
    def fl(v, kind):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        return f"{v:.0f} ({'p50' if kind == 'p50' else 'thr'})"
    L = [f"# Comparison: `{C['name']}`", "",
         "All methods evaluated on the item ids they share; temperatures refit on the same shared calibration items; "
         "95% CIs from a paired bootstrap over the shared test items (accuracy and AUROC: percentile; ECE: basic "
         "bootstrap, because ECE is biased upward). `ECE-L2 deb.` = debiased L2 calibration error (Kumar et al., 2019), "
         "equal-mass bins. `rc` = risk-controlled threshold (target met with probability >= 1 - delta). "
         "Latency: `p50` = measured single-query median; `thr` = test-split seconds per item (sequential for LLM "
         "scores, batched for Laya), so `thr` rows are indicative only. All on one RTX 4060 Laptop GPU (8 GB); "
         "Banking77 K=77 LLM rows are inflated by VRAM spill to system memory.", ""]
    for ds in dict.fromkeys(df["dataset"]):
        sub = df[df["dataset"] == ds]
        L += [f"## {ds} (n_test = {int(sub['n_test'].iloc[0])}, n_calib = {int(sub['n_calib'].iloc[0])})", "",
              "| method | accuracy | ECE shipped | conf - acc | T refit | ECE refit | ECE-L2 deb. refit | AUROC | "
              "cov@0.95 point | cov@0.95 rc | cov@0.9 rc | OOS AUROC | latency ms |", "|" + "---|" * 13]
        for r in sub.to_dict("records"):
            L.append(f"| {r['method']} | {fci(r['accuracy'], r['accuracy_ci'])} | {f(r['ece_shipped'])} | "
                     f"{r['conf_minus_acc_shipped']:+.3f} | {r['T_refit']:.2f} | {fci(r['ece_refit'], r['ece_refit_ci'])} | "
                     f"{f(r['ece_l2_debiased_refit'])} | "
                     f"{fci(r['auroc'], r['auroc_ci'])} | {f(r.get('cov@0.95_point'))} | {f(r.get('cov@0.95_rc'))} | "
                     f"{f(r.get('cov@0.9_rc'))} | {f(r.get('ood_auroc'))} | "
                     f"{fl(r['latency_ms'], r['latency_kind'])} |")
        sd = dd[dd["dataset"] == ds]
        if len(sd):
            L += ["", f"Paired differences vs `{sd['vs'].iloc[0]}` (method minus reference):", "",
                  "| method | d accuracy | d ECE refit | d AUROC |", "|---|---|---|---|"]
            L += [f"| {r['method']} | {fci(r['d_accuracy'], r['d_accuracy_ci'])} | "
                  f"{fci(r['d_ece_refit'], r['d_ece_refit_ci'])} | {fci(r['d_auroc'], r['d_auroc_ci'])} |"
                  for r in sd.to_dict("records")]
        L += ["", f"![reliability {ds}](figures/fig_reliability_{ds}.png)", ""]
    L += ["## Overview", ""] + [f"![{g}](figures/{g})" for g in figs]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
