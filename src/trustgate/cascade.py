"""Two-brain cascade on matched items: fast model first, LLM for what it defers, human for the rest (RQ3).

    python -m trustgate cascade --config configs/compare/laya_vs_qwen3.yaml

For each dataset with a `cascade: [tier1, tier2]` entry, both methods are aligned on shared ids and their
temperatures refit on the shared calibration items. Policies compared on the shared test items:
  tier1 only   automate when tier1 confidence >= tau1, else human
  tier2 only   automate when tier2 confidence >= tau2, else human
  cascade      tier1 if conf1 >= tau1; else tier2 if conf2 >= tau2; else human
Thresholds come from the calibration items for a target accuracy: `point` (empirical) or `risk_controlled`
(Clopper-Pearson, Bonferroni over the grid and over the two tiers, so the target holds with prob >= 1 - delta).
Latency per ticket: tier1 = t1; tier2 = t2; cascade = t1 + (share deferred by tier1) * t2.
Output: results/<group>/cascade_<name>/.
"""
import numpy as np
import pandas as pd

from .auditor import plots
from .auditor.metrics import threshold_for_target, threshold_risk_controlled
from .compare import align, latency_ms, load_experiment, method_view
from .config import load_yaml, resolve


def _tau(conf, correct, target, method, audit, delta_share=1.0):
    if len(conf) == 0:
        return float("inf")
    if method == "point":
        return threshold_for_target(conf, correct, target)["tau"]
    return threshold_risk_controlled(conf, correct, target, audit.get("risk_delta", 0.05) * delta_share,
                                     audit.get("threshold_grid", 50))["tau"]


def _evaluate(a1, c1, a2=None, c2=None, ood1=None, ood2=None, lat=(None, None)):
    """a*: automate masks on test for tier1 / tier2 (tier2 only where tier1 did not automate)."""
    n = len(a1)
    auto2 = np.zeros(n, bool) if a2 is None else (~a1 & a2)
    auto = a1 | auto2
    right = (c1 & a1).sum() + (0 if c2 is None else (c2 & auto2).sum())
    res = {"coverage": float(auto.mean()), "accuracy": float(right / auto.sum()) if auto.any() else float("nan"),
           "tier1_share": float(a1.mean()), "tier2_share": float(auto2.mean()), "human_share": float(1 - auto.mean())}
    t1, t2 = lat
    if a2 is None:
        res["latency_ms"] = t1
    elif t1 is not None and t2 is not None:
        res["latency_ms"] = t1 + float((~a1).mean()) * t2
    if ood1 is not None:
        o = ood1 if ood2 is None else (ood1 | ood2)
        res["ood_auto_routed"] = float(o.mean())
    return res


def run(config_path, targets=None):
    C = load_yaml(config_path)
    audit, root = C["audit"], resolve(C.get("results_dir", "results"))
    out = root / C.get("group", "07_comparison") / f"cascade_{C['name']}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    grid = targets or [round(x, 3) for x in np.linspace(0.80, 0.99, 20)]
    rows, curves = [], []
    for ds, spec in C["datasets"].items():
        if not spec.get("cascade"):
            continue
        n1, n2 = spec["cascade"]
        exps = {n: load_experiment(root, spec["methods"][n]) for n in (n1, n2)}
        al = align(exps)
        v1, v2 = method_view(al[n1], audit), method_view(al[n2], audit)
        lat = (latency_ms(exps[n1])[0], latency_ms(exps[n2])[0])
        k1c, c1c = v1["calib_refit_conf"], v1["calib_refit_pred"] == v1["y_calib"]
        k2c, c2c = v2["calib_refit_conf"], v2["calib_refit_pred"] == v2["y_calib"]
        k1, c1 = v1["test_refit_conf"], v1["test_refit_pred"] == v1["y_test"]
        k2, c2 = v2["test_refit_conf"], v2["test_refit_pred"] == v2["y_test"]
        o1, o2 = v1.get("ood_test_refit_conf"), v2.get("ood_test_refit_conf")

        def policies(target, method):
            share = 0.5 if method == "risk_controlled" else 1.0       # Bonferroni over the two tiers
            t1, t2 = _tau(k1c, c1c, target, method, audit), _tau(k2c, c2c, target, method, audit)
            d1 = _tau(k1c, c1c, target, method, audit, share)
            deferred = k1c < d1
            d2 = _tau(k2c[deferred], c2c[deferred], target, method, audit, share)
            return {
                f"{n1} only": _evaluate(k1 >= t1, c1, ood1=None if o1 is None else o1 >= t1, lat=(lat[0], None)),
                f"{n2} only": _evaluate(k2 >= t2, c2, ood1=None if o2 is None else o2 >= t2, lat=(lat[1], None)),
                "cascade": _evaluate(k1 >= d1, c1, k2 >= d2, c2,
                                     None if o1 is None else o1 >= d1,
                                     None if (o1 is None or o2 is None) else (o1 < d1) & (o2 >= d2), lat=lat),
            }

        for target in audit["target_accuracy"]:
            for method in ("point", "risk_controlled"):
                for pol, r in policies(target, method).items():
                    rows.append({"dataset": ds, "target": target, "threshold": method, "policy": pol, **r})
        for target in grid:
            for pol, r in policies(target, "point").items():
                curves.append({"dataset": ds, "target": target, "policy": pol, **r})
        print(f"[cascade] {ds}: {n1} -> {n2} on {len(k1)} shared test items", flush=True)
    df, cv = pd.DataFrame(rows), pd.DataFrame(curves)
    df.to_csv(out / "table_operating_points.csv", index=False)
    cv.to_csv(out / "curves.csv", index=False)
    figs = [_fig(cv[cv["dataset"] == ds], ds, out / "figures") for ds in dict.fromkeys(cv["dataset"])]
    _report(C, df, figs, out)
    print(f"[cascade] -> {out}", flush=True)
    return df, cv


def _fig(cv, ds, out):
    plt = plots.plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, pol in enumerate(dict.fromkeys(cv["policy"])):
        s = cv[cv["policy"] == pol].sort_values("coverage")
        col = plots.SERIES[i % len(plots.SERIES)]
        a.plot(s["coverage"], s["accuracy"], "-o", ms=3, color=col, label=pol)
        if s["latency_ms"].notna().any():
            b.plot(s["coverage"], s["latency_ms"], "-o", ms=3, color=col, label=pol)
    a.set(xlabel="Coverage (share automated)", ylabel="Accuracy on automated tickets", title=f"{ds}: accuracy")
    b.set(xlabel="Coverage (share automated)", ylabel="GPU ms per ticket", title=f"{ds}: latency", yscale="log")
    b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return plots._save(fig, out, f"fig_cascade_{ds}")


def _report(C, df, figs, out):
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # noqa: E731
    fl = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0f}"  # noqa: E731
    L = [f"# Cascade: `{C['name']}`", "",
         "Thresholds set on shared calibration items, evaluated on shared test items. `human` = routed to a person. "
         "`risk_controlled` guarantees the target with probability >= 1 - delta (split across the two cascade tiers). "
         "Latency = GPU ms per ticket (cascade pays tier 1 on every ticket and tier 2 on everything tier 1 defers), "
         "from each tier's measured p50 where available, else test-split seconds per item; see the compare report for "
         "which. Banking77 K=77 LLM latency is inflated by VRAM spill on the 8 GB test GPU.", ""]
    for ds in dict.fromkeys(df["dataset"]):
        L += [f"## {ds}", "", "| target | threshold | policy | coverage | accuracy | tier 1 | tier 2 | human | "
              "latency ms | OOS auto-routed |", "|" + "---|" * 10]
        for r in df[df["dataset"] == ds].to_dict("records"):
            L.append(f"| {r['target']:.2f} | {r['threshold']} | {r['policy']} | {f(r['coverage'])} | {f(r['accuracy'])} | "
                     f"{f(r['tier1_share'])} | {f(r['tier2_share'])} | {f(r['human_share'])} | "
                     f"{fl(r.get('latency_ms'))} | {f(r.get('ood_auto_routed'))} |")
        L += ["", f"![cascade {ds}](figures/fig_cascade_{ds}.png)", ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
