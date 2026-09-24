"""REPORT.md per experiment plus results/README.md index. Numbers are read from metrics.json only."""
import json

from .config import exp_dir, resolve

FIGS = [
    ("fig_reliability", "Reliability diagrams on the test split: raw logits, Laya's shipped temperature, "
                        "and temperature refit on the calibration split."),
    ("fig_accuracy_coverage", "Accuracy on the automated slice vs share automated, one curve per gating signal "
                              "(refit temperature). Red dots: thresholds chosen on the calibration split."),
    ("fig_ood_confidence", "Confidence on in-scope vs out-of-scope queries. Out-of-scope mass to the right of a "
                           "threshold would be auto-routed to a wrong team."),
    ("fig_per_class", "Accuracy vs mean confidence per class. Orange above blue means over-confident."),
    ("fig_confusion", "Row-normalised confusion matrix (test split)."),
    ("fig_temperature_nll", "Calibration-split NLL as a function of temperature."),
]


def f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def fci(d, nd=3):
    lo, hi = d.get("ci") or (None, None)
    return f"{f(d['value'], nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(cfg):
    d = exp_dir(cfg)
    with open(d / "metrics" / "metrics.json", encoding="utf-8") as fh:
        R = json.load(fh)
    with open(d / "predictions" / "meta.json", encoding="utf-8") as fh:
        M = json.load(fh)
    T, C = R["temperatures"], R["calibration"]
    L = [f"# TrustGate report: `{R['experiment']}`", ""]

    m = M["model"]
    lat = M.get("latency_single") or {}
    L += ["## Run", "",
          f"- Model: `{m.get('backend')}` {m.get('repo', '')} {m.get('subfolder') or ''} "
          f"(laya {m.get('laya_version', 'n/a')}) on {m.get('gpu') or m.get('device', 'n/a')}",
          f"- Created (UTC): {M['created_utc']}",
          f"- Split sizes: " + ", ".join(f"{k}={v}" for k, v in R["n"].items()),
          f"- Raw-logit parity vs public Laya API (max abs prob diff, rounding is 5e-5): "
          f"{f(M.get('parity_max_abs_diff'), 6)}",
          f"- Throughput (test split, batched): {M['splits'].get('test', {}).get('items_per_second', 'n/a')} items/s",
          f"- Single-query latency: p50 {f(lat.get('p50_ms'), 1)} ms, p95 {f(lat.get('p95_ms'), 1)} ms "
          f"(n={lat.get('n', 0)})",
          f"- Option order shown to the model: {', '.join(M.get('option_order', M['labels']))}"]
    ot = M.get("option_tokens") or {}
    if ot:
        L.append(f"- Option budget: head_max_len={ot['head_max_len']}; "
                 + (f"options truncated to {ot['tokens_per_option_cap']} tokens each (requested "
                    f"{min(ot['requested'])} to {max(ot['requested'])})" if ot["truncated"] else "no truncation"))
    L.append("")

    # ---------------------------------------------------------------- headline
    best = max(R["selective"]["refit"].items(), key=lambda kv: kv[1]["auroc"] or -1)
    L += ["## Headline", "",
          f"- Test accuracy: **{f(C['refit']['accuracy']['value'])}**.",
          f"- ECE: raw {fci(C['raw']['ece'])}, shipped (T={T['shipped']:.2f}) {fci(C['shipped']['ece'])}, "
          f"refit (T={T['refit']:.2f}) **{fci(C['refit']['ece'])}**.",
          f"- ECE change from refitting vs shipped: {fci(R['deltas']['ece_refit_minus_shipped'])} "
          f"(paired bootstrap; a CI below 0 means refitting helps).",
          f"- Best gating signal by AUROC(correct): `{best[0]}` ({f(best[1]['auroc'])}).", ]
    for r in R["operating_points"]["refit"]:
        line = (f"- Target accuracy {r['target']:.2f} ({r.get('method', 'point')} threshold): "
                f"tau={f(r['tau'])} automates **{f(r['test_coverage'])}** "
                f"of test tickets at {f(r['test_accuracy'])} accuracy "
                f"({'met' if r['target_met_on_test'] else 'NOT met'} on test)")
        if r.get("ood_auto_routed") is not None:
            line += f"; **{f(r['ood_auto_routed'])}** of out-of-scope queries would also be auto-routed"
        L.append(line + ".")
    if R["membership"]:
        mb = R["membership"]
        L.append(f"- Membership probe: train-minus-test accuracy gap {f(mb['accuracy_gap'])} "
                 f"[{f(mb['accuracy_gap_ci'][0])}, {f(mb['accuracy_gap_ci'][1])}].")
    L.append("")

    # ---------------------------------------------------------------- tables
    L += ["## Calibration (test split, 95% bootstrap CI)", "", _table(
        ["variant", "T", "accuracy", "ECE", "ECE (equal-mass)", "MCE", "Brier", "NLL", "mean conf", "conf - acc"],
        [[v, f(T[v], 2), fci(C[v]["accuracy"]), fci(C[v]["ece"]), f(C[v]["ece_mass"]["value"]),
          f(C[v]["mce"]["value"]), fci(C[v]["brier"]), fci(C[v]["nll"]), f(C[v]["mean_confidence"]["value"]),
          f(C[v]["overconfidence"]["value"])] for v in T]), ""]

    covs = [k for k in next(iter(R["selective"]["refit"].values())) if k.startswith("acc@")]
    L += ["## Selective prediction by gating signal (refit temperature)", "", _table(
        ["signal", "AUROC(correct)", "AURC", "E-AURC"] + covs,
        [[s, f(d["auroc"]), f(d["aurc"]), f(d["eaurc"])] + [f(d[c]) for c in covs]
         for s, d in R["selective"]["refit"].items()]), "",
        "AURC is lower-better. Temperature scaling changes ECE but barely changes the ranking of confidences, "
        "so AURC is nearly identical across variants (see tables/selective.csv).", ""]

    L += ["## Operating points (threshold chosen on calibration split, evaluated on test)", "",
          "`point`: largest calibration coverage whose empirical accuracy reaches the target. "
          "`risk_controlled`: largest coverage whose Clopper-Pearson lower bound reaches the target "
          "(Bonferroni over the threshold grid), so the target holds with probability >= 1 - delta.", "", _table(
        ["variant", "method", "target", "tau", "calib cov", "test cov", "test acc", "met", "OOS auto-routed"],
        [[v, r.get("method", "point"), r["target"], f(r["tau"]), f(r["calib_coverage"]), f(r["test_coverage"]),
          f(r["test_accuracy"]), "yes" if r["target_met_on_test"] else "no", f(r.get("ood_auto_routed"))]
         for v, lst in R["operating_points"].items() for r in lst]), ""]

    if R["ood"]:
        L += ["## Out-of-scope detection (in-scope = positive)", "", _table(
            ["variant", "signal", "AUROC", "FPR@95TPR", "mean conf in-scope", "mean conf OOS"],
            [[v, s, f(d["auroc"]), f(d["fpr95"]), f(d["mean_conf_id"]), f(d["mean_conf_ood"])]
             for v, sig in R["ood"].items() for s, d in sig.items()]), ""]

    if R["membership"]:
        mb = R["membership"]
        L += ["## Membership probe (shipped temperature)", "", _table(
            ["split", "accuracy", "mean conf", "NLL"],
            [["train sample", f(mb["train_accuracy"]), f(mb["train_mean_conf"]), f(mb["train_nll"])],
             ["test", f(mb["test_accuracy"]), f(mb["test_mean_conf"]), f(mb["test_nll"])]]), "",
              mb["reading"], ""]

    L += ["## Per class (refit temperature)", "", _table(
        ["class", "n", "accuracy", "mean conf", "conf - acc"],
        [[r["label"], r["n"], f(r["accuracy"]), f(r["mean_confidence"]), f(r["gap"])] for r in R["per_class"]]), ""]

    L += ["## Figures", ""]
    for name, cap in FIGS:
        if (d / "figures" / f"{name}.png").exists():
            L += [f"### {name}", "", f"![{name}](figures/{name}.png)", "", cap, ""]

    path = d / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _write_index(cfg)
    return path


def _write_index(cfg):
    root = resolve(cfg["results_dir"])
    rows = []
    for mp in sorted(root.glob("**/metrics/metrics.json")):
        exp = mp.parent.parent
        rel = exp.relative_to(root).as_posix()
        R = json.loads(mp.read_text(encoding="utf-8"))
        C = R["calibration"]
        op = next((r for r in R["operating_points"]["refit"]
                   if abs(r["target"] - 0.95) < 1e-9 and r.get("method", "point") == "point"), None)
        group = rel.rsplit("/", 1)[0] if "/" in rel else ""
        rows.append([group, f"[{exp.name}]({rel}/REPORT.md)", f(C["refit"]["accuracy"]["value"]),
                     f(C["shipped"]["ece"]["value"]), f(C["refit"]["ece"]["value"]),
                     f(op["test_coverage"]) if op else "n/a", f(op.get("ood_auto_routed")) if op else "n/a"])
    text = ["# TrustGate results", "",
            "Grouped by study: `00_setup` (smoke tests, contamination check), `01`-`03` Laya on CLINC150, Banking77, "
            "MASSIVE, `04`-`06` Qwen3-8B on the same data. Inside a group, `_sweep_*` and `_positions_*` hold the "
            "comparisons; every other folder is one experiment with `predictions/`, `metrics/`, `tables/`, "
            "`figures/` and `REPORT.md`.", "",
            _table(["group", "experiment", "accuracy", "ECE shipped", "ECE refit", "coverage @0.95",
                    "OOS auto-routed @0.95"], rows), ""]
    (root / "README.md").write_text("\n".join(text), encoding="utf-8")
