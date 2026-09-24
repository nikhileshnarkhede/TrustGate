"""Pipeline stages: prepare -> predict -> audit -> plots -> report.

Outputs live in results/<experiment>/:
    predictions/  raw logits per split (.npz) + meta.json   (model outputs, never edited)
    metrics/      metrics.json                               (all numbers, with bootstrap CIs)
    tables/       *.csv                                      (paper tables)
    figures/      *.png + *.pdf                              (paper figures)
    REPORT.md                                                (human-readable summary)
"""
import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .auditor import plots
from .auditor.calibrate import fit_temperature
from .auditor.metrics import (apply_threshold, auroc_correct, aurc, bootstrap_indices, brier, ci, eaurc, ece,
                              mce, nll, ood_metrics, probs_from_logits, selective_accuracy, signals,
                              threshold_for_target, threshold_risk_controlled)
from .config import exp_dir, load_question, sub_dir
from .data import SPLITS, load_split, prepare
from .tiers import build_tier


def _clean(o):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, np.integer):
        return int(o)
    return o


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=2)


# ================================================================ prepare
def stage_prepare(cfg):
    info = prepare(cfg)
    print(f"[prepare] {info['dataset']}: {info['counts']}")
    return info


# ================================================================ predict
def stage_predict(cfg):
    qa = load_question(cfg)
    q, labels = qa["question"], qa["labels"]
    k = len(labels)
    tier = build_tier(cfg, k)
    out = sub_dir(cfg, "predictions")
    # option order shown to the model; logits are mapped back to the canonical label order before saving
    seed = cfg.get("question_order_seed")
    perm = np.arange(k) if seed is None else np.random.default_rng(seed).permutation(k)
    q_run = dict(q, criteria={labels[i]: q["criteria"][labels[i]] for i in perm})
    meta = {"experiment": cfg["experiment"], "created_utc": datetime.now(timezone.utc).isoformat(),
            "model": tier.describe(), "labels": labels, "question": q,
            "option_order": [labels[i] for i in perm], "option_tokens": tier.option_tokens(q_run),
            "shipped_temperature": tier.shipped_temperature(k), "splits": {}, "config": cfg}
    wanted = cfg.get("predict_splits") or list(SPLITS)
    test_texts = None
    for split in SPLITS:
        recs = load_split(cfg, split) if split in wanted else []
        cap = (cfg["dataset"].get("max_items") or {}).get(split)
        if cap and len(recs) > cap:                  # seeded subsample, identical for every config of a dataset
            keep = np.random.default_rng(cfg.get("seed", 13) + SPLITS.index(split)).choice(len(recs), cap, replace=False)
            recs = [recs[i] for i in np.sort(keep)]
        if not recs:
            continue
        texts = [r["text"] for r in recs]
        y = np.array([r["y"] for r in recs], dtype=np.int64)
        y_run = np.where(y >= 0, np.argsort(perm)[np.clip(y, 0, None)], -1)   # labels in shown order (mock only)
        res = tier.predict(texts, q_run, y_run)
        logits = np.empty_like(res["logits"])
        logits[:, perm] = res["logits"]
        act = res["act_prob"] if res["act_prob"] is not None else np.full(len(y), np.nan, np.float32)
        np.savez_compressed(out / f"{split}.npz", ids=np.array([r["id"] for r in recs]), y=y,
                            logits=logits, act_prob=act)
        meta["splits"][split] = {"n": len(y), "seconds": round(res["seconds"], 3),
                                 "items_per_second": round(len(y) / max(res["seconds"], 1e-9), 1)}
        print(f"[predict] {split}: n={len(y)} in {res['seconds']:.1f}s")
        if split == "test":
            test_texts, test_logits = texts, res["logits"]
    if test_texts:
        n = min(16, len(test_texts))
        meta["parity_max_abs_diff"] = tier.parity_check(test_texts[:n], q_run, test_logits[:n])
        meta["latency_single"] = tier.latency_probe(test_texts, q, cfg["model"].get("latency_probe_n", 50))
        print(f"[predict] parity vs public API: {meta['parity_max_abs_diff']:.2e} | "
              f"latency: {meta['latency_single']}")
    if getattr(tier, "stats", None):
        meta["tier_stats"] = tier.stats
    _dump(meta, out / "meta.json")
    del tier
    _free_gpu()
    return meta


def _free_gpu():
    """Release the model between sweep variants; otherwise old checkpoints pile up in VRAM and Windows
    spills into shared system memory, which is silently 5-20x slower."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                # no torch (mock runs) or a broken install: nothing to free
        pass


# ================================================================ audit
def load_predictions(cfg):
    d = exp_dir(cfg) / "predictions"
    preds = {}
    for split in SPLITS:
        p = d / f"{split}.npz"
        if p.exists():
            z = np.load(p)
            preds[split] = {name: z[name] for name in z.files}
    with open(d / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return preds, meta


def _view(split, temperature):
    """Everything the auditor needs for one split at one temperature."""
    pr = probs_from_logits(split["logits"], temperature)
    act = split["act_prob"] if not np.isnan(split["act_prob"]).all() else None
    return {"probs": pr, "pred": pr.argmax(1), "sig": signals(pr, act)}


def stage_audit(cfg):
    t0 = time.perf_counter()
    P, meta = load_predictions(cfg)
    a = cfg["audit"]
    bins, B, seed = a["ece_bins"], a["bootstrap"], cfg.get("seed", 13)
    labels = meta["labels"]
    cal, test, ood = P["calib"], P["test"], P.get("ood_test")
    y, yc = test["y"], cal["y"]
    temps = {"raw": 1.0, "shipped": float(meta["shipped_temperature"]),
             "refit": fit_temperature(cal["logits"], yc)}
    R = {"experiment": cfg["experiment"], "n": {s: int(len(v["y"])) for s, v in P.items()},
         "temperatures": temps, "calibration": {}, "deltas": {}, "selective": {}, "operating_points": {},
         "ood": {}, "membership": {}, "per_class": []}
    idx = bootstrap_indices(len(y), B, seed)
    boot = {}

    for v, t in temps.items():
        V = _view(test, t)
        pr, correct, conf = V["probs"], V["pred"] == y, V["sig"]["max_prob"]
        acc = float(correct.mean())
        point = {"accuracy": acc, "ece": ece(conf, correct, bins), "ece_mass": ece(conf, correct, bins, "mass"),
                 "mce": mce(conf, correct, bins), "brier": brier(pr, y), "nll": nll(pr, y),
                 "mean_confidence": float(conf.mean()), "overconfidence": float(conf.mean()) - acc}
        s = {m: np.empty(B) for m in ("accuracy", "ece", "brier", "nll", "auroc", "aurc")}
        for i, b in enumerate(idx):
            cb, kb, pb, yb = correct[b], conf[b], pr[b], y[b]
            s["accuracy"][i], s["ece"][i] = cb.mean(), ece(kb, cb, bins)
            s["brier"][i], s["nll"][i] = brier(pb, yb), nll(pb, yb)
            s["auroc"][i], s["aurc"][i] = auroc_correct(kb, cb), aurc(kb, cb)
        boot[v] = s
        R["calibration"][v] = {m: {"value": val, "ci": ci(s[m]) if m in s else None} for m, val in point.items()}

        R["selective"][v] = {}
        for name, sc in V["sig"].items():
            row = {"auroc": auroc_correct(sc, correct), "aurc": aurc(sc, correct), "eaurc": eaurc(sc, correct)}
            for c in a["coverages"]:
                row[f"acc@{c:g}"] = selective_accuracy(sc, correct, c)
            if name == "max_prob":
                row["auroc_ci"], row["aurc_ci"] = ci(s["auroc"]), ci(s["aurc"])
            R["selective"][v][name] = row

        Vc = _view(cal, t)
        Vo = _view(ood, t) if ood is not None else None
        R["operating_points"][v] = []
        for method, target in [(mth, tg) for mth in ("point", "risk_controlled") for tg in a["target_accuracy"]]:
            cc, kc = Vc["pred"] == yc, Vc["sig"]["max_prob"]
            th = (threshold_for_target(kc, cc, target) if method == "point" else
                  threshold_risk_controlled(kc, cc, target, a.get("risk_delta", 0.05), a.get("threshold_grid", 50)))
            ap = apply_threshold(conf, correct, th["tau"])
            row = {"method": method, "target": target, "tau": th["tau"], "calib_coverage": th["coverage"],
                   "calib_accuracy": th["accuracy"], "test_coverage": ap["coverage"],
                   "test_accuracy": ap["accuracy"], "target_met_on_test": bool(ap["accuracy"] >= target)
                   if not math.isnan(ap["accuracy"]) else False}
            if Vo is not None:
                row["ood_auto_routed"] = float((Vo["sig"]["max_prob"] >= th["tau"]).mean())
            R["operating_points"][v].append(row)

        if Vo is not None:
            R["ood"][v] = {name: ood_metrics(V["sig"][name], Vo["sig"][name]) for name in V["sig"]}

    for base in ("raw", "shipped"):
        d = boot["refit"]["ece"] - boot[base]["ece"]
        R["deltas"][f"ece_refit_minus_{base}"] = {
            "value": R["calibration"]["refit"]["ece"]["value"] - R["calibration"][base]["ece"]["value"],
            "ci": ci(d)}

    if "train_probe" in P:            # membership probe at the shipped temperature (the model as released)
        tp = P["train_probe"]
        Vt, Vs = _view(tp, temps["shipped"]), _view(test, temps["shipped"])
        ct, cs = Vt["pred"] == tp["y"], Vs["pred"] == y
        rng = np.random.default_rng(seed + 1)
        diffs_acc, diffs_conf = np.empty(B), np.empty(B)
        for i in range(B):
            bt, bs = rng.integers(0, len(ct), len(ct)), rng.integers(0, len(cs), len(cs))
            diffs_acc[i] = ct[bt].mean() - cs[bs].mean()
            diffs_conf[i] = Vt["sig"]["max_prob"][bt].mean() - Vs["sig"]["max_prob"][bs].mean()
        R["membership"] = {
            "train_accuracy": float(ct.mean()), "test_accuracy": float(cs.mean()),
            "accuracy_gap": float(ct.mean() - cs.mean()), "accuracy_gap_ci": ci(diffs_acc),
            "train_mean_conf": float(Vt["sig"]["max_prob"].mean()), "test_mean_conf": float(Vs["sig"]["max_prob"].mean()),
            "conf_gap": float(Vt["sig"]["max_prob"].mean() - Vs["sig"]["max_prob"].mean()), "conf_gap_ci": ci(diffs_conf),
            "train_nll": nll(Vt["probs"], tp["y"]), "test_nll": nll(Vs["probs"], y),
            "reading": "A gap whose CI excludes 0 (train better) suggests the train split was seen in training.",
        }

    Vr = _view(test, temps["refit"])
    for i, lab in enumerate(labels):
        m = y == i
        if m.any():
            acc_i, conf_i = float((Vr["pred"][m] == i).mean()), float(Vr["sig"]["max_prob"][m].mean())
            R["per_class"].append({"label": lab, "n": int(m.sum()), "accuracy": acc_i,
                                   "mean_confidence": conf_i, "gap": conf_i - acc_i})

    out = sub_dir(cfg, "metrics")
    _dump(R, out / "metrics.json")
    _write_tables(cfg, R)
    print(f"[audit] T_refit={temps['refit']:.3f} | ECE raw/shipped/refit = "
          + " / ".join(f"{R['calibration'][v]['ece']['value']:.3f}" for v in temps)
          + f" | {time.perf_counter() - t0:.1f}s")
    return R


def _write_tables(cfg, R):
    out = sub_dir(cfg, "tables")
    rows = []
    for v, ms in R["calibration"].items():
        for m, d in ms.items():
            lo, hi = d["ci"] if d["ci"] else (None, None)
            rows.append({"variant": v, "temperature": R["temperatures"][v], "metric": m,
                         "value": d["value"], "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    rows = [{"variant": v, "signal": s, **{k: val for k, val in d.items() if not k.endswith("_ci")}}
            for v, sig in R["selective"].items() for s, d in sig.items()]
    pd.DataFrame(rows).to_csv(out / "selective.csv", index=False)
    rows = [{"variant": v, **r} for v, lst in R["operating_points"].items() for r in lst]
    pd.DataFrame(rows).to_csv(out / "operating_points.csv", index=False)
    if R["ood"]:
        rows = [{"variant": v, "signal": s, **d} for v, sig in R["ood"].items() for s, d in sig.items()]
        pd.DataFrame(rows).to_csv(out / "ood.csv", index=False)
    if R["membership"]:
        pd.DataFrame([{k: v for k, v in R["membership"].items() if not isinstance(v, list)}]).to_csv(
            out / "membership.csv", index=False)
    pd.DataFrame(R["per_class"]).to_csv(out / "per_class.csv", index=False)


# ================================================================ plots
def stage_plots(cfg):
    P, meta = load_predictions(cfg)
    with open(exp_dir(cfg) / "metrics" / "metrics.json", encoding="utf-8") as f:
        R = json.load(f)
    out = sub_dir(cfg, "figures")
    labels, temps, bins = meta["labels"], R["temperatures"], cfg["audit"]["ece_bins"]
    test, cal, ood = P["test"], P["calib"], P.get("ood_test")
    y = test["y"]
    made = []

    panels = {}
    for v, t in temps.items():
        V = _view(test, t)
        panels[f"{v} (T={t:.2f})"] = (V["sig"]["max_prob"], V["pred"] == y, R["calibration"][v]["ece"]["value"])
    made.append(plots.reliability(panels, out, n_bins=bins))

    Vr = _view(test, temps["refit"])
    correct = Vr["pred"] == y
    curves = {name: (sc, correct) for name, sc in Vr["sig"].items()}
    tag = {"point": "pt", "risk_controlled": "rc"}
    pts = [(f"{tag[r.get('method', 'point')]} {r['target']:.2f}", r["test_coverage"], r["test_accuracy"])
           for r in R["operating_points"]["refit"] if r["test_accuracy"] is not None]
    made.append(plots.accuracy_coverage(curves, out, points=pts))

    if ood is not None:
        Vo = _view(ood, temps["refit"])
        taus = {f"{tag[r.get('method', 'point')]} {r['target']:.2f}": r["tau"]
                for r in R["operating_points"]["refit"] if r["tau"] is not None}
        made.append(plots.ood_hist(Vr["sig"]["max_prob"], Vo["sig"]["max_prob"], out, taus=taus))

    made.append(plots.confusion(y, Vr["pred"], labels, out))
    pc = R["per_class"]
    made.append(plots.per_class([r["label"] for r in pc], [r["accuracy"] for r in pc],
                                [r["mean_confidence"] for r in pc], out))
    made.append(plots.temperature_curve(cal["logits"], cal["y"], temps, out))
    print(f"[plots] {len(made)} figures -> {out}")
    return made


# ================================================================ report
def stage_report(cfg):
    from .report import write_report
    path = write_report(cfg)
    print(f"[report] {path}")
    return path


STAGES = {"prepare": stage_prepare, "predict": stage_predict, "audit": stage_audit,
          "plots": stage_plots, "report": stage_report}
