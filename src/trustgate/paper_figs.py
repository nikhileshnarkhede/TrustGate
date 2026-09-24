"""Paper figures built from saved results (no model runs).

    python -m trustgate paper-figs

Fig 2 (fig2_temperature_direction): for every configuration, the temperature correction its shipped
probabilities need, T_refit / T_shipped (log scale). Below 1 = under-confident as shipped, above 1 =
over-confident. A grey x marks the raw-logit correction where Laya's own temperature differs from 1
(Banking77 K > 10, where the shipped temperature is a clamped 0.5). Output: results/07_comparison/paper_figures/.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.ticker  # noqa: F401  (NullFormatter for the log axis)

from .auditor import plots
from .config import resolve

LANG_ORDER = ["en-US", "de-DE", "es-ES", "fr-FR", "ja-JP", "zh-CN", "hi-IN", "ar-SA", "sw-KE", "am-ET", "km-KH"]
CLINC_PROMPTS = ["labels_only", "alt_wording", "intent_names", "descriptive_long_head", "intent_names_long_head"]


def _load(exp: Path):
    mp, pp = exp / "metrics" / "metrics.json", exp / "predictions" / "meta.json"
    if not (mp.exists() and pp.exists()):
        return None
    R = json.loads(mp.read_text(encoding="utf-8"))
    M = json.loads(pp.read_text(encoding="utf-8"))
    t = R["temperatures"]
    return {"experiment": exp.name, "group": exp.parent.name, "T_raw_refit": t["refit"],
            "T_shipped": t.get("shipped", 1.0) or 1.0, "elicitation": M["model"].get("elicitation", "scores"),
            "backend": M["model"].get("backend")}


def _suffix(name: str, base: str) -> str:
    return name[len(base) + 2:] if name.startswith(base + "__") else ""


def collect(root: Path) -> pd.DataFrame:
    rows = []

    def add(block, label, order, r):
        rows.append({"block": block, "label": label, "order": order, **r})

    g = root / "01_clinc150_laya"
    for exp in sorted(g.glob("clinc150_domain__laya_en*")) if g.exists() else []:
        r = _load(exp)
        if r is None or exp.name.endswith("_bf16"):
            continue
        sfx = _suffix(exp.name, "clinc150_domain__laya_en")
        if not sfx:
            add("Laya (EN) | CLINC150 | prompt wording and option order", "descriptive, original order", 0, r)
        elif sfx in CLINC_PROMPTS:
            add("Laya (EN) | CLINC150 | prompt wording and option order", sfx.replace("_", " "),
                1 + CLINC_PROMPTS.index(sfx), r)
        elif sfx.startswith("shuffle_"):
            k = int(sfx.split("_")[1])
            add("Laya (EN) | CLINC150 | prompt wording and option order", f"descriptive, order {k}", 10 + k, r)
    g = root / "02_banking77_laya"
    for exp in sorted(g.glob("banking77__laya_en*")) if g.exists() else []:
        r = _load(exp)
        if r is None:
            continue
        sfx = _suffix(exp.name, "banking77__laya_en") or "k77_s0"
        m = re.match(r"k(\d+)_s(\d+)", sfx)
        k, s = int(m.group(1)), int(m.group(2))
        add("Laya (EN) | Banking77 | number of options K", f"K = {k}" + (f", label set {s}" if k == 10 else ""),
            k * 10 + s, r)
    g = root / "03_massive_laya"
    for exp in sorted(g.glob("massive_scenario__laya_multi*")) if g.exists() else []:
        r = _load(exp)
        if r is None:
            continue
        sfx = _suffix(exp.name, "massive_scenario__laya_multi") or "en-US"
        if sfx == "en-US_laya_en":
            add("Laya (EN checkpoint) | MASSIVE", "en-US", 0, r)
        elif sfx in LANG_ORDER:
            add("Laya (multilingual) | MASSIVE | languages, high to low resource", sfx, LANG_ORDER.index(sfx), r)
    qwen = [("04_clinc150_qwen3", "clinc150_domain__qwen3_8b", "CLINC150", 0),
            ("05_banking77_qwen3", "banking77__qwen3_8b", "Banking77", 20),
            ("06_massive_qwen3", "massive_scenario__qwen3_8b", "MASSIVE", 40)]
    for grp, base, ds, off in qwen:
        g = root / grp
        for exp in sorted(g.glob(base + "*")) if g.exists() else []:
            r = _load(exp)
            if r is None or r["elicitation"] != "scores" or "__sc" in exp.name:
                continue
            sfx = _suffix(exp.name, base)
            if ds == "CLINC150":
                label, o = ("CLINC150" if not sfx else f"CLINC150, order {sfx.split('_')[-1]}"), (0 if not sfx else int(sfx[-1]))
            elif ds == "Banking77":
                label, o = ("Banking77 K = 77", 1) if sfx.startswith("k77") else ("Banking77 K = 10", 0)
            else:
                loc = sfx or "en-US"
                label, o = f"MASSIVE {loc}", LANG_ORDER.index(loc) if loc in LANG_ORDER else 99
            add("Qwen3-8B (exact scores) | all datasets", label, off + o, r)
    df = pd.DataFrame(rows)
    if len(df):
        df["correction"] = df["T_raw_refit"] / df["T_shipped"]
        df["direction"] = np.where(df["correction"] < 1, "under-confident", "over-confident")
    return df


BLOCKS = ["Laya (EN) | CLINC150 | prompt wording and option order", "Laya (EN) | Banking77 | number of options K",
          "Laya (multilingual) | MASSIVE | languages, high to low resource", "Laya (EN checkpoint) | MASSIVE",
          "Qwen3-8B (exact scores) | all datasets"]


def fig_temperature(df: pd.DataFrame, out: Path) -> str:
    plt = plots.plt
    blocks = [b for b in BLOCKS if b in set(df["block"])]
    labels, heads, y = [], [], 0.0
    placed = []
    for b in blocks:
        heads.append((y, b))
        y += 1.1
        for r in df[df["block"] == b].sort_values("order").to_dict("records"):
            placed.append((y, r))
            labels.append((y, r["label"]))
            y += 1.0
        y += 0.6
    fig, ax = plt.subplots(figsize=(7.2, 0.19 * y + 1.0))
    lo, hi = 0.25, 8.0
    ax.axvspan(lo, 1.0, color=plots.C["blue"], alpha=0.05, lw=0)
    ax.axvspan(1.0, hi, color=plots.C["orange"], alpha=0.07, lw=0)
    ax.axvline(1.0, color=plots.C["black"], lw=1.0)
    for yy, r in placed:
        c = r["correction"]
        col = plots.C["blue"] if c < 1 else plots.C["red"]
        if abs(r["T_shipped"] - 1.0) > 1e-3:          # Laya ships 1.0000159 for <= 10 options: treat as 1
            ax.plot([r["T_raw_refit"], c], [yy, yy], color=plots.C["grey"], lw=0.8, zorder=2)
            ax.scatter([r["T_raw_refit"]], [yy], marker="x", s=18, color=plots.C["grey"], zorder=3)
        ax.scatter([c], [yy], s=26, color=col, edgecolor="white", linewidth=0.5, zorder=4)
    ax.set_yticks([p for p, _ in labels], [t for _, t in labels], fontsize=7)
    for yy, b in heads:
        ax.text(lo * 1.03, yy, b, fontsize=7.5, fontweight="bold", va="center", ha="left")
    ax.set(xscale="log", xlim=(lo, hi), ylim=(y, -0.8))
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())    # no "3x10^0" minor labels
    ax.set_xlabel("Temperature correction the shipped probabilities need  (T_refit / T_shipped, log scale)")
    ax.text(0.5, 1.005, "under-confident as shipped", ha="center", va="bottom", fontsize=8, color=plots.C["blue"],
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(2.8, 1.005, "over-confident as shipped", ha="center", va="bottom", fontsize=8, color=plots.C["red"],
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], marker="x", s=18, color=plots.C["grey"], label="raw-logit correction (Laya's own T removed)")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    return plots._save(fig, out, "fig2_temperature_direction")


def summarise(df: pd.DataFrame) -> list:
    L = ["| block | configurations | under-confident | over-confident | correction range |", "|---|---|---|---|---|"]
    for b in [b for b in BLOCKS if b in set(df["block"])]:
        s = df[df["block"] == b]
        L.append(f"| {b} | {len(s)} | {(s['correction'] < 1).sum()} | {(s['correction'] >= 1).sum()} | "
                 f"{s['correction'].min():.2f} to {s['correction'].max():.2f} |")
    return L


def run(results_dir="results"):
    root = resolve(results_dir)
    out = root / "07_comparison" / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    df = collect(root)
    if df.empty:
        raise RuntimeError(f"no experiments with metrics found under {root}")
    df.sort_values(["block", "order"]).to_csv(out / "fig2_temperature_direction.csv", index=False)
    fig = fig_temperature(df, out)
    L = ["# Paper figures", "", "## Fig 2: direction of miscalibration as shipped", "",
         f"![fig2](./{fig})", "",
         "Correction = T_refit / T_shipped, where T_refit is fitted on each configuration's calibration split. "
         "Below 1: the shipped probabilities are under-confident; above 1: over-confident.", ""] + summarise(df)
    (out / "README.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[paper-figs] {len(df)} configurations -> {out}")
    for line in summarise(df)[2:]:
        print("  " + line)
    return df
