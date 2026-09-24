"""Publication figures. Each function saves <name>.png (300 dpi) and <name>.pdf."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .metrics import nll_from_logits, reliability_bins, risk_coverage  # noqa: E402

# Okabe-Ito, colour-blind safe
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#6B6B6B", "black": "#000000"}
SERIES = [C["blue"], C["orange"], C["green"], C["purple"], C["red"], C["sky"]]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.bbox": "tight",
})


def _save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    return f"{name}.png"


def reliability(panels: dict, out_dir, name="fig_reliability", n_bins=15):
    """panels: {title: (conf, correct, ece)}. Bars = accuracy per bin; hatched = gap to the diagonal
    (orange: over-confident, green: under-confident). Bottom row: share of samples per bin."""
    n = len(panels)
    fig = plt.figure(figsize=(3.1 * n, 3.6))
    gs = fig.add_gridspec(2, n, height_ratios=[3, 1], hspace=0.08)
    share_max = 0.0
    for conf, correct, _ in panels.values():
        cnt = reliability_bins(conf, correct, n_bins)["count"]
        share_max = max(share_max, (cnt / cnt.sum()).max())
    handles = [Patch(facecolor=C["blue"], alpha=0.85, label="accuracy"),
               Patch(facecolor="none", edgecolor=C["red"], hatch="////", label="over-confident gap"),
               Patch(facecolor="none", edgecolor=C["green"], hatch="////", label="under-confident gap")]
    for j, (title, (conf, correct, e)) in enumerate(panels.items()):
        b = reliability_bins(conf, correct, n_bins)
        mids = (b["edges"][:-1] + b["edges"][1:]) / 2
        w = b["edges"][1] - b["edges"][0]
        m = b["count"] > 0
        ax = fig.add_subplot(gs[0, j])
        ax.bar(mids[m], b["acc"][m], width=w * 0.95, color=C["blue"], alpha=0.85)
        gap = b["conf"] - b["acc"]
        for sel, col in ((m & (gap > 0), C["red"]), (m & (gap < 0), C["green"])):
            if sel.any():
                ax.bar(mids[sel], np.abs(gap[sel]), bottom=np.minimum(b["acc"], b["conf"])[sel], width=w * 0.95,
                       facecolor="none", hatch="////", edgecolor=col, linewidth=0.8)
        ax.plot([0, 1], [0, 1], "--", color=C["grey"], lw=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"{title}\nECE = {e:.3f}")
        ax.set_xticklabels([])
        if j == 0:
            ax.set_ylabel("Accuracy")
            ax.legend(handles=handles, loc="upper left", frameon=False)
        else:
            ax.set_yticklabels([])
        axc = fig.add_subplot(gs[1, j])
        axc.bar(mids, b["count"] / b["count"].sum(), width=w * 0.95, color=C["grey"])
        axc.set(xlim=(0, 1), ylim=(0, share_max * 1.1), xlabel="Confidence (max probability)")
        axc.set_ylabel("Share" if j == 0 else "")
        if j > 0:
            axc.set_yticklabels([])
    return _save(fig, out_dir, name)


def accuracy_coverage(curves: dict, out_dir, name="fig_accuracy_coverage", points=None):
    """curves: {label: (conf, correct)}. points: [(label, coverage, accuracy)] operating points."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    first = next(iter(curves.values()))
    c0 = np.asarray(first[1], float)
    cov_o, risk_o = risk_coverage(c0, c0)
    ax.plot(cov_o, 1 - risk_o, color=C["black"], lw=1, ls=":", label="oracle")
    ax.axhline(c0.mean(), color=C["grey"], lw=1, ls="--", label=f"no gating ({c0.mean():.3f})")
    for i, (lab, (conf, correct)) in enumerate(curves.items()):
        cov, risk = risk_coverage(conf, correct)
        ax.plot(cov, 1 - risk, color=SERIES[i % len(SERIES)], lw=1.6, label=f"{lab} (AURC {risk.mean():.3f})")
    for lab, cov, acc in points or []:
        ax.scatter([cov], [acc], s=28, zorder=5, color=C["red"], edgecolor="white")
        ax.annotate(lab, (cov, acc), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set(xlabel="Coverage (share of tickets automated)", ylabel="Accuracy on automated tickets",
           xlim=(0, 1), ylim=(max(0.0, c0.mean() - 0.15), 1.005))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return _save(fig, out_dir, name)


def ood_hist(conf_id, conf_ood, out_dir, name="fig_ood_confidence", taus=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.linspace(0, 1, 41)
    ax.hist(conf_id, bins=bins, density=True, alpha=0.6, color=C["blue"], label=f"in-scope (n={len(conf_id)})")
    ax.hist(conf_ood, bins=bins, density=True, alpha=0.6, color=C["orange"], label=f"out-of-scope (n={len(conf_ood)})")
    for i, (lab, t) in enumerate((taus or {}).items()):
        if np.isfinite(t):
            ax.axvline(t, color=C["red"], lw=1, ls=["-", "--", ":"][i % 3], label=f"{lab}: tau={t:.2f}")
    ax.set(xlabel="Confidence (max probability)", ylabel="Density")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return _save(fig, out_dir, name)


def confusion(y, pred, labels, out_dir, name="fig_confusion"):
    k = len(labels)
    cm = np.zeros((k, k))
    np.add.at(cm, (y, pred), 1)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), labels, rotation=45, ha="right")
    ax.set_yticks(range(k), labels)
    for i in range(k):
        for j in range(k):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xlabel="Predicted", ylabel="True")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, out_dir, name)


def per_class(labels, acc, conf, out_dir, name="fig_per_class"):
    """Accuracy vs mean confidence per class: orange above blue marks an over-confident class."""
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.bar(x - 0.2, acc, 0.4, color=C["blue"], label="accuracy")
    ax.bar(x + 0.2, conf, 0.4, color=C["orange"], label="mean confidence")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set(ylim=(0, 1.05), ylabel="Value")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    return _save(fig, out_dir, name)


def temperature_curve(logits, y, temps: dict, out_dir, name="fig_temperature_nll"):
    """Calibration-split NLL as a function of T, with the raw, shipped and refit temperatures marked."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 80))
    vals = [nll_from_logits(logits, y, t) for t in grid]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(grid, vals, color=C["blue"], lw=1.6)
    for i, (lab, t) in enumerate(temps.items()):
        ax.axvline(t, color=SERIES[(i + 1) % len(SERIES)], ls="--", lw=1,
                   label=f"{lab}: T={t:.2f}, NLL={nll_from_logits(logits, y, t):.3f}")
    ax.set(xscale="log", xlabel="Temperature T", ylabel="NLL (calibration split)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return _save(fig, out_dir, name)
