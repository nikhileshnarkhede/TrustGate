"""Calibration and selective-prediction metrics. Pure NumPy; every function takes arrays.

Conventions: probs [N, K], y [N] int, conf [N] in [0, 1], correct [N] bool.
"""
import numpy as np
from scipy.special import log_softmax, softmax
from scipy.stats import beta
from sklearn.metrics import roc_auc_score


def probs_from_logits(logits, temperature=1.0):
    return softmax(np.asarray(logits, np.float64) / temperature, axis=1)


def nll_from_logits(logits, y, temperature=1.0):
    lp = log_softmax(np.asarray(logits, np.float64) / temperature, axis=1)
    return float(-lp[np.arange(len(y)), y].mean())


def accuracy(probs, y):
    return float((probs.argmax(1) == y).mean())


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def brier(probs, y):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


# ---------------------------------------------------------------- confidence signals
def signals(probs, act_prob=None) -> dict:
    """Candidate gating signals. max_prob is the one that should equal P(correct) if calibrated."""
    k = probs.shape[1]
    s = np.sort(probs, axis=1)
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(1)
    out = {"max_prob": s[:, -1], "margin": s[:, -1] - s[:, -2],
           "laya_confidence": np.clip(1.0 - ent / np.log(k), 0.0, 1.0)}
    if act_prob is not None:
        out["act_prob"] = np.asarray(act_prob, np.float64)
    return out


# ---------------------------------------------------------------- calibration
def reliability_bins(conf, correct, n_bins=15, scheme="width") -> dict:
    conf = np.asarray(conf, np.float64)
    correct = np.asarray(correct, np.float64)
    if scheme == "width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif scheme == "mass":
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError(scheme)
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf_mean = np.bincount(idx, weights=conf, minlength=n_bins) / count
        acc = np.bincount(idx, weights=correct, minlength=n_bins) / count
    return {"edges": edges, "count": count, "conf": conf_mean, "acc": acc}


def ece(conf, correct, n_bins=15, scheme="width") -> float:
    b = reliability_bins(conf, correct, n_bins, scheme)
    m = b["count"] > 0
    return float((b["count"][m] / b["count"].sum() * np.abs(b["acc"][m] - b["conf"][m])).sum())


def ece_l2_debiased(conf, correct, n_bins=15, scheme="mass") -> float:
    """Debiased L2 calibration error (Kumar et al., 2019): per bin, the squared gap minus its expected
    sampling noise acc(1 - acc) / (n - 1), weighted by bin share; sqrt of the (clipped) sum. Plain ECE is
    biased upward by finite-sample noise, most visibly when the model is already well calibrated."""
    b = reliability_bins(conf, correct, n_bins, scheme)
    m = b["count"] > 1
    n, a, c = b["count"][m], b["acc"][m], b["conf"][m]
    est = (n / b["count"].sum() * ((a - c) ** 2 - a * (1 - a) / (n - 1))).sum()
    return float(np.sqrt(max(est, 0.0)))


def mce(conf, correct, n_bins=15) -> float:
    b = reliability_bins(conf, correct, n_bins)
    m = b["count"] > 0
    return float(np.abs(b["acc"][m] - b["conf"][m]).max())


# ---------------------------------------------------------------- selective prediction
def risk_coverage(conf, correct):
    order = np.argsort(-np.asarray(conf), kind="stable")
    err = 1.0 - np.asarray(correct, np.float64)[order]
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n


def aurc(conf, correct) -> float:
    return float(risk_coverage(conf, correct)[1].mean())


def eaurc(conf, correct) -> float:
    """Excess AURC over an oracle that ranks every correct answer first (Geifman et al., 2019)."""
    c = np.asarray(correct, np.float64)
    return aurc(conf, c) - aurc(c, c)


def selective_accuracy(conf, correct, coverage) -> float:
    n = len(conf)
    k = max(1, int(round(coverage * n)))
    top = np.argsort(-np.asarray(conf), kind="stable")[:k]
    return float(np.asarray(correct, np.float64)[top].mean())


def auroc_correct(conf, correct) -> float:
    c = np.asarray(correct, bool)
    if c.all() or (~c).all():
        return float("nan")
    return float(roc_auc_score(c, conf))


def threshold_for_target(conf, correct, target) -> dict:
    """Lowest threshold whose automated slice reaches `target` accuracy on this (calibration) set."""
    conf = np.asarray(conf, np.float64)
    order = np.argsort(-conf, kind="stable")
    cs, cc = conf[order], np.asarray(correct, np.float64)[order]
    run_acc = np.cumsum(cc) / np.arange(1, len(cc) + 1)
    # a threshold must not split tied confidences: only cut where the next value is strictly lower
    cut_ok = np.append(cs[:-1] > cs[1:], True)
    ok = np.where((run_acc >= target) & cut_ok)[0]
    if len(ok) == 0:
        return {"tau": float("inf"), "coverage": 0.0, "accuracy": float("nan")}
    k = ok.max()
    return {"tau": float(cs[k]), "coverage": float((k + 1) / len(cs)), "accuracy": float(run_acc[k])}


def clopper_pearson_lower(successes, n, delta) -> float:
    """One-sided (1 - delta) lower confidence bound on a binomial proportion."""
    return 0.0 if successes == 0 else float(beta.ppf(delta, successes, n - successes + 1))


def threshold_risk_controlled(conf, correct, target, delta=0.05, grid=50) -> dict:
    """Largest-coverage threshold whose automated-slice accuracy is >= target with probability >= 1 - delta.

    Candidates are `grid` quantiles of the calibration confidences (coverage 100% down to 2%). Each candidate
    gets a Clopper-Pearson lower bound at level delta / (number of candidates), so by Bonferroni the guarantee
    holds for the chosen threshold even though it was selected from the grid (Learn-then-Test style).
    """
    conf = np.asarray(conf, np.float64)
    correct = np.asarray(correct, bool)
    cands = np.unique(np.quantile(conf, np.linspace(0.0, 1.0, grid, endpoint=False)))
    best = {"tau": float("inf"), "coverage": 0.0, "accuracy": float("nan"), "lower_bound": float("nan")}
    for t in cands:
        m = conf >= t
        n, s = int(m.sum()), int(correct[m].sum())
        lb = clopper_pearson_lower(s, n, delta / len(cands))
        if lb >= target and n / len(conf) > best["coverage"]:
            best = {"tau": float(t), "coverage": n / len(conf), "accuracy": s / n, "lower_bound": lb}
    return best


def apply_threshold(conf, correct, tau) -> dict:
    m = np.asarray(conf) >= tau
    cov = float(m.mean())
    acc = float(np.asarray(correct, np.float64)[m].mean()) if m.any() else float("nan")
    return {"coverage": cov, "accuracy": acc}


# ---------------------------------------------------------------- out-of-scope
def ood_metrics(conf_id, conf_ood) -> dict:
    """ID = positive. AUROC of confidence for telling in-scope from out-of-scope, and FPR@95TPR:
    the share of out-of-scope inputs that pass a threshold keeping 95% of in-scope inputs."""
    conf_id, conf_ood = np.asarray(conf_id), np.asarray(conf_ood)
    y = np.r_[np.ones(len(conf_id)), np.zeros(len(conf_ood))]
    s = np.r_[conf_id, conf_ood]
    thr = np.quantile(conf_id, 0.05)
    return {"auroc": float(roc_auc_score(y, s)), "fpr95": float((conf_ood >= thr).mean()),
            "mean_conf_id": float(conf_id.mean()), "mean_conf_ood": float(conf_ood.mean())}


# ---------------------------------------------------------------- bootstrap
def bootstrap_indices(n, n_boot, seed) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci_basic(point, samples, alpha=0.05) -> list:
    """Basic (reverse-percentile) bootstrap interval 2*theta - q. Use for biased statistics such as ECE,
    whose bootstrap distribution is shifted upward so the percentile interval can exclude the point estimate."""
    lo, hi = ci(samples, alpha)
    return [float(2 * point - hi), float(2 * point - lo)]


def ci(samples, alpha=0.05) -> list:
    s = np.asarray(samples, np.float64)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return [float("nan"), float("nan")]
    return [float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))]
