import numpy as np
import pytest

from trustgate.auditor import metrics as M
from trustgate.auditor.calibrate import fit_temperature


def _calibrated(n=20000, k=5, seed=0):
    """Labels drawn from the model's own probabilities: calibrated by construction."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2, (n, k))
    p = M.probs_from_logits(logits)
    y = np.array([rng.choice(k, p=row) for row in p])
    return logits, p, y


def test_ece_near_zero_when_calibrated():
    _, p, y = _calibrated()
    conf, correct = p.max(1), p.argmax(1) == y
    assert M.ece(conf, correct) < 0.02
    assert M.ece(conf, correct, scheme="mass") < 0.02


def test_ece_detects_overconfidence():
    logits, _, y = _calibrated()
    p_sharp = M.probs_from_logits(logits, temperature=0.3)
    assert M.ece(p_sharp.max(1), p_sharp.argmax(1) == y) > 0.05


def test_temperature_recovers_known_scale():
    logits, _, y = _calibrated()
    assert fit_temperature(logits / 2.5, y) == pytest.approx(1 / 2.5, rel=0.08)


def test_oracle_aurc_is_optimal():
    rng = np.random.default_rng(1)
    correct = rng.random(5000) < 0.8
    assert M.eaurc(correct.astype(float), correct) == pytest.approx(0.0, abs=1e-12)
    assert M.eaurc(rng.random(5000), correct) > 0


def test_threshold_meets_target_on_same_set():
    rng = np.random.default_rng(2)
    conf = rng.random(4000)
    correct = rng.random(4000) < conf
    th = M.threshold_for_target(conf, correct, 0.9)
    ap = M.apply_threshold(conf, correct, th["tau"])
    assert ap["accuracy"] >= 0.9 and ap["coverage"] == pytest.approx(th["coverage"])


def test_threshold_unreachable_automates_nothing():
    conf, correct = np.full(100, 0.5), np.zeros(100, bool)
    th = M.threshold_for_target(conf, correct, 0.95)
    assert th["coverage"] == 0.0 and np.isinf(th["tau"])


def test_ood_metrics_separable():
    r = M.ood_metrics(np.full(100, 0.9) + np.linspace(0, 0.05, 100), np.full(100, 0.3))
    assert r["auroc"] == 1.0 and r["fpr95"] == 0.0


def test_signals_ranges():
    _, p, _ = _calibrated(n=500)
    s = M.signals(p)
    assert set(s) == {"max_prob", "margin", "laya_confidence"}
    for v in s.values():
        assert (v >= 0).all() and (v <= 1 + 1e-9).all()


def test_debiased_ece_and_basic_ci():
    _, p, y = _calibrated(n=3000)
    conf, correct = p.max(1), p.argmax(1) == y
    assert M.ece_l2_debiased(conf, correct) < M.ece(conf, correct) + 1e-9
    lo, hi = M.ci_basic(0.02, np.array([0.03, 0.04, 0.05, 0.06]))
    assert lo <= 0.02 <= hi or hi < 0.02          # basic interval shifts down for an upward-biased statistic


def test_risk_controlled_threshold_is_conservative():
    rng = np.random.default_rng(3)
    conf = rng.random(4000)
    correct = rng.random(4000) < conf
    pt = M.threshold_for_target(conf, correct, 0.9)
    rc = M.threshold_risk_controlled(conf, correct, 0.9, delta=0.05, grid=50)
    assert rc["coverage"] <= pt["coverage"] and rc["lower_bound"] >= 0.9
