"""End-to-end run on synthetic data with the mock tier (no GPU, no network)."""
import json

from trustgate.config import load_config
from trustgate.pipeline import STAGES


def test_smoke_pipeline(tmp_path):
    cfg = load_config("configs/smoke_mock.yaml")
    cfg["results_dir"], cfg["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    cfg["audit"]["bootstrap"] = 50
    for s in STAGES:
        STAGES[s](cfg)
    exp = tmp_path / "results" / "00_setup" / "smoke_mock"
    R = json.loads((exp / "metrics" / "metrics.json").read_text())
    assert R["temperatures"]["refit"] > 1.0          # mock is over-confident, refit must soften
    assert R["calibration"]["refit"]["ece"]["value"] < R["calibration"]["raw"]["ece"]["value"]
    for name in ("fig_reliability", "fig_accuracy_coverage", "fig_ood_confidence", "fig_confusion"):
        assert (exp / "figures" / f"{name}.png").exists()
    assert (exp / "REPORT.md").exists() and (tmp_path / "results" / "README.md").exists()


def test_max_items_subsample(tmp_path):
    cfg = load_config("configs/smoke_mock.yaml")
    cfg["results_dir"], cfg["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    cfg["dataset"]["max_items"] = {"test": 100}
    cfg["audit"]["bootstrap"] = 20
    for s in ("prepare", "predict"):
        STAGES[s](cfg)
    import numpy as np
    z = np.load(tmp_path / "results" / "00_setup" / "smoke_mock" / "predictions" / "test.npz")
    assert len(z["y"]) == 100 and len(set(z["ids"])) == 100


def test_derive_sc_from_scores(tmp_path):
    import json
    import yaml
    from trustgate import sc_derive
    cfg = yaml.safe_load(open("configs/smoke_mock.yaml"))
    cfg["results_dir"], cfg["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    cfg["audit"]["bootstrap"] = 20
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    c = load_config(str(tmp_path / "c.yaml"))
    for s in ("prepare", "predict"):
        STAGES[s](c)
    names = sc_derive.run(str(tmp_path / "c.yaml"), samples=[3, 10])
    assert names == ["smoke_mock__sc3", "smoke_mock__sc10"]
    R = json.loads((tmp_path / "results" / "00_setup" / "smoke_mock__sc10" / "metrics" / "metrics.json").read_text())
    assert 0 < R["calibration"]["raw"]["accuracy"]["value"] <= 1
