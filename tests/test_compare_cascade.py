"""compare + cascade on two mock experiments that share (a subset of) item ids."""
import yaml

from trustgate import cascade, compare
from trustgate.config import load_config
from trustgate.pipeline import STAGES


def _run(tmp_path, name, acc, max_items=None):
    cfg = load_config("configs/smoke_mock.yaml")
    cfg["results_dir"], cfg["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    cfg["experiment"], cfg["model"]["mock_accuracy"], cfg["audit"]["bootstrap"] = name, acc, 20
    if max_items:
        cfg["dataset"]["max_items"] = max_items
    for s in ("prepare", "predict"):
        STAGES[s](cfg)


def test_compare_and_cascade(tmp_path):
    _run(tmp_path, "fast", 0.75)
    _run(tmp_path, "slow", 0.92, max_items={"calib": 300, "test": 400, "ood_test": 100})
    C = {"name": "t", "group": "07_comparison", "results_dir": str(tmp_path / "results"), "seed": 1,
         "audit": {"ece_bins": 15, "bootstrap": 30, "target_accuracy": [0.9], "risk_delta": 0.05, "threshold_grid": 20},
         "datasets": {"mock": {"methods": {"Fast": "00_setup/fast", "Slow": "00_setup/slow"},
                               "cascade": ["Fast", "Slow"]}}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(C))
    df, dd = compare.run(tmp_path / "c.yaml")
    assert set(df["n_test"]) == {400} and len(dd) == 1
    ops, curves = cascade.run(tmp_path / "c.yaml", targets=[0.85, 0.9])
    casc = ops[(ops["policy"] == "cascade") & (ops["threshold"] == "point")].iloc[0]
    assert abs(casc["tier1_share"] + casc["tier2_share"] + casc["human_share"] - 1) < 1e-9
    out = tmp_path / "results" / "07_comparison"
    assert (out / "compare_t" / "REPORT.md").exists() and (out / "cascade_t" / "figures" / "fig_cascade_mock.png").exists()
