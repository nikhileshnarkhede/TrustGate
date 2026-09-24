"""Sweep machinery end to end on the mock tier."""
import yaml

from trustgate import sweep
from trustgate.config import ROOT


def test_smoke_sweep(tmp_path):
    base = yaml.safe_load((ROOT / "configs/smoke_mock.yaml").read_text())
    base["results_dir"], base["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    base["audit"]["bootstrap"] = 30
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    sw = yaml.safe_load((ROOT / "configs/sweeps/smoke_mock.yaml").read_text())
    sw["base"] = str(tmp_path / "base.yaml")
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(sw))
    df = sweep.run(tmp_path / "sweep.yaml")
    assert list(df["variant"]) == ["base", "labels_only", "shuffle_1"]
    out = tmp_path / "results" / "00_setup" / "_sweep_smoke_mock"
    assert (out / "REPORT.md").exists() and (out / "figures" / "fig_sweep_summary.png").exists()


def test_positions_on_mock_sweep(tmp_path):
    from trustgate import positions
    base = yaml.safe_load((ROOT / "configs/smoke_mock.yaml").read_text())
    base["results_dir"], base["data_dir"] = str(tmp_path / "results"), str(tmp_path / "data")
    base["audit"]["bootstrap"] = 20
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    sw = {"name": "order", "base": str(tmp_path / "base.yaml"), "common": {"predict_splits": ["calib", "test"]},
          "variants": {"base": {}, "s1": {"question_order_seed": 1}, "s2": {"question_order_seed": 2}}}
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(sw))
    sweep.run(tmp_path / "sweep.yaml")
    S = positions.run(tmp_path / "sweep.yaml")
    assert S["n_orders"] == 3 and 0 <= S["all_orders_agree"] <= 1
    assert (tmp_path / "results" / "00_setup" / "_positions_order" / "figures" / "fig_position_share.png").exists()
