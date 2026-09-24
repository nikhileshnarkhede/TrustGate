"""Loaders on the real raw files; skipped when the data is not downloaded."""
import pytest

from trustgate.config import ROOT, load_config
from trustgate.data import load_split, prepare


def _cfg(path, tmp_path, **ds):
    cfg = load_config(path)
    cfg["dataset"].update(ds)
    cfg["dataset"]["task"] = "test_" + cfg["dataset"]["task"]
    cfg["data_dir"] = str(ROOT / "data")
    return cfg


@pytest.mark.skipif(not (ROOT / "data/raw/banking77/train.csv").exists(), reason="Banking77 not downloaded")
def test_banking77_subset(tmp_path):
    cfg = _cfg("configs/banking77_laya_en.yaml", tmp_path, n_labels=10, label_seed=0)
    info = prepare(cfg)
    assert len(info["labels"]) == 10 and info["counts"]["ood_test"] > 0
    test = load_split(cfg, "test")
    assert {r["label"] for r in test} == set(info["labels"]) and all(0 <= r["y"] < 10 for r in test)


@pytest.mark.skipif(not (ROOT / "data/raw/massive/1.0/data/en-US.jsonl").exists(), reason="MASSIVE not downloaded")
def test_massive_en(tmp_path):
    cfg = _cfg("configs/massive_laya_multi.yaml", tmp_path)
    info = prepare(cfg)
    assert info["counts"]["test"] == 2974 and info["counts"]["calib"] == 2033
