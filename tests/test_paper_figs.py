"""Fig 2 on a tiny fabricated results tree."""
import json

from trustgate import paper_figs


def _mk(root, group, name, refit, shipped=1.0, elic="scores"):
    d = root / group / name
    (d / "metrics").mkdir(parents=True)
    (d / "predictions").mkdir(parents=True)
    (d / "metrics" / "metrics.json").write_text(json.dumps({"temperatures": {"raw": 1.0, "shipped": shipped, "refit": refit}}))
    (d / "predictions" / "meta.json").write_text(json.dumps({"model": {"backend": "x", "elicitation": elic}}))


def test_fig2(tmp_path):
    r = tmp_path / "results"
    _mk(r, "01_clinc150_laya", "clinc150_domain__laya_en", 0.56)
    _mk(r, "01_clinc150_laya", "clinc150_domain__laya_en__labels_only", 1.40)
    _mk(r, "01_clinc150_laya", "clinc150_domain__laya_en_bf16", 0.56)             # excluded (precision duplicate)
    _mk(r, "02_banking77_laya", "banking77__laya_en", 1.96, shipped=0.5)            # K = 77
    _mk(r, "03_massive_laya", "massive_scenario__laya_multi__km-KH", 3.8)
    _mk(r, "04_clinc150_qwen3", "clinc150_domain__qwen3_8b", 4.47)
    _mk(r, "04_clinc150_qwen3", "clinc150_domain__qwen3_8b__verbalized", 3.0, elic="verbalized")   # excluded
    df = paper_figs.run(str(r))
    assert len(df) == 5
    k77 = df[df["label"] == "K = 77"].iloc[0]
    assert abs(k77["correction"] - 3.92) < 1e-9 and k77["direction"] == "over-confident"
    assert (df[df["label"] == "labels only"]["direction"] == "over-confident").all()
    assert (r / "07_comparison" / "paper_figures" / "fig2_temperature_direction.png").exists()
