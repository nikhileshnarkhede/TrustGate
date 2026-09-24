# Reproduce every result in the paper, in order. Run from the project root after setup (see README).
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce_paper.ps1
# Roughly 7 to 9 hours on one RTX 4060 Laptop GPU (8 GB): about 3 h for Laya, 4 to 5 h for Qwen3-8B.
# Every step is resumable: experiments whose predictions already exist are re-audited, not re-run.

# 0. Checks
python -m pytest -q
python -m trustgate contamination

# 1. Laya audit (RQ1, RQ4, position bias)
python -m trustgate sweep --config configs/sweeps/clinc150_prompt.yaml
python -m trustgate sweep --config configs/sweeps/clinc150_order.yaml
python -m trustgate positions --config configs/sweeps/clinc150_order.yaml
python -m trustgate sweep --config configs/sweeps/banking77_cardinality.yaml
python -m trustgate sweep --config configs/sweeps/massive_languages.yaml

# 2. Qwen3-8B on the same items (RQ2), including derived self-consistency
powershell -ExecutionPolicy Bypass -File scripts\run_llm.ps1

# 3. Paper tables and figures (RQ2, RQ3); no model runs
python -m trustgate compare --config configs/compare/laya_vs_qwen3.yaml
python -m trustgate cascade --config configs/compare/laya_vs_qwen3.yaml
python -m trustgate paper-figs

Write-Host "Done. Paper tables and figures: results\07_comparison\"
