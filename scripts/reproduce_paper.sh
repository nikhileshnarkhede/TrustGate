#!/usr/bin/env bash
# Reproduce every result in the paper, in order (Linux / macOS). Run from the project root after setup.
#   bash scripts/reproduce_paper.sh
# Every step is resumable: experiments whose predictions already exist are re-audited, not re-run.
set -uo pipefail
T="python -m trustgate"

# 0. Checks
python -m pytest -q
$T contamination

# 1. Laya audit (RQ1, RQ4, position bias)
$T sweep --config configs/sweeps/clinc150_prompt.yaml
$T sweep --config configs/sweeps/clinc150_order.yaml
$T positions --config configs/sweeps/clinc150_order.yaml
$T sweep --config configs/sweeps/banking77_cardinality.yaml
$T sweep --config configs/sweeps/massive_languages.yaml

# 2. Qwen3-8B on the same items (RQ2), including derived self-consistency
$T sweep --config configs/sweeps/llm_clinc150.yaml
$T positions --config configs/sweeps/llm_clinc150.yaml
$T derive-sc --config configs/llm/clinc150_qwen3.yaml --samples 3 5 10
$T sweep --config configs/sweeps/llm_banking77.yaml
$T derive-sc --config configs/llm/banking77_qwen3.yaml \
    --experiments banking77__qwen3_8b banking77__qwen3_8b__k77_scores --samples 3 5 10
$T sweep --config configs/sweeps/llm_massive.yaml
$T derive-sc --config configs/llm/massive_qwen3.yaml \
    --experiments massive_scenario__qwen3_8b massive_scenario__qwen3_8b__de-DE \
                  massive_scenario__qwen3_8b__hi-IN massive_scenario__qwen3_8b__km-KH --samples 3 5 10

# 3. Paper tables and figures (RQ2, RQ3); no model runs
$T compare --config configs/compare/laya_vs_qwen3.yaml
$T cascade --config configs/compare/laya_vs_qwen3.yaml
$T paper-figs

echo "Done. Paper tables and figures: results/07_comparison/"
