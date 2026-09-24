# RQ2: Qwen3-8B (local, 4-bit) on CLINC150, Banking77 and MASSIVE, then derived self-consistency.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\run_llm.ps1
# Expected: roughly 4 to 5 hours on an RTX 4060 laptop GPU. Each step keeps going if an earlier one fails;
# check the logs afterwards. Re-running skips experiments whose predictions already exist.

python -m trustgate sweep --config configs/sweeps/llm_clinc150.yaml *>&1 | Tee-Object logs_llm_clinc.txt
python -m trustgate positions --config configs/sweeps/llm_clinc150.yaml *>&1 | Tee-Object -Append logs_llm_clinc.txt
python -m trustgate derive-sc --config configs/llm/clinc150_qwen3.yaml --samples 3 5 10 *>&1 | Tee-Object -Append logs_llm_clinc.txt

python -m trustgate sweep --config configs/sweeps/llm_banking77.yaml *>&1 | Tee-Object logs_llm_b77.txt
python -m trustgate derive-sc --config configs/llm/banking77_qwen3.yaml --experiments banking77__qwen3_8b banking77__qwen3_8b__k77_scores --samples 3 5 10 *>&1 | Tee-Object -Append logs_llm_b77.txt

python -m trustgate sweep --config configs/sweeps/llm_massive.yaml *>&1 | Tee-Object logs_llm_massive.txt
python -m trustgate derive-sc --config configs/llm/massive_qwen3.yaml --experiments massive_scenario__qwen3_8b massive_scenario__qwen3_8b__de-DE massive_scenario__qwen3_8b__hi-IN massive_scenario__qwen3_8b__km-KH --samples 3 5 10 *>&1 | Tee-Object -Append logs_llm_massive.txt

Write-Host "Done. See results\README.md; comparisons are in results\04_clinc150_qwen3, 05_banking77_qwen3, 06_massive_qwen3 (_sweep_* and _positions_* folders)"
