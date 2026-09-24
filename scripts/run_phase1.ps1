# Phase 1: install check, contamination check, CLINC150 calibration audit of Laya (English).
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1
$ErrorActionPreference = "Stop"

Write-Host "== 1/4 unit tests"
python -m pytest -q

Write-Host "== 2/4 offline smoke run (mock model, synthetic data)"
python -m trustgate run --config configs/smoke_mock.yaml

Write-Host "== 3/4 Laya training-overlap check"
python -m trustgate contamination

Write-Host "== 4/4 CLINC150 domain audit with Laya (downloads data + checkpoint on first run)"
python -m trustgate run --config configs/clinc150_laya_en.yaml

Write-Host "Done. Open results\clinc150_domain__laya_en\REPORT.md"
