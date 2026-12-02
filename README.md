# TrustGate

[![arXiv](https://img.shields.io/badge/arXiv-2612.00235-b31b1b.svg)](https://arxiv.org/abs/2612.00235)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24692723.svg)](https://doi.org/10.5281/zenodo.24692723)

Paper: [Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage](https://arxiv.org/abs/2612.00235) (arXiv:2612.00235).

**Automate only what you have measured you can trust.**

TrustGate is an independent audit of confidence in *System One* decision models: fast, non-autoregressive
classifiers that return a probability for each option. It audits **Laya** (an open, RLCD-trained decision
model), compares it with an open LLM (**Qwen3-8B**) on the same items, and evaluates a confidence-gated
triage cascade: fast model first, LLM for what it defers, human for the rest.

Everything runs locally on one 8 GB consumer GPU with open weights. Total API cost: $0.

## Findings in brief

Numbers are from `results/07_comparison/` (matched items, paired bootstrap CIs).

1. **Laya's miscalibration direction is not a model property.** As shipped it is under-confident on CLINC150
   (15 of 16 configurations), over-confident on Banking77 (6 of 7) and MASSIVE (11 of 11), and flips with prompt
   wording. Its shipped temperatures over-soften at 3 to 5 options and double the over-confidence at 11+ options.
2. **Decisions are fragile.** Only 28% of CLINC150 items keep the same prediction across 11 option orders (the model
   favours the last option); accuracy falls from 0.79 to 0.46 when 40+ options push each option to 4 tokens.
3. **Silent failure under shift.** On Khmer, Laya is 17% accurate with about 69% confidence; after recalibration
   it is well calibrated but useless (AUROC 0.60, nothing certifiable).
4. **Qwen3-8B (exact option scores) is 6 to 34 points more accurate and ranks better in 6 of 7 datasets**
   (significant; the seventh is positive but within noise), and it is
   over-confident in all 9 configurations (predictable, fixable), but 10 to 26x slower.
5. **Verbalized confidence ranks worse than Laya** (4 of the 5 datasets where it was measured; Khmer not significant);
   **self-consistency has the best ECE and the worst ranking**, and
   cannot certify any automation. ECE alone is a misleading measure of usable confidence.
6. **The cascade saves 11 to 49% of LLM compute where the fast model is competent**, and nothing where it is not.
   Risk-controlled thresholds cut out-of-scope leakage from 47% to 16% in the worst case.

## Install

Python 3.10+. A CUDA GPU is needed only for the Laya and LLM runs; tests, analysis and figures run on CPU.

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1     Linux/macOS: source venv/bin/activate
pip install -r requirements.txt          # CUDA 12.6 torch, laya==0.3.10, transformers, bitsandbytes
python -m pytest -q                      # 26 tests, CPU only
```

Analysis only (no models): `pip install -e ".[dev]"`.

## Data

| Dataset | License | How it is obtained |
|---|---|---|
| CLINC150 (Larson et al., 2019) | CC BY 3.0 | Downloaded automatically, sha256-pinned |
| Banking77 (Casanueva et al., 2020) | CC BY 4.0 | Put `train.csv`, `test.csv`, `categories.json` from [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) in `data/raw/banking77/` (checksums verified) |
| MASSIVE 1.0 (FitzGerald et al., 2022) | CC BY 4.0 | Extract `amazon-massive-dataset-1.0.tar.gz` ([link](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz)) into `data/raw/massive/` |

Splits are frozen and seeded; `data/` is never committed.

## Reproduce the paper

One command, resumable (about 7 to 9 hours on an RTX 4060 Laptop GPU):

```bash
powershell -ExecutionPolicy Bypass -File scripts\reproduce_paper.ps1     # Windows
bash scripts/reproduce_paper.sh                                           # Linux / macOS
```

Or step by step:

| Step | Command | Output |
|---|---|---|
| Contamination check | `python -m trustgate contamination` | `results/00_setup/contamination/` |
| Laya, CLINC150 prompts / orders | `python -m trustgate sweep --config configs/sweeps/clinc150_prompt.yaml` (and `clinc150_order.yaml`) | `results/01_clinc150_laya/` |
| Position bias | `python -m trustgate positions --config configs/sweeps/clinc150_order.yaml` | `results/01_clinc150_laya/_positions_*` |
| Laya, Banking77 K = 5..77 | `python -m trustgate sweep --config configs/sweeps/banking77_cardinality.yaml` | `results/02_banking77_laya/` |
| Laya, MASSIVE 11 languages | `python -m trustgate sweep --config configs/sweeps/massive_languages.yaml` | `results/03_massive_laya/` |
| Qwen3-8B, all datasets | `scripts/run_llm.ps1` | `results/04_*` to `06_*` |
| Matched comparison | `python -m trustgate compare --config configs/compare/laya_vs_qwen3.yaml` | `results/07_comparison/compare_*` |
| Cascade | `python -m trustgate cascade --config configs/compare/laya_vs_qwen3.yaml` | `results/07_comparison/cascade_*` |
| Paper figures | `python -m trustgate paper-figs` | `results/07_comparison/paper_figures/` |

The full per-experiment results (raw logits, reports, figures) are published as a release archive
(`scripts/pack_results.py`); the repository tracks the paper tables, figures and sweep summaries.

## Method notes

- **Exact outputs.** Laya's public API rounds probabilities to 4 decimals and applies its own temperature, so
  TrustGate reads raw logits through the internal steps `predict_batch` uses (`laya==0.3.10`, pinned). A parity
  check against the public API runs on every job (observed max difference 5e-5, the rounding). fp32 throughout.
- **LLM scoring.** Qwen3-8B (4-bit NF4) is scored exactly: P(option id | prompt) over prefix-free ids (A..Z, or
  zero-padded 01..77), through a token trie. Verbalized confidence is parsed from `<id> | <0-100>`.
  Self-consistency is derived from the exact scores (n = 3, 5, 10 draws), the n-sample limit of temperature-1
  sampling from the scored prompt.
- **Evaluation.** Temperatures and thresholds are fit on a calibration split only; test is report-only. Methods are
  compared on the item ids they share, with paired bootstrap CIs (percentile for accuracy and AUROC, basic
  bootstrap for ECE, which is biased upward), plus a debiased L2 calibration error (Kumar et al., 2019).
- **Risk-controlled thresholds.** Clopper-Pearson lower bound, Bonferroni over a 50-point threshold grid (and over
  the two cascade tiers), so the target accuracy holds with probability >= 1 - delta.
- **Contamination.** Laya's declared training data is checked against its repository
  (`configs/contamination.yaml`); a train-vs-test membership probe tests undeclared datasets.

## Repository layout

```
configs/            experiments, sweeps, question prompts, comparison, contamination declarations
src/trustgate/
  data/             CLINC150, Banking77, MASSIVE, synthetic loaders -> frozen splits
  tiers/            Laya (raw logits), Qwen/HF LLM (exact scores, verbalized), mock (tests)
  auditor/          calibration and selective-prediction metrics, temperature scaling, figures
  pipeline.py       prepare -> predict -> audit -> plots -> report
  sweep.py          sensitivity sweeps        positions.py   option-position bias
  sc_derive.py      derived self-consistency  compare.py     matched cross-model tables
  cascade.py        confidence-gated cascade  paper_figs.py  paper figures
scripts/            reproduce_paper.{ps1,sh}, run_llm.ps1, pack_results.py, organize_results.py
tests/              26 CPU tests (metrics, mock end-to-end, sweeps, compare, cascade, figures)
results/            00_setup, 01-03 Laya, 04-06 Qwen3-8B, 07_comparison (paper tables and figures)
```

## Known issues

- **Windows, 8 GB GPUs.** When VRAM overflows, Windows spills silently into system memory (5 to 20x slower, same
  numbers). Laya runs guard against CPU fallback; the Banking77 K = 77 LLM runs were affected (latency only). Lower
  `gen_batch_size` if generation slows down.
- **Hugging Face cache on Windows** warns about symlinks; harmless. Set `HF_HOME` to a drive with ~20 GB free.
- Latencies are relative, from one GPU, and labelled `p50` (measured single query) or `thr` (throughput).

## License and citation

Code: MIT (see `LICENSE`). Datasets and models keep their own licenses (CLINC150 CC BY 3.0; Banking77 and
MASSIVE CC BY 4.0; Laya and Qwen3 Apache 2.0). If you use TrustGate, please cite the paper and the archived code (also in `CITATION.cff`).

Paper: [arXiv:2612.00235](https://arxiv.org/abs/2612.00235)

```bibtex
@misc{narkhede2026confident,
  author        = {Narkhede, Nikhilesh},
  title         = {Confident, Not Calibrated: Auditing System-One Decision Models and {LLMs} for Automated Triage},
  year          = {2026},
  eprint        = {2612.00235},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.00235}
}
```

Archived release (code and full results): [doi:10.5281/zenodo.24692723](https://doi.org/10.5281/zenodo.24692723)

```bibtex
@misc{narkhede2026trustgate,
  author       = {Narkhede, Nikhilesh},
  title        = {{TrustGate}: calibration audit and confidence-gated triage for System One decision models},
  year         = {2026},
  publisher    = {Zenodo},
  note         = {Software, version 0.1.0},
  doi          = {10.5281/zenodo.24692723},
  howpublished = {\url{https://doi.org/10.5281/zenodo.24692723}}
}
```
