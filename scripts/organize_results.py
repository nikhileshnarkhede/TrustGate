"""One-time move of the old flat results/ layout into study groups (results/<group>/...).

    python scripts/organize_results.py            # show the plan, move nothing
    python scripts/organize_results.py --apply    # move folders, then rebuild results/README.md

Summary folders are renamed sweep_* -> _sweep_* and positions_* -> _positions_* so they sort first
inside their group. Unknown folders are left where they are and listed.
"""
import argparse
import fnmatch
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXPERIMENTS = [
    ("00_setup", ["smoke_mock*", "llm_smoke*", "contamination"]),
    ("01_clinc150_laya", ["clinc150_domain__laya_en*"]),
    ("02_banking77_laya", ["banking77__laya_en*"]),
    ("03_massive_laya", ["massive_scenario__laya_multi*"]),
    ("04_clinc150_qwen3", ["clinc150_domain__qwen3_8b*"]),
    ("05_banking77_qwen3", ["banking77__qwen3_8b*"]),
    ("06_massive_qwen3", ["massive_scenario__qwen3_8b*"]),
]
SUMMARIES = {
    "sweep_smoke_mock": "00_setup", "sweep_llm_smoke": "00_setup",
    "sweep_clinc150_prompt": "01_clinc150_laya", "sweep_clinc150_order": "01_clinc150_laya",
    "positions_clinc150_order": "01_clinc150_laya",
    "sweep_banking77_cardinality": "02_banking77_laya",
    "sweep_massive_languages": "03_massive_laya",
    "sweep_llm_clinc150": "04_clinc150_qwen3", "positions_llm_clinc150": "04_clinc150_qwen3",
    "sweep_llm_banking77": "05_banking77_qwen3",
    "sweep_llm_massive": "06_massive_qwen3",
}
GROUPS = {g for g, _ in EXPERIMENTS}


def plan(results: Path):
    moves, unknown = [], []
    for p in sorted(results.iterdir()):
        if not p.is_dir() or p.name in GROUPS:
            continue
        if p.name in SUMMARIES:
            moves.append((p, results / SUMMARIES[p.name] / f"_{p.name}"))
            continue
        group = next((g for g, pats in EXPERIMENTS if any(fnmatch.fnmatch(p.name, pt) for pt in pats)), None)
        if group:
            moves.append((p, results / group / p.name))
        else:
            unknown.append(p)
    return moves, unknown


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args(argv)
    results = Path(args.results)
    moves, unknown = plan(results)
    for src, dst in moves:
        clash = " (SKIP: destination exists)" if dst.exists() else ""
        print(f"{src.relative_to(results)}  ->  {dst.relative_to(results)}{clash}")
    for p in unknown:
        print(f"left in place (unknown): {p.name}")
    if not args.apply:
        print(f"\n{len(moves)} folders would move. Re-run with --apply to move them.")
        return
    n = 0
    for src, dst in moves:
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        n += 1
    from trustgate.report import _write_index
    _write_index({"results_dir": str(results)})
    print(f"\nmoved {n} folders; rebuilt {results / 'README.md'}")


if __name__ == "__main__":
    main()
