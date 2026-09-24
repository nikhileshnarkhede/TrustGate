"""Pack the full results tree (every experiment, raw logits included) into one zip for a GitHub Release or
Zenodo deposit. The git repo itself only tracks the paper tables, figures and sweep summaries.

    python scripts/pack_results.py            # -> dist/trustgate_results_<YYYY-MM-DD>.zip
"""
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"00_setup"}                       # smoke tests and dry runs: not paper results


def main():
    results = ROOT / "results"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"trustgate_results_{date.today().isoformat()}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(results.rglob("*")):
            rel = p.relative_to(results)
            if p.is_file() and rel.parts[0] not in SKIP:
                z.write(p, Path("results") / rel)
                n += 1
    print(f"{n} files -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
