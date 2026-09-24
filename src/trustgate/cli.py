"""Command line.

    python -m trustgate run --config configs/clinc150_laya_en.yaml
    python -m trustgate run --config configs/clinc150_laya_en.yaml --stages audit plots report
    python -m trustgate contamination
    python -m trustgate sweep --config configs/sweeps/clinc150_prompt.yaml
    python -m trustgate positions --config configs/sweeps/clinc150_order.yaml
    python -m trustgate derive-sc --config configs/llm/clinc150_qwen3.yaml --samples 3 5 10
    python -m trustgate compare --config configs/compare/laya_vs_qwen3.yaml
    python -m trustgate cascade --config configs/compare/laya_vs_qwen3.yaml
    python -m trustgate paper-figs
"""
import argparse
import sys

from .config import load_config
from .pipeline import STAGES


def main(argv=None):
    # show progress immediately even when output is piped (Tee-Object, log files)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(prog="trustgate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run pipeline stages for one experiment config")
    r.add_argument("--config", required=True)
    r.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    c = sub.add_parser("contamination", help="check Laya's declared training overlap")
    c.add_argument("--config", default="configs/contamination.yaml")
    w = sub.add_parser("sweep", help="run a sensitivity sweep (several variants of one experiment)")
    w.add_argument("--config", required=True)
    w.add_argument("--force", action="store_true", help="recompute predictions that already exist")
    o = sub.add_parser("positions", help="option-position bias from an order-only sweep (no model run)")
    o.add_argument("--config", required=True)
    d = sub.add_parser("derive-sc", help="self-consistency from saved exact scores (no model run)")
    d.add_argument("--config", required=True)
    d.add_argument("--experiments", nargs="+", default=None, help="scores experiments (default: the config's)")
    d.add_argument("--samples", nargs="+", type=int, default=[3, 5, 10])
    for cmd, desc in (("compare", "methods side by side on matched items (no model run)"),
                      ("cascade", "fast model -> LLM -> human cascade on matched items (no model run)")):
        sp = sub.add_parser(cmd, help=desc)
        sp.add_argument("--config", required=True)
    pf = sub.add_parser("paper-figs", help="paper figures from saved results (no model run)")
    pf.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cfg = load_config(args.config)
        for s in args.stages:
            STAGES[s](cfg)
    elif args.cmd == "paper-figs":
        from .paper_figs import run
        run(args.results)
    elif args.cmd == "compare":
        from .compare import run
        run(args.config)
    elif args.cmd == "cascade":
        from .cascade import run
        run(args.config)
    elif args.cmd == "derive-sc":
        from .sc_derive import run
        run(args.config, args.experiments, args.samples)
    elif args.cmd == "positions":
        from .positions import run
        run(args.config)
    elif args.cmd == "sweep":
        from .sweep import run
        run(args.config, force=args.force)
    else:
        from .contamination import run
        run(args.config)


if __name__ == "__main__":
    main()
