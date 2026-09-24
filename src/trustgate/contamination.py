"""Training-overlap check for Laya: verify declared evidence lines and scan for dataset mentions."""
import json
from datetime import datetime, timezone

import requests

from .config import load_yaml, resolve


def run(config_path="configs/contamination.yaml", results_dir="results"):
    c = load_yaml(config_path)
    base = f"https://raw.githubusercontent.com/{c['source_repo']}/{c['ref']}/"
    texts = {}
    for fn in c["files"]:
        r = requests.get(base + fn, timeout=60)
        texts[fn] = r.text if r.ok else ""
    out = {"source": base, "checked_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for name, d in c["datasets"].items():
        hits = {fn: sum(t.lower().count(k.lower()) for k in d.get("keywords", [])) for fn, t in texts.items()}
        ev_ok = None
        if d.get("evidence"):
            ev_ok = d["evidence"] in texts.get(d.get("evidence_file", ""), "")
        out["datasets"][name] = {"status": d["status"], "evidence_found": ev_ok,
                                 "keyword_hits": hits, "note": d.get("note", ""),
                                 "evidence": d.get("evidence"), "evidence_file": d.get("evidence_file")}
    od = resolve(results_dir) / "00_setup" / "contamination"
    od.mkdir(parents=True, exist_ok=True)
    (od / "laya_overlap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# Laya training-data overlap", "", f"Source: {base} (checked {out['checked_utc']})", "",
             "| dataset | declared status | evidence still in repo | keyword hits | note |", "|---|---|---|---|---|"]
    for name, d in out["datasets"].items():
        ev = {None: "n/a", True: "yes", False: "NO (re-check)"}[d["evidence_found"]]
        lines.append(f"| {name} | {d['status']} | {ev} | {sum(d['keyword_hits'].values())} | {d['note']} |")
    lines += ["", "Use only `declared_held_out` or empirically clean (membership probe) datasets as zero-shot evidence."]
    (od / "laya_overlap.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[contamination] -> {od}")
    return out
