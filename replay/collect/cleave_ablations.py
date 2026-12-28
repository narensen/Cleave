#!/usr/bin/env python3
"""Rerun Cleave without its symbol fields, with its Python setting, and with other fusion constants (CPU only).

Same package, query (terms20), limit and file filter as query_forms.py. The other fusion constants are run on
Multi-SWE-bench only, which was not used to tune them.

    python3 collect/cleave_ablations.py TASKS.json REPOS_DIR OUT.jsonl [owner__repo]
"""
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_forms import EXTS, IGNORE, forms, is_test

WEIGHTS = {"0.50/0.50": "0.50,0.50,3.5,25", "0.65/0.35": "0.65,0.35,3.5,25", "0.40/0.60": "0.40,0.60,3.5,25", "ranks only": "0.0,0.0,1.0,60"}


def main(tasks, repos, out, only=None):
    todo = sorted((t for t in json.load(open(tasks)) if only in (None, t["repo"].replace("/", "__"))), key=lambda t: (t["repo"], t["date"]))
    done = {json.loads(l)["instance_id"] for l in open(out)} if Path(out).exists() else set()
    for t in todo:
        if t["iid"] in done: continue
        root = Path(repos) / t["repo"].replace("/", "__"); ext = EXTS[t["lang"]]; q = forms(t["text"])["terms20"]
        subprocess.run(["git", "-C", str(root), "checkout", "-f", "-q", "--detach", t["sha"]], check=True)
        subprocess.run(["cleave", "build", str(root)], check=True, capture_output=True)

        def locate(*extra):
            o = subprocess.run(["cleave", "locate", str(root), q, "--limit", "30", *extra, "--json"], check=True, capture_output=True, text=True).stdout
            return [x["path"] for x in json.loads(o or "[]") if x["path"].endswith(ext) and not is_test(x["path"]) and not any(d in IGNORE for d in x["path"].split("/"))]

        r = {"instance_id": t["iid"], "arms": {a: locate("--ablation", a) for a in ("bm25_only", "no_trigram")}}
        if t["lang"] != "python": r["weights"] = {k: locate("--ablation", "bm25_ast", "--weights", w) for k, w in WEIGHTS.items()}
        with open(out, "a") as f: f.write(json.dumps(r, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
