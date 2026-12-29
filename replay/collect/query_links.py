#!/usr/bin/env python3
"""What web addresses in an issue do to the selected query terms (CPU only).

    python3 collect/query_links.py TASKS.json REPOS_DIR OUT.jsonl

Reports in vuejs/core link to an online demo whose address encodes the code, so pieces of that address look like identifiers.
For every issue this counts the selected terms that occur only inside web addresses. For vuejs/core it also ranks the files with
Cleave and BM25 after removing the addresses from the text. Arguments and requirements are those of query_forms.py.
"""
import json, re, sys, tempfile
from pathlib import Path

import query_forms

LINK = re.compile(r"https?://\S+")


def main(tasks, repos, out):
    T = json.load(open(tasks)); recs = {}
    for t in T:
        sel = query_forms.forms(t["text"])["terms20"].split(); rest = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", LINK.sub(" ", t["text"])))
        recs[t["iid"]] = {"instance_id": t["iid"], "terms": len(sel), "terms_only_in_links": sum(x not in rest for x in sel)}
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "tasks.json", Path(d) / "out.jsonl"
        a.write_text(json.dumps([{**t, "text": LINK.sub(" ", t["text"])} for t in T if t["repo"] == "vuejs/core"]))
        query_forms.main(a, repos, b)
        for r in map(json.loads, b.read_text().splitlines()): recs[r["instance_id"]]["no_links"] = {"cleave": r["cleave"], "bm25": r["bm25"]}
    with open(out, "w") as f: f.writelines(json.dumps(r) + "\n" for r in recs.values())


if __name__ == "__main__":
    main(*sys.argv[1:])
