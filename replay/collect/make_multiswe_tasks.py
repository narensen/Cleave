#!/usr/bin/env python3
"""Turn the Multi-SWE-bench files into the task format of semble_rankings.py and query_forms.py.

    python collect/make_multiswe_tasks.py DATASET_DIR REPOS_DIR CLEAVE_TOP30.jsonl OUT.json

DATASET_DIR holds <language>__<org>__<repo>_dataset.jsonl from ByteDance-Seed/Multi-SWE-bench. Keeps the 150 issues of the
replay logs, with the gold files already in them. The issue text is built as in collect/cpu_multiswe.py.
"""
import json, subprocess, sys
from pathlib import Path


def main(ds, repos, top30, out):
    logged = {r["instance_id"]: r for r in map(json.loads, open(top30)) if r["split"] == "multiswe"}; T = []
    for p in sorted(Path(ds).glob("*.jsonl")):
        lang = p.name.split("__")[0]
        for r in map(json.loads, open(p)):
            iid = f"{r['org']}__{r['repo']}-{r['number']}"
            if iid not in logged: continue
            repo = f"{r['org']}/{r['repo']}"; sha = r["base"]["sha"]; d = Path(repos) / repo.replace("/", "__")
            date = int(subprocess.run(["git", "-C", str(d), "show", "-s", "--format=%ct", sha], check=True, capture_output=True, text=True).stdout)
            T.append({"iid": iid, "repo": repo, "sha": sha, "text": issue_text(r), "lang": lang, "gt": logged[iid]["gt_files"], "split": "multiswe", "date": date})
    print(len(T), "of", len(logged)); missing = sorted(logged.keys() - {t["iid"] for t in T})
    if missing: print("missing:", missing)
    json.dump(T, open(out, "w"))


def issue_text(r):
    parts = (f"{x.get('title', '')}\n{x.get('body', '')}".strip() for x in r.get("resolved_issues") or [] if x.get("title") or x.get("body"))
    return "\n\n".join(parts).strip()


if __name__ == "__main__": main(*sys.argv[1:5])
