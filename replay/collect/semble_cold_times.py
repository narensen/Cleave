#!/usr/bin/env python3
"""Cold build and query time of Cleave and semble on this machine, one repository at a time. Run it with nothing else running.

    python collect/semble_cold_times.py TASKS.json REPOS_DIR OUT.json [repeats]

Uses the first commit of each repository (timing_commits.json) and the 20-term query. Each repeat runs both
tools, in alternating order, after one unrecorded run of each to warm the file cache. Two scopes are recorded:
  command  - what a user waits for in a shell: `semble search` with an empty cache, against `cleave build` + `cleave locate`.
             semble's time includes starting Python and loading its two models from disk.
  resident - semble's build and search inside a process that already holds the models.
Hugging Face is set to offline mode, so no network time is charged to semble.
"""
import json, os, platform, shutil, statistics as st, subprocess, sys, tempfile, time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from query_forms import forms
from semble_rankings import checkout, model_info

os.environ["SEMBLE_CACHE_LOCATION"] = CACHE = tempfile.mkdtemp(prefix="semble-cache-")   # after the import, which sets its own


def clear():
    shutil.rmtree(CACHE, ignore_errors=True); os.makedirs(CACHE)


def timed(*cmd):
    t0 = time.perf_counter(); subprocess.run(cmd, check=True, capture_output=True); return time.perf_counter() - t0


def main(tasks, repos, out, repeats=5):
    from semble import SembleIndex
    from semble.index.dense import load_model
    from semble.index.sparse_index import load_sparse_model
    load_model(); load_sparse_model()
    by_id = {t["iid"]: t for t in json.load(open(tasks))}; rows = []
    for iid in json.load(open(HERE / "timing_commits.json")):
        if iid not in by_id: print("no issue text, skipped:", iid); continue
        t = by_id[iid]; root = Path(repos) / t["repo"].replace("/", "__"); checkout(root, t["sha"]); q = forms(t["text"])["terms20"]

        def semble():
            clear(); cmd = timed("semble", "search", q, str(root), "-k", "100", "--max-snippet-lines", "0")
            assert os.listdir(CACHE), "semble did not use the cache folder that is being cleared"
            clear()
            t0 = time.perf_counter(); ix = SembleIndex.from_path(root); t1 = time.perf_counter(); ix.search(q, top_k=100)
            assert not ix.loaded_from_disk
            return {"semble_command_s": cmd, "semble_build_s": t1 - t0, "semble_search_s": time.perf_counter() - t1}

        def cleave():
            shutil.rmtree(root / ".cleave", ignore_errors=True); b = timed("cleave", "build", str(root))
            l = timed("cleave", "locate", str(root), q, "--limit", "30", "--ablation", "bm25_ast", "--json")
            shutil.rmtree(root / ".cleave", ignore_errors=True)
            return {"cleave_build_s": b, "cleave_locate_s": l, "cleave_command_s": b + l}

        runs = []
        for r in range(repeats + 1):
            pair = [semble, cleave] if r % 2 else [cleave, semble]
            runs.append({k: v for f in pair for k, v in f().items()})
        rows.append({"instance_id": iid, "repo": t["repo"], "median": {k: round(st.median(x[k] for x in runs[1:]), 3) for k in sorted(runs[0])}, "runs": runs[1:]})
        print(t["repo"], rows[-1]["median"], flush=True)
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    json.dump({"machine": {"cpu": cpu, "cores": os.cpu_count()}, "models": model_info(), "repeats": repeats, "rows": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:3], *map(int, a[3:]))
