#!/usr/bin/env python3
"""Rank files with semble on the replay-log issues, under the same query forms as collect/query_forms.py (CPU only).

    python collect/semble_rankings.py TASKS.json REPOS_DIR OUT.jsonl [owner__repo or - [shard n_shards]]

For each issue: check out the base commit in a clean tree, build semble's index from nothing (default settings, code
content), and search it with each query form. The log keeps files in the order of their best chunk, without test files and
other languages, cut to 30, for three values of semble's top_k. Already logged issues are skipped.
"""
import json, os, subprocess, sys, tempfile, time
from importlib.metadata import version
from pathlib import Path

os.environ["SEMBLE_CACHE_LOCATION"] = tempfile.mkdtemp(prefix="semble-cache-")   # never reuse an index
sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_forms import EXTS, forms, is_test  # the script that produced the Cleave and BM25 rankings

TOP_K = (100, 10, 300)   # chunks asked for; 100 is the main setting, fixed before any real result was seen


def model_info():
    """Name and revision of the two models."""
    from huggingface_hub import try_to_load_from_cache
    from semble.utils import resolve_model_name, resolve_sparse_model_name
    rev = lambda n: Path(str(try_to_load_from_cache(n, "model.safetensors"))).parent.name if not os.path.isdir(n) else "local"
    return {"dense": (d := resolve_model_name()) + "@" + rev(d), "sparse": (s := resolve_sparse_model_name()) + "@" + rev(s)}


def checkout(root, sha):
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    git("checkout", "-f", "-q", "--detach", sha)
    git("clean", "-ffdxq")   # removes .cleave and other leftovers


def main(tasks, repos, out, only=None, shard=0, n_shards=1):
    from semble import SembleIndex
    from semble.index.dense import load_model
    from semble.index.sparse_index import load_sparse_model
    todo = sorted((t for t in json.load(open(tasks)) if only in (None, "-", t["repo"].replace("/", "__"))), key=lambda t: (t["repo"], t["date"]))
    todo = todo[len(todo) * shard // n_shards: len(todo) * (shard + 1) // n_shards]
    done = {json.loads(l)["instance_id"] for l in open(out)} if os.path.exists(out) else set()
    load_model(); load_sparse_model(); info = model_info()
    for t in todo:
        if t["iid"] in done: continue
        root = Path(repos) / t["repo"].replace("/", "__"); checkout(root, t["sha"])
        t0 = time.perf_counter(); index = SembleIndex.from_path(root); build = time.perf_counter() - t0
        assert not index.loaded_from_disk
        ranked, ms = {}, {}
        for name, q in forms(t["text"]).items():
            ranked[name] = {}
            for k in TOP_K:
                t0 = time.perf_counter(); res = index.search(q, top_k=k)
                if k == TOP_K[0]: ms[name] = round(1000 * (time.perf_counter() - t0), 2)
                ranked[name][str(k)] = [f for f in dict.fromkeys(r.chunk.file_path.replace("\\", "/") for r in res) if f.endswith(EXTS[t["lang"]]) and not is_test(f)][:30]
        rec = {"instance_id": t["iid"], "repo": t["repo"], "split": t["split"], "lang": t["lang"], "gt_files": t["gt"], "semble": ranked,
               "indexed_files": index.stats.indexed_files, "chunks": index.stats.total_chunks, "build_s": round(build, 3), "search_ms": ms,
               "semble_version": version("semble"), "models": info}
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:4], *map(int, a[4:]))
